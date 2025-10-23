# yolo_rtsp_api.py - Modified to work with Laravel
import os, time, json, threading, base64
from collections import deque
from queue import Queue

import cv2, numpy as np, requests
from flask import Flask, Response, request, make_response, jsonify
from flask_cors import CORS

# ---------- CONFIG (Will be received from Laravel) ----------
YOLO_MODEL = "yolov8s-pose.pt"
SAVE_PRE_FRAMES = 70
SAVE_POST_FRAMES = 50
FPS_ESTIMATE = 20

app = Flask(__name__)
CORS(app)

latest_frames = {}
frame_locks = {}
camera_threads = {}
camera_configs = {}

def get_config_value(key, default):
    """Get config value from camera_configs or use default"""
    return camera_configs.get('detection_config', {}).get(key, default)

@app.route('/status')
def status():
    """Status endpoint for Laravel to check if Flask is running"""
    return jsonify({
        "running": True,
        "cameras": list(camera_threads.keys()),
        "active_cameras": [idx for idx, thread in camera_threads.items() if thread.is_alive()]
    })

@app.route('/api/start_camera', methods=['POST'])
def start_camera():
    """
    Start a camera with configuration from Laravel
    Expected JSON:
    {
        "camera_index": 0,
        "rtsp_url": "rtsp://...",
        "config": {
            "dist_thresh": 0.20,
            "hand_height_above_head": 0.06,
            ...
        }
    }
    """
    try:
        data = request.get_json()
        cam_idx = data.get('camera_index')
        rtsp_url = data.get('rtsp_url')
        config = data.get('config', {})
        
        if cam_idx is None or not rtsp_url:
            return jsonify({"error": "camera_index and rtsp_url are required"}), 400
        
        # Stop existing thread if running
        if cam_idx in camera_threads:
            camera_threads[cam_idx].stop()
            time.sleep(1)
        
        # Store config
        camera_configs[cam_idx] = {
            'rtsp_url': rtsp_url,
            'detection_config': config
        }
        
        # Start new camera thread
        thread = CameraThread(cam_idx, rtsp_url, config)
        thread.start()
        camera_threads[cam_idx] = thread
        
        return jsonify({
            "success": True,
            "message": f"Camera {cam_idx} started successfully",
            "camera_index": cam_idx
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/stop_camera', methods=['POST'])
def stop_camera():
    """Stop a camera"""
    try:
        data = request.get_json()
        cam_idx = data.get('camera_index')
        
        if cam_idx is None:
            return jsonify({"error": "camera_index is required"}), 400
        
        if cam_idx in camera_threads:
            camera_threads[cam_idx].stop()
            del camera_threads[cam_idx]
            if cam_idx in camera_configs:
                del camera_configs[cam_idx]
            
            return jsonify({
                "success": True,
                "message": f"Camera {cam_idx} stopped successfully"
            })
        else:
            return jsonify({"error": f"Camera {cam_idx} not found"}), 404
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/video_feed')
def video_feed():
    """Stream video feed for a camera"""
    cam = int(request.args.get('cam', 0))
    
    if cam not in latest_frames:
        def blank():
            while True:
                h, w = 360, 640
                blank_img = 255 * np.ones((h, w, 3), dtype=np.uint8)
                ok, jpg = cv2.imencode('.jpg', blank_img)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
                time.sleep(0.2)
        return Response(blank(), mimetype='multipart/x-mixed-replace; boundary=frame')
    
    lock = frame_locks[cam]
    
    def gen():
        while True:
            with lock:
                f = None if latest_frames.get(cam) is None else latest_frames[cam].copy()
            
            if f is None:
                h, w = 360, 640
                blank_img = 255 * np.ones((h, w, 3), dtype=np.uint8)
                ok, jpg = cv2.imencode('.jpg', blank_img)
            else:
                ok, jpg = cv2.imencode('.jpg', f)
            
            if not ok:
                time.sleep(0.05)
                continue
            
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
            time.sleep(0.04)
    
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/snapshot')
def snapshot():
    """Get a snapshot from a camera"""
    cam = int(request.args.get('cam', 0))
    
    if cam not in latest_frames:
        return "Camera not found", 404
    
    with frame_locks[cam]:
        f = latest_frames[cam]
        if f is None:
            return "No frame available", 503
        ok, jpg = cv2.imencode('.jpg', f)
        if not ok:
            return "Encode error", 500
    
    resp = make_response(jpg.tobytes())
    resp.headers.set('Content-Type', 'image/jpeg')
    return resp

def send_event_to_laravel(event_data, image_frame):
    """Send detected event to Laravel backend"""
    try:
        # Convert image to base64
        _, buffer = cv2.imencode('.jpg', image_frame)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Prepare payload
        payload = {
            'event_id': event_data['id'],
            'camera_index': event_data['camera'],
            'event_type': event_data['event'],
            'persons_count': event_data['n_persons'],
            'details': event_data.get('details', {}),
            'image_base64': f"data:image/jpeg;base64,{image_base64}",
            'timestamp': event_data['ts']
        }
        
        # Get Laravel API URL from environment or use default
        laravel_url = os.getenv('LARAVEL_API_URL', 'http://localhost:8000')
        response = requests.post(
            f"{laravel_url}/api/events/receive",
            json=payload,
            timeout=10
        )
        
        if response.ok:
            print(f"[SUCCESS] Event sent to Laravel: {event_data['id']}")
            return True
        else:
            print(f"[ERROR] Laravel responded with: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        print(f"[ERROR] Failed to send event to Laravel: {e}")
        return False

# ---- Camera thread with detection logic ----
class CameraThread(threading.Thread):
    def __init__(self, cam_idx, rtsp, config):
        super().__init__(daemon=True)
        self.cam = cam_idx
        self.rtsp = rtsp
        self.config = config
        self.running = True
        latest_frames[self.cam] = None
        frame_locks[self.cam] = threading.Lock()
        self.frame_ring = deque(maxlen=SAVE_PRE_FRAMES)
        self.last_event_ts = 0

    def stop(self):
        self.running = False

    def connect(self):
        cap = cv2.VideoCapture(self.rtsp)
        if not cap.isOpened():
            time.sleep(2)
            if self.running:
                return self.connect()
        print(f"[CAM {self.cam}] RTSP connected")
        return cap

    def load_model(self):
        from ultralytics import YOLO
        print(f"[CAM {self.cam}] Loading model {YOLO_MODEL}")
        self.model = YOLO(YOLO_MODEL)

    def run(self):
        try:
            self.load_model()
        except Exception as e:
            print(f"[CAM {self.cam}] Model load failed: {e}")
            return
        
        cap = self.connect()
        lapor_cnt = hug_cnt = crowd_cnt = 0
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                try:
                    cap.release()
                except:
                    pass
                if self.running:
                    cap = self.connect()
                continue
            
            orig = frame.copy()
            self.frame_ring.append(orig.copy())
            
            try:
                img_size = int(self.config.get('img_size', 640))
                results = self.model(orig, imgsz=img_size, conf=0.3, verbose=False)[0]
            except Exception as e:
                print(f"[CAM {self.cam}] Inference error: {e}")
                time.sleep(0.2)
                continue

            # Extract boxes
            boxes = []
            try:
                if hasattr(results, "boxes") and results.boxes is not None and len(results.boxes) > 0:
                    xyxy = results.boxes.xyxy.cpu().numpy()
                    for b in xyxy:
                        boxes.append([int(b[0]), int(b[1]), int(b[2]), int(b[3])])
            except Exception:
                boxes = []

            # Extract keypoints
            kpts_list = []
            kp_obj = getattr(results, "keypoints", None)
            kdata = None
            
            if kp_obj is not None:
                try:
                    if hasattr(kp_obj, "xy"):
                        kdata = kp_obj.xy.cpu().numpy()
                    elif hasattr(kp_obj, "data"):
                        kdata = kp_obj.data.cpu().numpy()
                except Exception:
                    pass
            
            if kdata is not None and isinstance(kdata, np.ndarray) and kdata.size != 0:
                if kdata.ndim == 3:
                    for i in range(kdata.shape[0]):
                        kp = kdata[i]
                        if kp.shape[1] >= 2:
                            kpts_list.append(kp[:, :2].astype(float))
                        else:
                            kpts_list.append(None)
            
            while len(kpts_list) < len(boxes):
                kpts_list.append(None)

            n = len(boxes)
            
            # Get thresholds from config
            DIST_THRESH = float(self.config.get('dist_thresh', 0.20))
            HAND_HEIGHT_ABOVE_HEAD = float(self.config.get('hand_height_above_head', 0.06))
            PROXIMITY_THRESH = float(self.config.get('proximity_thresh', 0.35))
            IOU_OVERLAP_THRESH = float(self.config.get('iou_overlap_thresh', 0.12))
            SMOOTH_FRAMES = int(self.config.get('smooth_frames', 3))
            
            # Detect LAPOR
            lapor_detected = [False] * n
            for i in range(n):
                kpts = kpts_list[i]
                if kpts is not None:
                    try:
                        kpts = np.array(kpts, dtype=float)
                        if not np.isnan(kpts).any() and kpts.ndim == 2 and kpts.shape[0] >= 11:
                            left_w = kpts[9]
                            right_w = kpts[10]
                            head_y = np.mean([kpts[0, 1], kpts[1, 1], kpts[2, 1]])
                            person_h = np.max(kpts[:, 1]) - np.min(kpts[:, 1]) + 1e-6
                            
                            dist = np.linalg.norm(left_w - right_w)
                            dist_norm = dist / person_h
                            
                            hands_mean_y = (left_w[1] + right_w[1]) / 2.0
                            height_ratio = (head_y - hands_mean_y) / person_h
                            
                            if (height_ratio > HAND_HEIGHT_ABOVE_HEAD) and (dist_norm < DIST_THRESH):
                                lapor_detected[i] = True
                    except Exception:
                        pass
            
            # Calculate centroids
            centroids = []
            for i in range(n):
                b = boxes[i]
                centroids.append(np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]))
            
            # Calculate average height
            heights = []
            for k in kpts_list:
                if k is not None:
                    try:
                        heights.append(np.max(k[:, 1]) - np.min(k[:, 1]))
                    except:
                        pass
            avg_h = np.mean(heights) if len(heights) > 0 else 1.0
            
            # Detect close pairs
            close_pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    if avg_h > 0:
                        dnorm = np.linalg.norm(centroids[i] - centroids[j]) / (avg_h + 1e-6)
                    else:
                        dnorm = 1.0
                    if dnorm < PROXIMITY_THRESH:
                        close_pairs.append((i, j))
            
            # Detect overlaps (IOU)
            def iou(boxA, boxB):
                xA = max(boxA[0], boxB[0])
                yA = max(boxA[1], boxB[1])
                xB = min(boxA[2], boxB[2])
                yB = min(boxA[3], boxB[3])
                interW = max(0, xB - xA)
                interH = max(0, yB - yA)
                interA = interW * interH
                areaA = max(1, (boxA[2] - boxA[0])) * max(1, (boxA[3] - boxA[1]))
                areaB = max(1, (boxB[2] - boxB[0])) * max(1, (boxB[3] - boxB[1]))
                return interA / (areaA + areaB - interA + 1e-6)
            
            overlap_pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    if iou(boxes[i], boxes[j]) > IOU_OVERLAP_THRESH:
                        overlap_pairs.append((i, j))
            
            # Detect crowd groups
            adj = {i: set() for i in range(n)}
            for (a, b) in close_pairs:
                adj[a].add(b)
                adj[b].add(a)
            
            visited = set()
            clusters = []
            for i in range(n):
                if i in visited:
                    continue
                stack = [i]
                comp = []
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    comp.append(cur)
                    for nei in adj[cur]:
                        if nei not in visited:
                            stack.append(nei)
                clusters.append(comp)
            
            crowd_groups = [c for c in clusters if len(c) >= 2]
            
            # Smoothing
            if any(lapor_detected):
                lapor_cnt = min(SMOOTH_FRAMES, lapor_cnt + 1)
            else:
                lapor_cnt = max(0, lapor_cnt - 1)
            
            if len(overlap_pairs) > 0:
                hug_cnt = min(SMOOTH_FRAMES, hug_cnt + 1)
            else:
                hug_cnt = max(0, hug_cnt - 1)
            
            if len(crowd_groups) > 0:
                crowd_cnt = min(SMOOTH_FRAMES, crowd_cnt + 1)
            else:
                crowd_cnt = max(0, crowd_cnt - 1)
            
            # Check for events
            now = time.time()
            events = []
            triggered = False
            
            if lapor_cnt >= SMOOTH_FRAMES:
                triggered = True
                events.append({
                    "event": "LAPOR",
                    "persons": [i for i, v in enumerate(lapor_detected) if v],
                    "n_persons": n
                })
            
            if hug_cnt >= SMOOTH_FRAMES:
                triggered = True
                events.append({
                    "event": "KHALWAT",
                    "pairs": overlap_pairs,
                    "n_persons": n
                })
            
            if crowd_cnt >= SMOOTH_FRAMES:
                triggered = True
                events.append({
                    "event": "IKHTILAT",
                    "clusters": crowd_groups,
                    "n_persons": n
                })
            
            if triggered and (now - self.last_event_ts > 1.0):
                self.last_event_ts = now
                
                for ev in events:
                    event_payload = {
                        "id": f"EV-{int(time.time())}",
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "event": ev.get("event"),
                        "n_persons": ev.get("n_persons"),
                        "details": {k: ev.get(k) for k in ev.keys() if k not in ('event', 'n_persons')},
                        "camera": self.cam
                    }
                    
                    # Send to Laravel
                    send_event_to_laravel(event_payload, orig)
                    print(f"[CAM {self.cam}] Event {event_payload['event']} sent to Laravel")
            
            # Annotate frame
            annotated = orig.copy()
            for i, b in enumerate(boxes):
                x1, y1, x2, y2 = b
                color = (0, 255, 0)  # Green by default
                
                if lapor_detected[i]:
                    color = (0, 0, 255)  # Red for LAPOR
                
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Status text
            summary_text = "NORMAL"
            if lapor_cnt >= SMOOTH_FRAMES:
                summary_text = "LAPOR"
            elif hug_cnt >= SMOOTH_FRAMES:
                summary_text = "KHALWAT"
            elif crowd_cnt >= SMOOTH_FRAMES:
                summary_text = "IKHTILAT"
            
            cv2.putText(annotated, f"CAM {self.cam} - {summary_text}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            # Update latest frame
            try:
                h, w = annotated.shape[:2]
                if w > 900:
                    scale = 900.0 / w
                    small = cv2.resize(annotated, (int(w * scale), int(h * scale)))
                else:
                    small = annotated
                
                with frame_locks[self.cam]:
                    latest_frames[self.cam] = small.copy()
            except Exception:
                with frame_locks[self.cam]:
                    latest_frames[self.cam] = annotated.copy()
            
            time.sleep(0.001)

if __name__ == "__main__":
    print("=" * 60)
    print("YOLO Flask API Server")
    print("Waiting for Laravel to send camera configurations...")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, threaded=True)