
import os
import cv2
import torch
import json
from threading import Thread, Lock
from datetime import datetime
from flask import Flask, render_template, request, Response, send_file, send_from_directory, jsonify
from ultralytics import YOLO
from fpdf import FPDF

app = Flask(__name__)
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'static/uploads/')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 1. Hardware Acceleration
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# Ensure best.pt is your segmentation model (yolov8-seg)
model = YOLO('best.pt').to(device)

# 2. Global State
history_log = []
stats = {"damaged": 0, "undamaged": 0}
# These should match the class indices in your Roboflow project
DAMAGE_CLASSES = [0, 1, 2, 3]
current_conf = 0.25
camera_lock = Lock()


# 3. Enhanced Threaded Camera
class ThreadedCamera:
    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running = True
        self.status, self.frame = self.cap.read()
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while self.running:
            if self.cap.isOpened():
                (self.status, self.frame) = self.cap.read()

    def get_frame(self):
        return self.frame if self.status else None

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        self.cap.release()


cam = ThreadedCamera(0)


# --- CORE PROCESSING LOGIC (SEGMENTATION UPDATED) ---

def process_and_log(img_path, filename):
    # 1. Boost resolution and enable Agnostic NMS to see overlapping damage
    results = model(img_path, conf=current_conf, imgsz=800, agnostic_nms=True)

    # Draw masks and labels
    res_plotted = results[0].plot(line_width=2, masks=True, boxes=True)

    result_filename = 'result_' + filename
    result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
    cv2.imwrite(result_path, res_plotted)

    damage_detected = False
    max_conf_val = 0

    # 2. Advanced Area Filter Logic
    if results[0].masks is not None:
        # Extract metadata from results
        classes = results[0].boxes.cls.cpu().tolist()
        confs = results[0].boxes.conf.cpu().tolist()
        polygons = results[0].masks.xy  # List of polygon point arrays

        for i, poly in enumerate(polygons):
            class_id = int(classes[i])
            conf_score = confs[i]

            # Calculate pixel area of the polygon
            import numpy as np
            area = cv2.contourArea(poly.astype(np.float32))

            # 🛑 LOGIC: Filter by Size to remove Background noise
            # Assuming Class 0 is your 'Parcel' outline
            if class_id == 0:
                if area < 15000:  # Ignore detections that are too small to be a real parcel
                    continue

            # 🛑 LOGIC: Sensitivity for Damage
            # Assuming Classes 1, 2, 3 etc. are damage types
            if class_id in DAMAGE_CLASSES:
                # We only count it if the polygon is significant (e.g., > 100 pixels)
                if area > 100:
                    damage_detected = True
                    if conf_score > max_conf_val:
                        max_conf_val = conf_score

    prediction = "Damaged" if damage_detected else "Undamaged"
    confidence_val = round(max_conf_val * 100, 2) if damage_detected else 100.0

    # Update Stats
    stats[prediction.lower()] += 1

    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "filename": filename,
        "status": prediction,
        "confidence": confidence_val,
        "path": 'static/uploads/' + result_filename
    }
    history_log.insert(0, entry)
    return entry


# --- ROUTES ---

@app.route('/change_camera', methods=['POST'])
def change_camera():
    global cam
    data = request.get_json()
    source = data.get('source', 0)
    try:
        source = int(source)
    except ValueError:
        source = str(source)

    with camera_lock:
        cam.stop()
        cam = ThreadedCamera(source)
    return jsonify({"status": "success", "source": str(source)})


@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    global current_conf
    data = request.get_json()
    current_conf = float(data.get('confidence', 0.25))
    return jsonify({"status": "success", "new_conf": current_conf})


@app.route('/', methods=['GET', 'POST'])
def index():
    current_result = None
    if request.method == 'POST' and 'file' in request.files:
        file = request.files['file']
        if file:
            filename = f"up_{datetime.now().strftime('%M%S')}_{file.filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            current_result = process_and_log(filepath, filename)
    return render_template('index.html', result=current_result, history=history_log[:10], stats=json.dumps(stats),
                           conf=current_conf)


@app.route('/capture_scan', methods=['POST'])
def capture_scan():
    frame = cam.get_frame()
    if frame is not None:
        filename = f"cap_{datetime.now().strftime('%M%S')}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        cv2.imwrite(filepath, frame)
        result = process_and_log(filepath, filename)
        return jsonify(result)
    return jsonify({"error": "Camera error"}), 500


def gen_frames():
    while True:
        frame = cam.get_frame()
        if frame is not None:
            # ✅ Match the improved processing settings for the live view
            # imgsz=640 is usually better for live FPS, but keep agnostic_nms=True
            results = model.track(
                frame,
                conf=current_conf,
                imgsz=640,
                persist=True,
                agnostic_nms=True,
                verbose=False
            )

            # Ensure masks are rendered in the video feed
            annotated_frame = results[0].plot(line_width=2, masks=True, boxes=True)

            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/download_report/<prediction>/<confidence>/<path:img_path>')
def download_report(prediction, confidence, img_path):
    full_img_path = os.path.join(basedir, img_path)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 10, txt="DEFECTLENS INSPECTION REPORT", ln=True, align='C')
    # The image will now show the polygons as saved in process_and_log
    pdf.image(full_img_path, x=25, w=160)
    report_name = f"Report_{datetime.now().strftime('%H%M%S')}.pdf"
    pdf.output(os.path.join(app.config['UPLOAD_FOLDER'], report_name))
    return send_from_directory(app.config['UPLOAD_FOLDER'], report_name, as_attachment=True)


if __name__ == '__main__':
    app.run(debug=True, threaded=True, use_reloader=False)