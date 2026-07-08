from pathlib import Path
import sys
import time
from uuid import uuid4

import cv2
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from ultralytics import YOLO
from werkzeug.utils import secure_filename


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ppe_core.violation_store import ViolationStore
from ppe_core.model_comparison import compare_models

MODEL_PATH = PROJECT_ROOT / "Model-Training" / "Outputs" / "runs" / "detect" / "yolov8s_ppe_css_200_epochs" / "weights" / "best.pt"
UPLOAD_DIR = APP_DIR / "static" / "uploads"
RESULT_DIR = APP_DIR / "static" / "results"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODEL_NAME = "YOLOv8s"
REQUIRED_PPE = {"helmet": True, "vest": True, "mask": False}
NEGATIVE_CLASS_TO_PPE = {
    "NO-Hardhat": "helmet",
    "NO-Safety Vest": "vest",
    "NO-Mask": "mask",
}

app = Flask(__name__)
app.secret_key = "ppe-image-upload-demo"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)
violation_store = ViolationStore()


def is_allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def collect_missing_ppe(detections):
    missing = []
    for item in detections:
        ppe_name = NEGATIVE_CLASS_TO_PPE.get(item["class_name"])
        if ppe_name and REQUIRED_PPE.get(ppe_name, False) and ppe_name not in missing:
            missing.append(ppe_name)
    return missing


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    uploaded_file = request.files.get("image")
    if not uploaded_file or not uploaded_file.filename:
        flash("请选择一张图片。")
        return redirect(url_for("index"))

    if not is_allowed_file(uploaded_file.filename):
        flash("仅支持 JPG、PNG、WEBP 或 BMP 图片。")
        return redirect(url_for("index"))

    original_name = secure_filename(uploaded_file.filename)
    suffix = Path(original_name).suffix.lower()
    file_id = uuid4().hex
    upload_path = UPLOAD_DIR / f"{file_id}{suffix}"
    result_path = RESULT_DIR / f"{file_id}_detected.jpg"

    uploaded_file.save(upload_path)

    start_time = time.perf_counter()
    results = model.predict(str(upload_path), conf=0.25, verbose=False)
    inference_ms = round((time.perf_counter() - start_time) * 1000, 1)
    result = results[0]
    annotated_frame = result.plot()
    cv2.imwrite(str(result_path), annotated_frame)

    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        detections.append(
            {
                "class_name": result.names[class_id],
                "confidence": round(float(box.conf[0]), 4),
                "confidence_pct": round(float(box.conf[0]) * 100, 1),
            }
        )

    class_counts = {}
    for item in detections:
        class_counts[item["class_name"]] = class_counts.get(item["class_name"], 0) + 1

    missing_ppe = collect_missing_ppe(detections)
    is_violation = len(missing_ppe) > 0
    record_id = violation_store.add_record(
        source_type="image_upload",
        model_name=MODEL_NAME,
        original_path=upload_path.relative_to(PROJECT_ROOT),
        result_path=result_path.relative_to(PROJECT_ROOT),
        is_violation=is_violation,
        missing_ppe=missing_ppe,
        detections=detections,
        inference_ms=inference_ms,
    )

    return render_template(
        "index.html",
        original_url=url_for("static", filename=f"uploads/{upload_path.name}"),
        result_url=url_for("static", filename=f"results/{result_path.name}"),
        detections=detections,
        class_counts=class_counts,
        filename=original_name,
        missing_ppe=missing_ppe,
        is_violation=is_violation,
        record_id=record_id,
        inference_ms=inference_ms,
    )


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", data=violation_store.dashboard_data())


@app.route("/api/dashboard")
def dashboard_api():
    return jsonify(violation_store.dashboard_data())


@app.route("/model-comparison", methods=["GET", "POST"])
def model_comparison():
    sample_image = PROJECT_ROOT / "Model-Training" / "Dataset" / "test" / "images" / "ppe_1073_jpg.rf.72ea8a293a4f3e1135219e33701b1099.jpg"
    image_path = sample_image
    image_url = None
    filename = sample_image.name

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if uploaded_file and uploaded_file.filename and is_allowed_file(uploaded_file.filename):
            original_name = secure_filename(uploaded_file.filename)
            suffix = Path(original_name).suffix.lower()
            file_id = uuid4().hex
            image_path = UPLOAD_DIR / f"compare_{file_id}{suffix}"
            uploaded_file.save(image_path)
            filename = original_name
            image_url = url_for("static", filename=f"uploads/{image_path.name}")
        elif uploaded_file and uploaded_file.filename:
            flash("模型对比仅支持 JPG、PNG、WEBP 或 BMP 图片。")
            return redirect(url_for("model_comparison"))

    if image_url is None:
        image_url = url_for("static", filename=f"uploads/{image_path.name}") if image_path.is_relative_to(APP_DIR / "static" / "uploads") else None

    comparisons = compare_models(image_path)
    return render_template(
        "model_comparison.html",
        comparisons=comparisons,
        filename=filename,
        image_url=image_url,
        sample_path=str(sample_image.relative_to(PROJECT_ROOT)),
    )


if __name__ == "__main__":
    app.run(host="localhost", port=3334, debug=True)
