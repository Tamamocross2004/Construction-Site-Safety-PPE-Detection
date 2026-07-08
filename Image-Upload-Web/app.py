from pathlib import Path
from uuid import uuid4

import cv2
from flask import Flask, flash, redirect, render_template, request, url_for
from ultralytics import YOLO
from werkzeug.utils import secure_filename


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODEL_PATH = PROJECT_ROOT / "Model-Training" / "Outputs" / "runs" / "detect" / "yolov8s_ppe_css_200_epochs" / "weights" / "best.pt"
UPLOAD_DIR = APP_DIR / "static" / "uploads"
RESULT_DIR = APP_DIR / "static" / "results"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = Flask(__name__)
app.secret_key = "ppe-image-upload-demo"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)


def is_allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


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

    results = model.predict(str(upload_path), conf=0.25, verbose=False)
    result = results[0]
    annotated_frame = result.plot()
    cv2.imwrite(str(result_path), annotated_frame)

    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        detections.append(
            {
                "class_name": result.names[class_id],
                "confidence": round(float(box.conf[0]) * 100, 1),
            }
        )

    class_counts = {}
    for item in detections:
        class_counts[item["class_name"]] = class_counts.get(item["class_name"], 0) + 1

    return render_template(
        "index.html",
        original_url=url_for("static", filename=f"uploads/{upload_path.name}"),
        result_url=url_for("static", filename=f"results/{result_path.name}"),
        detections=detections,
        class_counts=class_counts,
        filename=original_name,
    )


if __name__ == "__main__":
    app.run(host="localhost", port=3334, debug=True)
