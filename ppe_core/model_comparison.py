from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path
    note: str


DEFAULT_MODEL_SPECS = [
    ModelSpec(
        name="YOLOv8s-PPE",
        path=PROJECT_ROOT / "Model-Training" / "Outputs" / "runs" / "detect" / "yolov8s_ppe_css_200_epochs" / "weights" / "best.pt",
        note="Fine-tuned PPE detector",
    ),
    ModelSpec(
        name="YOLO11n",
        path=PROJECT_ROOT / "Model-Training" / "yolo11n.pt",
        note="Nano pretrained baseline",
    ),
]


def compare_models(image_path, model_specs=None, conf=0.25):
    image_path = Path(image_path)
    model_specs = model_specs or DEFAULT_MODEL_SPECS
    comparisons = []

    for spec in model_specs:
        started_at = perf_counter()
        model = YOLO(spec.path)
        load_ms = (perf_counter() - started_at) * 1000

        predict_started_at = perf_counter()
        results = model.predict(str(image_path), conf=conf, verbose=False)
        total_predict_ms = (perf_counter() - predict_started_at) * 1000

        result = results[0]
        class_counts = {}
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            confidence = round(float(box.conf[0]) * 100, 1)
            detections.append({"class_name": class_name, "confidence": confidence})
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        speed = getattr(result, "speed", {}) or {}
        comparisons.append(
            {
                "name": spec.name,
                "note": spec.note,
                "path": str(spec.path.relative_to(PROJECT_ROOT)),
                "exists": spec.path.exists(),
                "size_mb": round(spec.path.stat().st_size / (1024 * 1024), 2) if spec.path.exists() else 0,
                "load_ms": round(load_ms, 1),
                "total_predict_ms": round(total_predict_ms, 1),
                "preprocess_ms": round(float(speed.get("preprocess", 0)), 1),
                "inference_ms": round(float(speed.get("inference", 0)), 1),
                "postprocess_ms": round(float(speed.get("postprocess", 0)), 1),
                "detection_count": len(detections),
                "class_counts": class_counts,
                "top_detections": detections[:8],
            }
        )

    return comparisons
