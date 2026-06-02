from __future__ import annotations

import sys
import time
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["DEBUG"] = False

detection_state = {
    "running": False,
    "fps": 0.0,
    "total_frames": 0,
    "total_detections": 0,
    "lesion_count": 0,
    "normal_count": 0,
    "avg_confidence": 0.0,
    "current_yolo_model": "baseline",
    "current_classifier_model": None,
    "video_progress": 0.0,
    "class_counts": {},
    "class_confidences": {},
    "gradcam_enabled": False,
    "lock": threading.Lock(),
}

yolo_model: Optional[object] = None
classifier_model: Optional[torch.nn.Module] = None
grad_cam: Optional[object] = None
video_capture: Optional[cv2.VideoCapture] = None
model_lock = threading.Lock()
video_lock = threading.Lock()

CLASS_NAMES = [
    "dyed-lifted-polyps", "dyed-resection-margins", "esophagitis",
    "normal-cecum", "normal-pylorus", "normal-z-line",
    "polyps", "ulcerative-colitis"
]
LESION_INDICES = {0, 1, 2, 6, 7}


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = np.uint8(cam * 255)

        return cam

    def generate_overlay(self, original_image, cam, alpha=0.4):
        cam_resized = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))
        cam_colored = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)

        if len(original_image.shape) == 2:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR)
        elif original_image.shape[2] == 4:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGRA2BGR)

        overlay = cv2.addWeighted(original_image, 1 - alpha, cam_colored, alpha, 0)
        return overlay


def get_available_yolo_models() -> list[dict]:
    models = []
    runs_dir = PROJECT_ROOT / "runs"
    if not runs_dir.exists():
        return models

    yolo_patterns = ["yolov8n_baseline", "yolov8n_attention"]
    for pattern in yolo_patterns:
        model_dir = runs_dir / pattern
        weights_path = model_dir / "weights" / "best.pt"
        if weights_path.exists():
            models.append({"name": pattern, "path": str(weights_path), "type": "yolo"})

    for item in runs_dir.iterdir():
        if item.is_dir() and item.name.startswith("yolov8"):
            if item.name not in yolo_patterns:
                weights_path = item / "weights" / "best.pt"
                if weights_path.exists():
                    models.append({"name": item.name, "path": str(weights_path), "type": "yolo"})

    return models


def get_available_classifier_models() -> list[dict]:
    models = []
    runs_dir = PROJECT_ROOT / "runs"
    if not runs_dir.exists():
        return models

    classifier_dir = runs_dir / "resnet_classifier" / "default"
    weights_path = classifier_dir / "best.pt"
    if weights_path.exists():
        models.append({"name": "resnet_classifier/default", "path": str(weights_path), "type": "classifier", "arch": "resnet"})

    vit_pretrained_dir = runs_dir / "vit_pretrained"
    if vit_pretrained_dir.exists():
        for exp_dir in vit_pretrained_dir.iterdir():
            if exp_dir.is_dir():
                weights_path = exp_dir / "best.pt"
                if weights_path.exists():
                    models.append({"name": f"vit_pretrained/{exp_dir.name}", "path": str(weights_path), "type": "classifier", "arch": "vit_pretrained"})

    vit_classifier_dir = runs_dir / "vit_classifier" / "default"
    weights_path = vit_classifier_dir / "best.pt"
    if weights_path.exists():
        models.append({"name": "vit_classifier/default", "path": str(weights_path), "type": "classifier", "arch": "vit"})

    return models


def load_yolo_model(model_name: str) -> bool:
    global yolo_model

    yolo_models = get_available_yolo_models()
    yolo_path = None
    for m in yolo_models:
        if m["name"] == model_name or m["name"] == f"yolov8n_{model_name}":
            yolo_path = Path(m["path"])
            break

    if yolo_path is None:
        if yolo_models:
            yolo_path = Path(yolo_models[0]["path"])
            model_name = yolo_models[0]["name"]
        else:
            return False

    try:
        from ultralytics import YOLO
        with model_lock:
            yolo_model = YOLO(str(yolo_path))
        detection_state["current_yolo_model"] = model_name
        return True
    except Exception as e:
        print(f"Failed to load YOLO model: {e}")
        return False


def load_classifier_model(model_name: Optional[str]) -> bool:
    global classifier_model, grad_cam

    if not model_name:
        classifier_model = None
        grad_cam = None
        detection_state["current_classifier_model"] = None
        return True

    classifier_models = get_available_classifier_models()
    classifier_path = None
    model_arch = "resnet"
    for m in classifier_models:
        if m["name"] == model_name:
            classifier_path = Path(m["path"])
            model_arch = m.get("arch", "resnet")
            break

    if classifier_path is None:
        return False

    try:
        checkpoint = torch.load(str(classifier_path), map_location="cuda", weights_only=False)
        
        if model_arch == "vit_pretrained":
            from torchvision.models import vit_b_16, ViT_B_16_Weights
            weights = ViT_B_16_Weights.IMAGENET1K_V1
            with model_lock:
                classifier_model = vit_b_16(weights=weights)
                classifier_model.heads.head = torch.nn.Linear(classifier_model.hidden_dim, checkpoint.get("num_classes", 8))
                classifier_model.load_state_dict(checkpoint["model_state_dict"])
                classifier_model.eval()
                classifier_model.to("cuda")
                target_layer = classifier_model.encoder.layers[-1]
                grad_cam = GradCAM(classifier_model, target_layer)
        elif model_arch == "vit":
            from models.vit_classifier import build_vit_classifier
            with model_lock:
                classifier_model = build_vit_classifier(
                    model_name=checkpoint.get("model_name", "vit_small_patch16_224"),
                    num_classes=checkpoint.get("num_classes", 8),
                    pretrained=False
                )
                classifier_model.load_state_dict(checkpoint["model_state_dict"])
                classifier_model.eval()
                classifier_model.to("cuda")
                target_layer = classifier_model.blocks[-1]
                grad_cam = GradCAM(classifier_model, target_layer)
        else:
            from models.resnet_classifier import build_classifier
            with model_lock:
                classifier_model = build_classifier(
                    arch=checkpoint.get("arch", "resnet34"),
                    num_classes=checkpoint.get("num_classes", 8),
                    pretrained=False
                )
                classifier_model.load_state_dict(checkpoint["model_state_dict"])
                classifier_model.eval()
                classifier_model.to("cuda")
                target_layer = classifier_model.layer4[-1]
                grad_cam = GradCAM(classifier_model, target_layer)

        detection_state["current_classifier_model"] = model_name
        return True
    except Exception as e:
        print(f"Failed to load classifier: {e}")
        return False


def initialize_models(yolo_model_name: str = "baseline", classifier_model_name: Optional[str] = None) -> bool:
    success = load_yolo_model(yolo_model_name)
    if not success:
        return False
    load_classifier_model(classifier_model_name)
    return True


def preprocess_crop(crop_bgr: np.ndarray, target_size: int = 224) -> torch.Tensor:
    from torchvision import transforms

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((target_size, target_size), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    from PIL import Image
    pil_img = Image.fromarray(crop_rgb)
    return transform(pil_img).unsqueeze(0)


def classify_crop_with_gradcam(crop_bgr: np.ndarray, enable_gradcam: bool = False) -> tuple[str, float, str, Optional[np.ndarray]]:
    global classifier_model, grad_cam

    if classifier_model is None:
        return "unknown", 0.0, "unknown", None

    try:
        input_tensor = preprocess_crop(crop_bgr).to("cuda")

        with torch.no_grad():
            logits = classifier_model(input_tensor)
            probs = F.softmax(logits, dim=1)
            pred_class = int(probs.argmax().item())
            confidence = float(probs[0, pred_class].item())

        class_name = CLASS_NAMES[pred_class] if pred_class < len(CLASS_NAMES) else "unknown"
        risk_level = "lesion" if pred_class in LESION_INDICES else "normal"

        cam_overlay = None
        if enable_gradcam and grad_cam is not None:
            try:
                cam = grad_cam.generate(input_tensor, target_class=pred_class)
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                cam_overlay = grad_cam.generate_overlay(crop_rgb, cam, alpha=0.4)
                cam_overlay = cv2.cvtColor(cam_overlay, cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"GradCAM error: {e}")

        return class_name, confidence, risk_level, cam_overlay
    except Exception as e:
        print(f"Classification error: {e}")
        return "unknown", 0.0, "unknown", None


def draw_detections(frame: np.ndarray, detections: list, fps: float, gradcam_enabled: bool = False) -> np.ndarray:
    result = frame.copy()

    cv2.putText(result, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if gradcam_enabled:
        cv2.putText(result, "GradCAM: ON", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = det["confidence"]
        class_name = det.get("class_name", "polyp")
        risk_level = det.get("risk_level", "unknown")
        cls_conf = det.get("classifier_confidence")
        cam_overlay = det.get("cam_overlay")

        if risk_level == "lesion":
            color = (0, 0, 255)
        elif risk_level == "normal":
            color = (0, 255, 0)
        else:
            color = (0, 165, 255)

        if cam_overlay is not None and gradcam_enabled:
            h, w = y2 - y1, x2 - x1
            if h > 0 and w > 0:
                cam_resized = cv2.resize(cam_overlay, (w, h))
                result[y1:y2, x1:x2] = cam_resized

        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        label = f"{class_name} {conf:.2f}"
        if cls_conf is not None:
            label += f" [{cls_conf:.2f}]"

        cv2.putText(result, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return result


def process_frame(frame: np.ndarray, gradcam_enabled: bool = False) -> tuple[np.ndarray, list, float]:
    global yolo_model

    t_start = time.perf_counter()

    detections = []

    with model_lock:
        if yolo_model is None:
            return frame, detections, 0.0

        try:
            results = yolo_model.predict(frame, conf=0.25, iou=0.45, verbose=False)

            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()

                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
                    det = {
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(confs[i]),
                        "class_name": "polyp",
                        "risk_level": "unknown",
                        "classifier_confidence": None,
                        "cam_overlay": None,
                    }

                    if classifier_model is not None:
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0:
                            class_name, cls_conf, risk_level, cam_overlay = classify_crop_with_gradcam(crop, gradcam_enabled)
                            det["class_name"] = class_name
                            det["classifier_confidence"] = cls_conf
                            det["risk_level"] = risk_level
                            det["cam_overlay"] = cam_overlay

                    detections.append(det)

        except Exception as e:
            print(f"Detection error: {e}")

    t_end = time.perf_counter()
    fps = 1.0 / (t_end - t_start) if (t_end - t_start) > 0 else 0.0

    annotated_frame = draw_detections(frame, detections, fps, gradcam_enabled)
    return annotated_frame, detections, fps


def generate_frames():
    global video_capture

    video_path = PROJECT_ROOT / "demo_video.mp4"
    if not video_path.exists():
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(placeholder, "Video not found: demo_video.mp4", (50, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        ret, buffer = cv2.imencode(".jpg", placeholder)
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        return

    with video_lock:
        video_capture = cv2.VideoCapture(str(video_path))
        if not video_capture.isOpened():
            return

        total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = video_capture.get(cv2.CAP_PROP_FPS) or 30.0

    fps_history = []
    frame_idx = 0
    confidence_sum = 0.0
    detection_count = 0

    while detection_state["running"]:
        gradcam_enabled = detection_state.get("gradcam_enabled", False)

        with video_lock:
            if video_capture is None:
                break
            ret, frame = video_capture.read()
            frame_idx = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES))

        if not ret:
            with video_lock:
                if video_capture is not None:
                    video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
            continue

        annotated_frame, detections, fps = process_frame(frame, gradcam_enabled)

        fps_history.append(fps)
        if len(fps_history) > 30:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0.0

        with detection_state["lock"]:
            detection_state["fps"] = avg_fps
            detection_state["total_frames"] = frame_idx
            detection_state["video_progress"] = (frame_idx / total_frames * 100) if total_frames > 0 else 0
            detection_state["total_detections"] += len(detections)

            for det in detections:
                if det["risk_level"] == "lesion":
                    detection_state["lesion_count"] += 1
                elif det["risk_level"] == "normal":
                    detection_state["normal_count"] += 1
                if det["confidence"]:
                    confidence_sum += det["confidence"]
                    detection_count += 1

                class_name = det.get("class_name", "unknown")
                if class_name and class_name != "unknown":
                    detection_state["class_counts"][class_name] = detection_state["class_counts"].get(class_name, 0) + 1
                    cls_conf = det.get("classifier_confidence")
                    if cls_conf is not None:
                        if class_name not in detection_state["class_confidences"]:
                            detection_state["class_confidences"][class_name] = []
                        detection_state["class_confidences"][class_name].append(cls_conf)

            if detection_count > 0:
                detection_state["avg_confidence"] = confidence_sum / detection_count

        ret, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue

        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    with video_lock:
        if video_capture is not None:
            video_capture.release()
            video_capture = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    with detection_state["lock"]:
        if not detection_state["running"]:
            detection_state["running"] = True
            detection_state["total_frames"] = 0
            detection_state["total_detections"] = 0
            detection_state["lesion_count"] = 0
            detection_state["normal_count"] = 0
            detection_state["avg_confidence"] = 0.0
            detection_state["video_progress"] = 0.0
            detection_state["class_counts"] = {}
            detection_state["class_confidences"] = {}

    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/get_stats")
def get_stats():
    with detection_state["lock"]:
        class_avg_confidences = {}
        for class_name, conf_list in detection_state["class_confidences"].items():
            if conf_list:
                class_avg_confidences[class_name] = round(sum(conf_list) / len(conf_list), 3)

        return jsonify({
            "fps": round(detection_state["fps"], 1),
            "total_frames": detection_state["total_frames"],
            "total_detections": detection_state["total_detections"],
            "lesion_count": detection_state["lesion_count"],
            "normal_count": detection_state["normal_count"],
            "avg_confidence": round(detection_state["avg_confidence"], 3),
            "running": detection_state["running"],
            "video_progress": round(detection_state["video_progress"], 1),
            "current_yolo_model": detection_state["current_yolo_model"],
            "current_classifier_model": detection_state["current_classifier_model"],
            "class_counts": detection_state["class_counts"],
            "class_avg_confidences": class_avg_confidences,
            "gradcam_enabled": detection_state["gradcam_enabled"],
        })


@app.route("/get_models")
def get_models():
    yolo_models = get_available_yolo_models()
    classifier_models = get_available_classifier_models()

    return jsonify({
        "yolo_models": [m["name"] for m in yolo_models],
        "classifier_models": [m["name"] for m in classifier_models],
        "current_yolo": detection_state["current_yolo_model"],
        "current_classifier": detection_state["current_classifier_model"],
    })


@app.route("/set_model", methods=["POST"])
def set_model():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data"}), 400

    yolo_model_name = data.get("yolo_model")
    classifier_model_name = data.get("classifier_model")

    with detection_state["lock"]:
        was_running = detection_state["running"]
        detection_state["running"] = False

    time.sleep(0.3)

    success = initialize_models(yolo_model_name, classifier_model_name)

    if success:
        with detection_state["lock"]:
            detection_state["total_detections"] = 0
            detection_state["lesion_count"] = 0
            detection_state["normal_count"] = 0
            detection_state["avg_confidence"] = 0.0
            if was_running:
                detection_state["running"] = True

        return jsonify({"success": True})
    else:
        return jsonify({"success": False, "error": "Model load failed"}), 500


@app.route("/toggle_gradcam", methods=["POST"])
def toggle_gradcam():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data"}), 400

    enabled = data.get("enabled", False)

    if enabled and classifier_model is None:
        return jsonify({"success": False, "error": "Classifier not loaded"}), 400

    with detection_state["lock"]:
        detection_state["gradcam_enabled"] = enabled

    return jsonify({"success": True, "gradcam_enabled": enabled})


@app.route("/start", methods=["POST"])
def start_detection():
    with detection_state["lock"]:
        if detection_state["running"]:
            return jsonify({"success": True, "message": "Already running"})

        if yolo_model is None:
            success = initialize_models()
            if not success:
                return jsonify({"success": False, "error": "No models"}), 500

        detection_state["running"] = True
        detection_state["total_frames"] = 0
        detection_state["total_detections"] = 0
        detection_state["lesion_count"] = 0
        detection_state["normal_count"] = 0
        detection_state["avg_confidence"] = 0.0
        detection_state["video_progress"] = 0.0

    return jsonify({"success": True})


@app.route("/stop", methods=["POST"])
def stop_detection():
    with detection_state["lock"]:
        detection_state["running"] = False

    time.sleep(0.3)

    with video_lock:
        global video_capture
        if video_capture is not None:
            video_capture.release()
            video_capture = None

    return jsonify({"success": True})


if __name__ == "__main__":
    print("Initializing detection system...")
    initialize_models()
    print("Starting Flask server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)