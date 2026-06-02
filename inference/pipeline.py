from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.resnet_classifier import build_classifier, CLASS_NAMES as CLASSIFIER_CLASSES
from utils.postprocess import Detection, PostprocessConfig, apply_postprocess
from utils.seed import set_seed

LESION_INDICES = {0, 1, 2, 6, 7}
NORMAL_INDICES = {3, 4, 5}


class WeightsNotFoundError(FileNotFoundError):
    pass


@dataclass
class PipelineConfig:
    detector_weights: Path = Path("runs/yolov8n_baseline/weights/best.pt")
    classifier_weights: Path = Path("runs/resnet_classifier/default/best.pt")
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    enable_postprocess: bool = True
    enable_classifier: bool = True
    postprocess_config: PostprocessConfig = field(default_factory=PostprocessConfig)
    classifier_input_size: int = 224
    classifier_expand_ratio: float = 0.1
    device: str = "auto"
    seed: int = 42


@dataclass
class PredictionResult:
    image_path: str
    width: int
    height: int
    detections: list[Detection]
    image_level_risk: str
    inference_ms: float


class TwoStagePipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

        set_seed(config.seed)

        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if not torch.cuda.is_available():
                print("[WARNING] CUDA 不可用，退回 CPU")
        else:
            self.device = torch.device(config.device)

        detector_path = Path(config.detector_weights)
        if not detector_path.exists():
            raise WeightsNotFoundError(
                f"Detector 权重文件不存在: {detector_path.resolve()}\n"
                f"请先运行 YOLO 训练或指定正确的 --detector-weights 路径。"
            )

        if config.enable_classifier:
            classifier_path = Path(config.classifier_weights)
            if not classifier_path.exists():
                raise WeightsNotFoundError(
                    f"Classifier 权重文件不存在: {classifier_path.resolve()}\n"
                    f"请先运行分类训练或指定正确的 --classifier-weights 路径。"
                )

        from ultralytics import YOLO
        self.detector = YOLO(str(detector_path))

        if config.enable_classifier:
            checkpoint = torch.load(
                str(classifier_path), map_location=self.device, weights_only=False
            )
            arch = checkpoint.get("arch", "resnet34")
            num_classes = checkpoint.get("num_classes", 8)
            self.classifier = build_classifier(
                arch=arch, num_classes=num_classes, pretrained=False
            )
            self.classifier.load_state_dict(checkpoint["model_state_dict"])
            self.classifier.to(self.device)
            self.classifier.eval()
        else:
            self.classifier = None

        self._classifier_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(
                (config.classifier_input_size, config.classifier_input_size),
                antialias=True,
            ),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def predict(self, image_path: Path | str) -> PredictionResult:
        t_start = time.perf_counter()

        image_path = Path(image_path)
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")

        img_h, img_w = image_bgr.shape[:2]

        results = self.detector(
            image_bgr,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            verbose=False,
        )

        detections: list[Detection] = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()

            for i in range(len(xyxy)):
                det = Detection(
                    bbox_xyxy=tuple(float(v) for v in xyxy[i]),
                    detector_confidence=float(confs[i]),
                )
                detections.append(det)

        if self.config.enable_postprocess and detections:
            detections = apply_postprocess(
                image_bgr, detections, self.config.postprocess_config
            )

        if self.config.enable_classifier and self.classifier is not None and detections:
            detections = self._classify_detections(image_bgr, detections)
        elif not self.config.enable_classifier:
            for det in detections:
                det.risk_level = "unknown"
                det.classifier_confidence = None

        image_level_risk = self._compute_image_level_risk(detections)

        t_end = time.perf_counter()
        inference_ms = (t_end - t_start) * 1000.0

        return PredictionResult(
            image_path=str(image_path),
            width=img_w,
            height=img_h,
            detections=detections,
            image_level_risk=image_level_risk,
            inference_ms=inference_ms,
        )

    def predict_batch(self, images: list[Path]) -> list[PredictionResult]:
        t_start = time.perf_counter()

        batch_data: list[dict] = []
        for img_path in images:
            img_path = Path(img_path)
            image_bgr = cv2.imread(str(img_path))
            if image_bgr is None:
                batch_data.append({
                    "image_path": str(img_path),
                    "image_bgr": None,
                    "width": 0,
                    "height": 0,
                    "detections": [],
                })
                continue

            img_h, img_w = image_bgr.shape[:2]

            results = self.detector(
                image_bgr,
                conf=self.config.conf_threshold,
                iou=self.config.iou_threshold,
                verbose=False,
            )

            detections: list[Detection] = []
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for i in range(len(xyxy)):
                    det = Detection(
                        bbox_xyxy=tuple(float(v) for v in xyxy[i]),
                        detector_confidence=float(confs[i]),
                    )
                    detections.append(det)

            if self.config.enable_postprocess and detections:
                detections = apply_postprocess(
                    image_bgr, detections, self.config.postprocess_config
                )

            batch_data.append({
                "image_path": str(img_path),
                "image_bgr": image_bgr,
                "width": img_w,
                "height": img_h,
                "detections": detections,
            })

        if self.config.enable_classifier and self.classifier is not None:
            all_crops: list[torch.Tensor] = []
            crop_indices: list[tuple[int, int]] = []

            for img_idx, data in enumerate(batch_data):
                if data["image_bgr"] is None:
                    continue
                for det_idx, det in enumerate(data["detections"]):
                    crop_tensor = self._crop_and_transform(
                        data["image_bgr"], det.bbox_xyxy
                    )
                    all_crops.append(crop_tensor)
                    crop_indices.append((img_idx, det_idx))

            if all_crops:
                batch_tensor = torch.stack(all_crops).to(self.device)
                with torch.no_grad():
                    logits = self.classifier(batch_tensor)
                    probs = F.softmax(logits, dim=1)

                for k, (img_idx, det_idx) in enumerate(crop_indices):
                    pred_class = int(probs[k].argmax().item())
                    confidence = float(probs[k, pred_class].item())
                    class_name = CLASSIFIER_CLASSES[pred_class] if pred_class < len(CLASSIFIER_CLASSES) else "unknown"
                    risk_level = "lesion" if pred_class in LESION_INDICES else "normal"
                    batch_data[img_idx]["detections"][det_idx].risk_level = risk_level
                    batch_data[img_idx]["detections"][det_idx].classifier_confidence = confidence
                    batch_data[img_idx]["detections"][det_idx].class_name = class_name
        elif not self.config.enable_classifier:
            for data in batch_data:
                for det in data["detections"]:
                    det.risk_level = "unknown"
                    det.classifier_confidence = None

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0
        per_image_ms = total_ms / max(len(images), 1)

        results_list: list[PredictionResult] = []
        for data in batch_data:
            image_level_risk = self._compute_image_level_risk(data["detections"])
            results_list.append(PredictionResult(
                image_path=data["image_path"],
                width=data["width"],
                height=data["height"],
                detections=data["detections"],
                image_level_risk=image_level_risk,
                inference_ms=per_image_ms,
            ))

        return results_list

    def _classify_detections(
        self, image_bgr: np.ndarray, detections: list[Detection]
    ) -> list[Detection]:
        if not detections:
            return detections

        crop_tensors: list[torch.Tensor] = []
        for det in detections:
            crop_tensor = self._crop_and_transform(image_bgr, det.bbox_xyxy)
            crop_tensors.append(crop_tensor)

        batch_tensor = torch.stack(crop_tensors).to(self.device)
        with torch.no_grad():
            logits = self.classifier(batch_tensor)
            probs = F.softmax(logits, dim=1)

        for i, det in enumerate(detections):
            pred_class = int(probs[i].argmax().item())
            confidence = float(probs[i, pred_class].item())
            class_name = CLASSIFIER_CLASSES[pred_class] if pred_class < len(CLASSIFIER_CLASSES) else "unknown"
            risk_level = "lesion" if pred_class in LESION_INDICES else "normal"
            det.risk_level = risk_level
            det.classifier_confidence = confidence
            det.class_name = class_name

        return detections

    def _crop_and_transform(
        self, image_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]
    ) -> torch.Tensor:
        img_h, img_w = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy

        box_w = x2 - x1
        box_h = y2 - y1
        expand_w = box_w * self.config.classifier_expand_ratio
        expand_h = box_h * self.config.classifier_expand_ratio

        x1_exp = max(0, int(x1 - expand_w))
        y1_exp = max(0, int(y1 - expand_h))
        x2_exp = min(img_w, int(x2 + expand_w))
        y2_exp = min(img_h, int(y2 + expand_h))

        crop_bgr = image_bgr[y1_exp:y2_exp, x1_exp:x2_exp]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_tensor = self._classifier_transform(crop_rgb)

        return crop_tensor

    @staticmethod
    def _compute_image_level_risk(detections: list[Detection]) -> str:
        if not detections:
            return "normal"

        for det in detections:
            if det.risk_level == "lesion":
                return "lesion"

        return "normal"
