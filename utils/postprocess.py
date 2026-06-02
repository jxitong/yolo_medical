from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    detector_confidence: float
    risk_level: Optional[str] = None
    classifier_confidence: Optional[float] = None
    class_name: Optional[str] = None


@dataclass
class PostprocessConfig:
    min_area_ratio: float = 0.001
    max_area_ratio: float = 0.5
    aspect_min: float = 0.2
    aspect_max: float = 5.0
    enable_color_rule: bool = True
    h_min: int = 0
    h_max: int = 30
    s_min: int = 40
    s_max: int = 255
    color_penalty: float = 0.7

    def __post_init__(self) -> None:
        if self.min_area_ratio >= self.max_area_ratio:
            raise ValueError(
                f"min_area_ratio ({self.min_area_ratio}) must be less than "
                f"max_area_ratio ({self.max_area_ratio})"
            )
        if self.aspect_min >= self.aspect_max:
            raise ValueError(
                f"aspect_min ({self.aspect_min}) must be less than "
                f"aspect_max ({self.aspect_max})"
            )
        if not (0 <= self.color_penalty <= 1):
            raise ValueError(
                f"color_penalty ({self.color_penalty}) must be in [0, 1]"
            )


def apply_postprocess(
    image_bgr: np.ndarray,
    detections: list[Detection],
    config: PostprocessConfig,
) -> list[Detection]:
    if not detections:
        return []

    img_h, img_w = image_bgr.shape[:2]
    img_area = float(img_h * img_w)

    results: list[Detection] = [copy.deepcopy(det) for det in detections]

    filtered: list[Detection] = []
    for det in results:
        x1, y1, x2, y2 = det.bbox_xyxy
        box_w = x2 - x1
        box_h = y2 - y1
        box_area = box_w * box_h
        area_ratio = box_area / img_area if img_area > 0 else 0.0
        if area_ratio >= config.min_area_ratio:
            filtered.append(det)
    results = filtered

    filtered = []
    for det in results:
        x1, y1, x2, y2 = det.bbox_xyxy
        box_w = x2 - x1
        box_h = y2 - y1
        box_area = box_w * box_h
        area_ratio = box_area / img_area if img_area > 0 else 0.0
        if area_ratio <= config.max_area_ratio:
            filtered.append(det)
    results = filtered

    filtered = []
    for det in results:
        x1, y1, x2, y2 = det.bbox_xyxy
        box_w = x2 - x1
        box_h = y2 - y1
        if box_h > 0:
            aspect = box_w / box_h
        else:
            continue
        if config.aspect_min <= aspect <= config.aspect_max:
            filtered.append(det)
    results = filtered

    if config.enable_color_rule:
        for det in results:
            x1, y1, x2, y2 = det.bbox_xyxy
            ix1 = max(0, int(x1))
            iy1 = max(0, int(y1))
            ix2 = min(img_w, int(x2))
            iy2 = min(img_h, int(y2))

            if ix2 <= ix1 or iy2 <= iy1:
                det.detector_confidence *= config.color_penalty
                continue

            crop = image_bgr[iy1:iy2, ix1:ix2]
            hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            h_mean, s_mean, _ = cv2.mean(hsv_crop)[:3]

            in_h_range = config.h_min <= h_mean <= config.h_max
            in_s_range = config.s_min <= s_mean <= config.s_max
            if not (in_h_range and in_s_range):
                det.detector_confidence *= config.color_penalty

    return results


def load_postprocess_config(yaml_path: str | Path) -> PostprocessConfig:
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        data = {}

    return PostprocessConfig(**data)


if __name__ == "__main__":
    print("[Postprocess] 模块加载成功")
    config = PostprocessConfig()
    print(f"[Postprocess] 默认配置: {config}")

    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    result = apply_postprocess(dummy_img, [], config)
    assert result == [], "空输入应返回空列表"
    print("[Postprocess] 空输入测试通过")

    det = Detection(bbox_xyxy=(10.0, 10.0, 50.0, 50.0), detector_confidence=0.9)
    result = apply_postprocess(dummy_img, [det], config)
    print(f"[Postprocess] 基本过滤测试: 输入 1 框, 输出 {len(result)} 框")
    print("[Postprocess] 自测完成")
