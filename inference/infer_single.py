"""
单图推理演示脚本 (Single Image Inference)

用途：
    对单张图像执行两阶段推理（Detector + Classifier），
    输出可视化标注图与结构化 JSON 结果。

输入：
    - --image: 待推理图像路径（必需）
    - --conf: 检测置信度阈值（默认 0.25）
    - --no-classifier: 跳过分类器，risk_level 全部为 "unknown"
    - --detector-weights: Detector 权重路径
    - --classifier-weights: Classifier 权重路径
    - --output-dir: 输出目录（默认 results/inference/single）

输出：
    - <stem>_pred.jpg: 带标注框的可视化图像
    - <stem>_pred.json: 结构化推理结果（含 detections、risk_level、inference_ms）

示例命令：
    python inference/infer_single.py --image data/processed/images/test/cju14pxbaoksp0835qzorx6g6.jpg
    python inference/infer_single.py --image test.jpg --conf 0.3 --no-classifier
    python inference/infer_single.py --image test.jpg --detector-weights runs/yolov8n_baseline/weights/best.pt

Requirements: R6.1, R6.2, R6.6, R10.5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 将项目根目录加入 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from inference.pipeline import PipelineConfig, PredictionResult, TwoStagePipeline, WeightsNotFoundError


# ─── 可视化颜色映射 ─────────────────────────────────────────────────────────────

RISK_COLORS = {
    "low_risk": (0, 255, 0),     # 绿色 (BGR)
    "high_risk": (0, 0, 255),    # 红色 (BGR)
    "unknown": (0, 255, 255),    # 黄色 (BGR)
}


def visualize_predictions(image_bgr: np.ndarray, result: PredictionResult) -> np.ndarray:
    """在图像上绘制检测框与风险等级标注。

    Args:
        image_bgr: 原图 BGR
        result: 推理结果

    Returns:
        标注后的图像 BGR
    """
    vis = image_bgr.copy()

    for det in result.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        risk_level = det.risk_level or "unknown"
        color = RISK_COLORS.get(risk_level, (0, 255, 255))
        confidence = det.detector_confidence

        # 绘制矩形框
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # 绘制标签文本
        label = f"{risk_level} {confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # 文本背景
        cv2.rectangle(vis, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        # 文本
        cv2.putText(vis, label, (x1, y1 - 2), font, font_scale, (255, 255, 255), thickness)

    return vis


def result_to_dict(result: PredictionResult) -> dict:
    """将 PredictionResult 转为可序列化的字典。"""
    detections_list = []
    for det in result.detections:
        det_dict = {
            "bbox_xyxy": list(det.bbox_xyxy),
            "detector_confidence": round(det.detector_confidence, 4),
            "risk_level": det.risk_level or "unknown",
            "classifier_confidence": round(det.classifier_confidence, 4) if det.classifier_confidence is not None else None,
        }
        detections_list.append(det_dict)

    return {
        "image_path": result.image_path,
        "width": result.width,
        "height": result.height,
        "detections": detections_list,
        "image_level_risk": result.image_level_risk,
        "inference_ms": round(result.inference_ms, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="单图两阶段推理：Detector + Classifier → 可视化 + JSON"
    )
    parser.add_argument("--image", type=str, required=True, help="待推理图像路径")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值（默认 0.25）")
    parser.add_argument("--no-classifier", action="store_true", help="跳过分类器，risk_level 全部为 unknown")
    parser.add_argument("--detector-weights", type=str, default="runs/yolov8n_baseline/weights/best.pt",
                        help="Detector 权重路径")
    parser.add_argument("--classifier-weights", type=str, default="runs/resnet_classifier/default/best.pt",
                        help="Classifier 权重路径")
    parser.add_argument("--output-dir", type=str, default="results/inference/single",
                        help="输出目录（默认 results/inference/single）")
    args = parser.parse_args()

    # 检查图像是否存在
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[ERROR] 图像文件不存在: {image_path}", file=sys.stderr)
        sys.exit(1)

    # 构建 Pipeline 配置
    config = PipelineConfig(
        detector_weights=Path(args.detector_weights),
        classifier_weights=Path(args.classifier_weights),
        conf_threshold=args.conf,
        enable_classifier=not args.no_classifier,
    )

    # 初始化 Pipeline
    try:
        pipeline = TwoStagePipeline(config)
    except WeightsNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2)

    # 执行推理
    result = pipeline.predict(image_path)

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 可视化并保存标注图
    image_bgr = cv2.imread(str(image_path))
    vis_image = visualize_predictions(image_bgr, result)
    stem = image_path.stem
    pred_jpg_path = output_dir / f"{stem}_pred.jpg"
    cv2.imwrite(str(pred_jpg_path), vis_image)

    # 保存 JSON 结果
    pred_json_path = output_dir / f"{stem}_pred.json"
    result_dict = result_to_dict(result)
    with open(pred_json_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)

    # stdout 输出摘要
    num_detections = len(result.detections)
    max_conf = max((d.detector_confidence for d in result.detections), default=0.0)

    # 统计 risk_level 分布
    risk_counts: dict[str, int] = {}
    for det in result.detections:
        rl = det.risk_level or "unknown"
        risk_counts[rl] = risk_counts.get(rl, 0) + 1

    risk_dist_str = ", ".join(f"{k}={v}" for k, v in sorted(risk_counts.items()))
    if not risk_dist_str:
        risk_dist_str = "(none)"

    print(f"Detection count: {num_detections}")
    print(f"Max confidence: {max_conf:.4f}")
    print(f"Risk level distribution: {risk_dist_str}")
    print(f"Inference time: {result.inference_ms:.2f} ms")
    print(f"Output: {pred_jpg_path}, {pred_json_path}")


if __name__ == "__main__":
    main()
