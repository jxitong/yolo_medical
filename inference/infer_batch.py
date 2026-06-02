"""
批量推理演示脚本 (Batch Inference)

用途：
    对指定目录下的所有图像执行两阶段推理（Detector + Classifier），
    输出每张图的可视化标注图与汇总 CSV。

输入：
    - --input-dir: 输入图像目录（必需，递归搜索 .jpg/.jpeg/.png）
    - --conf: 检测置信度阈值（默认 0.25）
    - --no-classifier: 跳过分类器
    - --limit: 限制处理图像数量
    - --run-name: 运行名称（默认为时间戳）
    - --detector-weights: Detector 权重路径
    - --classifier-weights: Classifier 权重路径

输出：
    - results/inference/batch/<run_name>/images/<stem>_pred.jpg: 标注图
    - results/inference/batch/<run_name>/summary.csv: 汇总表

示例命令：
    python inference/infer_batch.py --input-dir data/processed/images/test --limit 10 --run-name demo
    python inference/infer_batch.py --input-dir data/processed/images/test --no-classifier
    python inference/infer_batch.py --input-dir data/processed/images/test --conf 0.3

Requirements: R6.3, R6.4, R6.5, R6.6, R7.5, R10.5
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# 将项目根目录加入 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from inference.pipeline import PipelineConfig, PredictionResult, TwoStagePipeline, WeightsNotFoundError


# ─── 可视化颜色映射（与 infer_single.py 一致）──────────────────────────────────

RISK_COLORS = {
    "lesion": (0, 0, 255),
    "normal": (0, 255, 0),
    "unknown": (0, 255, 255),
}


def visualize_predictions(image_bgr: np.ndarray, result: PredictionResult) -> np.ndarray:
    """在图像上绘制检测框与风险等级标注。"""
    vis = image_bgr.copy()

    for det in result.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        risk_level = det.risk_level or "unknown"
        color = RISK_COLORS.get(risk_level, (0, 255, 255))
        confidence = det.detector_confidence

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        label = f"{risk_level} {confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.rectangle(vis, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 2), font, font_scale, (255, 255, 255), thickness)

    return vis


def find_images(input_dir: Path, limit: int | None = None) -> list[Path]:
    """递归查找目录下的图像文件（.jpg/.jpeg/.png）。"""
    extensions = {".jpg", ".jpeg", ".png"}
    images = []
    for f in sorted(input_dir.rglob("*")):
        if f.suffix.lower() in extensions:
            images.append(f)
    if limit is not None and limit > 0:
        images = images[:limit]
    return images


def main():
    parser = argparse.ArgumentParser(
        description="批量两阶段推理：递归处理目录下所有图像"
    )
    parser.add_argument("--input-dir", type=str, required=True, help="输入图像目录")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值（默认 0.25）")
    parser.add_argument("--no-classifier", action="store_true", help="跳过分类器")
    parser.add_argument("--limit", type=int, default=None, help="限制处理图像数量")
    parser.add_argument("--run-name", type=str, default=None,
                        help="运行名称（默认为时间戳 YYYYMMDD_HHMMSS）")
    parser.add_argument("--detector-weights", type=str, default="runs/yolov8n_baseline/weights/best.pt",
                        help="Detector 权重路径")
    parser.add_argument("--classifier-weights", type=str, default="runs/resnet_classifier/default/best.pt",
                        help="Classifier 权重路径")
    args = parser.parse_args()

    # 确定 run_name
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")

    # 检查输入目录
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"[ERROR] 输入目录不存在: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # 查找图像
    images = find_images(input_dir, args.limit)
    if not images:
        print(f"[ERROR] 未找到图像文件 (.jpg/.jpeg/.png): {input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(images)} images in {input_dir}")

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

    # 创建输出目录
    output_base = Path("results/inference/batch") / run_name
    images_dir = output_base / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 准备 CSV
    csv_path = output_base / "summary.csv"
    csv_fields = ["image", "width", "height", "num_detections", "max_confidence",
                  "risk_level_counts", "inference_ms", "status"]

    # 导入 tqdm
    try:
        from tqdm import tqdm
    except ImportError:
        # 如果 tqdm 不可用，使用简单的替代
        def tqdm(iterable, **kwargs):
            return iterable

    # 批量推理
    total_detections = 0
    total_ms = 0.0
    rows: list[dict] = []

    for img_path in tqdm(images, desc="Inference", unit="img"):
        try:
            result = pipeline.predict(img_path)

            # 可视化并保存
            image_bgr = cv2.imread(str(img_path))
            if image_bgr is not None:
                vis = visualize_predictions(image_bgr, result)
                out_path = images_dir / f"{img_path.stem}_pred.jpg"
                cv2.imwrite(str(out_path), vis)

            # 统计 risk_level 分布
            risk_counts: dict[str, int] = {}
            for det in result.detections:
                rl = det.risk_level or "unknown"
                risk_counts[rl] = risk_counts.get(rl, 0) + 1
            risk_str = ";".join(f"{k}={v}" for k, v in sorted(risk_counts.items()))

            num_det = len(result.detections)
            max_conf = max((d.detector_confidence for d in result.detections), default=0.0)

            rows.append({
                "image": img_path.name,
                "width": result.width,
                "height": result.height,
                "num_detections": num_det,
                "max_confidence": round(max_conf, 4),
                "risk_level_counts": risk_str,
                "inference_ms": round(result.inference_ms, 2),
                "status": "ok",
            })

            total_detections += num_det
            total_ms += result.inference_ms

        except Exception as e:
            print(f"[ERROR] Failed to process {img_path}: {e}", file=sys.stderr)
            rows.append({
                "image": img_path.name,
                "width": 0,
                "height": 0,
                "num_detections": 0,
                "max_confidence": 0.0,
                "risk_level_counts": "",
                "inference_ms": 0.0,
                "status": "error",
            })

    # 写入 CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    # 输出汇总
    num_ok = sum(1 for r in rows if r["status"] == "ok")
    avg_ms = total_ms / max(num_ok, 1)
    qps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"Batch Inference Summary")
    print(f"{'='*50}")
    print(f"Total images: {len(images)}")
    print(f"Successful: {num_ok}")
    print(f"Total detections: {total_detections}")
    print(f"Avg inference time: {avg_ms:.2f} ms")
    print(f"QPS: {qps:.2f}")
    print(f"Output: {output_base}")


if __name__ == "__main__":
    main()
