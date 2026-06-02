"""
构建细粒度分类数据集脚本 (阶段 4.1)

用途:
    从 YOLO 检测数据集的标注中自动派生一个二分类数据集
    (类别集合固定为 {low_risk, high_risk}), 供 Classifier 训练使用。
    映射规则参见 `requirements.md` 的 Requirement 1:
      - 存在 polyp 框的原图 -> 按每个框扩边裁剪, 作为 `high_risk` 样本
      - 无标注文件或标注为空的原图 -> 中心正方形裁剪缩放, 作为 `low_risk` 样本
      - 面积过小的框 (< min_area_px) 被跳过, 并在 metadata 中标记 skipped_small

输入:
    --images-root   已处理图像根目录, 期望结构: <root>/{train,val,test}/*.jpg
                    默认: data/processed/images
    --labels-root   已处理 YOLO 标注根目录, 期望结构: <root>/{train,val,test}/*.txt
                    默认: data/processed/labels
    --output-root   分类数据集输出根目录, 默认: data/classification
    --expand-ratio  裁剪框向外扩边比例 (相对框宽高), 默认 0.1
    --min-area-px   小于该像素面积的框将被跳过, 默认 100
    --output-size   low_risk 整图样本缩放尺寸 (方形边长), 默认 224
    --seed          随机种子, 默认 42

输出:
    data/classification/
      ├── train/{low_risk,high_risk}/*.jpg
      ├── val/{low_risk,high_risk}/*.jpg
      ├── test/{low_risk,high_risk}/*.jpg
      └── metadata.csv
            列: source_image, split, bbox_xyxy, class_name, status

示例命令 (Windows + conda):
    conda activate yolo_medical
    python utils/build_classification_dataset.py ^
        --images-root data/processed/images ^
        --labels-root data/processed/labels ^
        --output-root data/classification ^
        --expand-ratio 0.1 ^
        --min-area-px 100 ^
        --output-size 224 ^
        --seed 42
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


SPLITS = ("train", "val", "test")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES_ROOT = _PROJECT_ROOT / "data" / "processed" / "images"
DEFAULT_LABELS_ROOT = _PROJECT_ROOT / "data" / "processed" / "labels"
DEFAULT_OUTPUT_ROOT = _PROJECT_ROOT / "data" / "classification"
DEFAULT_EXPAND_RATIO = 0.1
DEFAULT_MIN_AREA_PX = 100
DEFAULT_OUTPUT_SIZE = 224
DEFAULT_SEED = 42

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass
class CropSpec:
    """一条裁剪样本的 metadata 记录, 对应 metadata.csv 一行。

    字段与 design.md `Data Models · metadata.csv 字段定义` 对齐:
      - source_image: 原图文件名 (不含路径), 如 `cju0qkwl35piu0993l0dewei2.jpg`
      - split:        `train` / `val` / `test`, 与 YOLO 数据集同 split 分组
      - bbox_xyxy:    按框裁剪样本为 (x1, y1, x2, y2) 绝对像素坐标;
                      low_risk 整图样本该字段为 None (序列化为空串)
      - class_name:   `low_risk` / `high_risk`, 与输出子目录名一致
      - status:       `ok` / `skipped_small` / `error`
    """

    source_image: str
    split: str
    bbox_xyxy: Optional[tuple[int, int, int, int]]
    class_name: str
    status: str


def _parse_yolo_label(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """解析 YOLO 格式标注文件。

    每行格式: class_id x_center y_center width height (归一化 0-1)

    Returns:
        list of (class_id, x_center, y_center, width, height)
    """
    boxes = []
    if not label_path.exists():
        return boxes
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        class_id = int(parts[0])
        xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        boxes.append((class_id, xc, yc, w, h))
    return boxes


def _yolo_to_xyxy(xc: float, yc: float, w: float, h: float,
                  img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """将 YOLO 归一化 xywh 转换为绝对像素 xyxy 坐标。"""
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return x1, y1, x2, y2


def _expand_and_clip_bbox(x1: float, y1: float, x2: float, y2: float,
                          img_w: int, img_h: int,
                          expand_ratio: float) -> tuple[int, int, int, int]:
    """对 bbox 进行扩边并 clip 到图像边界。

    Args:
        x1, y1, x2, y2: 原始绝对像素坐标
        img_w, img_h: 图像宽高
        expand_ratio: 扩边比例 (相对框宽高)

    Returns:
        (x1, y1, x2, y2) 整数坐标, 已 clip 到 [0, W-1] × [0, H-1]
    """
    bw = x2 - x1
    bh = y2 - y1
    dx = bw * expand_ratio
    dy = bh * expand_ratio

    ex1 = x1 - dx
    ey1 = y1 - dy
    ex2 = x2 + dx
    ey2 = y2 + dy

    # Clip to image boundaries
    ex1 = max(0, ex1)
    ey1 = max(0, ey1)
    ex2 = min(img_w - 1, ex2)
    ey2 = min(img_h - 1, ey2)

    return int(round(ex1)), int(round(ey1)), int(round(ex2)), int(round(ey2))


def _center_square_crop_resize(image: np.ndarray, output_size: int) -> np.ndarray:
    """对图像做中心正方形裁剪, 再 resize 到 output_size × output_size。

    取较短边作为正方形边长, 从中心裁剪。
    """
    h, w = image.shape[:2]
    side = min(h, w)
    y_start = (h - side) // 2
    x_start = (w - side) // 2
    crop = image[y_start:y_start + side, x_start:x_start + side]
    resized = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return resized


def build_classification_dataset(
    images_root: Path,
    labels_root: Path,
    output_root: Path,
    expand_ratio: float = DEFAULT_EXPAND_RATIO,
    min_area_px: int = DEFAULT_MIN_AREA_PX,
    output_size: int = DEFAULT_OUTPUT_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[CropSpec]:
    """按 Requirement 1 的映射规则, 将 YOLO 检测数据集转换为二分类裁剪数据集。

    Args:
        images_root:   data/processed/images, 期望包含 {train,val,test} 子目录
        labels_root:   data/processed/labels, 期望包含 {train,val,test} 子目录
        output_root:   data/classification, 输出根目录 (会创建子目录)
        expand_ratio:  按框裁剪时向外扩边比例 (0.1 = 10%)
        min_area_px:   扩边后仍小于该像素面积的框将被跳过
        output_size:   low_risk 整图样本缩放到的方形边长
        seed:          随机种子 (覆盖 random/numpy, 保证可复现)

    Returns:
        list[CropSpec]: 本次构建产生的全部 metadata 记录 (含 skipped/error)。
    """
    # Set random seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)

    images_root = Path(images_root)
    labels_root = Path(labels_root)
    output_root = Path(output_root)

    print("[build_classification_dataset] 开始构建分类数据集...")
    print(f"  images_root = {images_root}")
    print(f"  labels_root = {labels_root}")
    print(f"  output_root = {output_root}")
    print(f"  expand_ratio = {expand_ratio}")
    print(f"  min_area_px  = {min_area_px}")
    print(f"  output_size  = {output_size}")

    if not images_root.exists():
        print(f"[ERROR] images_root 不存在: {images_root}", file=sys.stderr)
        return []

    all_records: list[CropSpec] = []

    for split in SPLITS:
        split_img_dir = images_root / split
        if not split_img_dir.exists():
            print(f"  - split={split:<5s}  (目录不存在, 跳过)")
            continue

        # Create output directories
        high_risk_dir = output_root / split / "high_risk"
        low_risk_dir = output_root / split / "low_risk"
        os.makedirs(high_risk_dir, exist_ok=True)
        os.makedirs(low_risk_dir, exist_ok=True)

        # Collect image files
        image_files = sorted([
            p for p in split_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ])
        print(f"  - split={split:<5s}  images={len(image_files)}")

        split_label_dir = labels_root / split

        for img_path in image_files:
            stem = img_path.stem
            source_image = img_path.name

            # Find corresponding label file
            label_path = split_label_dir / f"{stem}.txt"

            # Parse YOLO labels
            boxes = _parse_yolo_label(label_path)

            # Branch: no label file or empty label -> low_risk
            if not boxes:
                # Center square crop + resize
                image = cv2.imread(str(img_path))
                if image is None:
                    record = CropSpec(
                        source_image=source_image,
                        split=split,
                        bbox_xyxy=None,
                        class_name="low_risk",
                        status="error",
                    )
                    all_records.append(record)
                    print(f"    [ERROR] 无法读取图像: {img_path}", file=sys.stderr)
                    continue

                cropped = _center_square_crop_resize(image, output_size)
                out_path = low_risk_dir / f"{stem}_full.jpg"
                cv2.imwrite(str(out_path), cropped)

                record = CropSpec(
                    source_image=source_image,
                    split=split,
                    bbox_xyxy=None,
                    class_name="low_risk",
                    status="ok",
                )
                all_records.append(record)
            else:
                # Branch: has polyp boxes -> high_risk crops
                image = cv2.imread(str(img_path))
                if image is None:
                    record = CropSpec(
                        source_image=source_image,
                        split=split,
                        bbox_xyxy=None,
                        class_name="high_risk",
                        status="error",
                    )
                    all_records.append(record)
                    print(f"    [ERROR] 无法读取图像: {img_path}", file=sys.stderr)
                    continue

                img_h, img_w = image.shape[:2]

                for idx, (class_id, xc, yc, w, h) in enumerate(boxes):
                    # Only process polyp class (class_id=0)
                    if class_id != 0:
                        continue

                    # Convert YOLO normalized to absolute xyxy
                    ax1, ay1, ax2, ay2 = _yolo_to_xyxy(xc, yc, w, h, img_w, img_h)

                    # Expand and clip to image boundaries
                    cx1, cy1, cx2, cy2 = _expand_and_clip_bbox(
                        ax1, ay1, ax2, ay2, img_w, img_h, expand_ratio
                    )

                    # Compute area after clip
                    area = (cx2 - cx1) * (cy2 - cy1)

                    if area < min_area_px:
                        # Skip small boxes
                        record = CropSpec(
                            source_image=source_image,
                            split=split,
                            bbox_xyxy=(cx1, cy1, cx2, cy2),
                            class_name="high_risk",
                            status="skipped_small",
                        )
                        all_records.append(record)
                        continue

                    # Crop the expanded region
                    crop = image[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        record = CropSpec(
                            source_image=source_image,
                            split=split,
                            bbox_xyxy=(cx1, cy1, cx2, cy2),
                            class_name="high_risk",
                            status="error",
                        )
                        all_records.append(record)
                        continue

                    # Save cropped image
                    out_name = f"{stem}_b{idx:02d}.jpg"
                    out_path = high_risk_dir / out_name
                    cv2.imwrite(str(out_path), crop)

                    record = CropSpec(
                        source_image=source_image,
                        split=split,
                        bbox_xyxy=(cx1, cy1, cx2, cy2),
                        class_name="high_risk",
                        status="ok",
                    )
                    all_records.append(record)

    # Write metadata.csv
    metadata_path = output_root / "metadata.csv"
    _write_metadata_csv(all_records, metadata_path)

    # Print summary
    ok_count = sum(1 for r in all_records if r.status == "ok")
    skipped_count = sum(1 for r in all_records if r.status == "skipped_small")
    error_count = sum(1 for r in all_records if r.status == "error")
    high_risk_count = sum(1 for r in all_records if r.class_name == "high_risk" and r.status == "ok")
    low_risk_count = sum(1 for r in all_records if r.class_name == "low_risk" and r.status == "ok")

    print(f"\n[build_classification_dataset] 完成!")
    print(f"  总记录数: {len(all_records)}")
    print(f"  成功裁剪: {ok_count} (high_risk={high_risk_count}, low_risk={low_risk_count})")
    print(f"  跳过(面积过小): {skipped_count}")
    print(f"  错误: {error_count}")
    print(f"  metadata 已写入: {metadata_path}")

    return all_records


def _write_metadata_csv(records: list[CropSpec], output_path: Path) -> None:
    """将 CropSpec 列表写入 metadata.csv。"""
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_image", "split", "bbox_xyxy", "class_name", "status"])
        for rec in records:
            if rec.bbox_xyxy is not None:
                bbox_str = f"{rec.bbox_xyxy[0]},{rec.bbox_xyxy[1]},{rec.bbox_xyxy[2]},{rec.bbox_xyxy[3]}"
            else:
                bbox_str = ""
            writer.writerow([rec.source_image, rec.split, bbox_str, rec.class_name, rec.status])


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_classification_dataset.py",
        description=(
            "从 YOLO 检测数据集的标注自动构建 {low_risk, high_risk} 二分类裁剪数据集。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=DEFAULT_IMAGES_ROOT,
        help="已处理图像根目录, 期望包含 train/val/test 三个子目录",
    )
    parser.add_argument(
        "--labels-root",
        type=Path,
        default=DEFAULT_LABELS_ROOT,
        help="已处理 YOLO 标注根目录, 期望包含 train/val/test 三个子目录",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="分类数据集输出根目录 (将生成 {split}/{low_risk,high_risk}/ 与 metadata.csv)",
    )
    parser.add_argument(
        "--expand-ratio",
        type=float,
        default=DEFAULT_EXPAND_RATIO,
        help="按框裁剪时向外扩边的比例 (相对框宽高)",
    )
    parser.add_argument(
        "--min-area-px",
        type=int,
        default=DEFAULT_MIN_AREA_PX,
        help="小于该像素面积的候选框将被跳过并在 metadata 中记为 skipped_small",
    )
    parser.add_argument(
        "--output-size",
        type=int,
        default=DEFAULT_OUTPUT_SIZE,
        help="low_risk 整图样本中心裁剪后缩放到的方形边长",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="随机种子 (覆盖 random/numpy, 保证可复现)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_argument_parser()
    args = parser.parse_args(argv)

    records = build_classification_dataset(
        images_root=args.images_root,
        labels_root=args.labels_root,
        output_root=args.output_root,
        expand_ratio=args.expand_ratio,
        min_area_px=args.min_area_px,
        output_size=args.output_size,
        seed=args.seed,
    )

    if not records:
        print("[WARN] 未生成任何记录, 请检查输入路径是否正确。", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
