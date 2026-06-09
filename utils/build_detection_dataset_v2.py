"""
构建改进版 YOLO 检测数据集  ->  data/processed_v2

在原始 Kvasir-SEG 检测数据集 (data/processed) 的基础上做三件事:
  1. 复制原数据集到 processed_v2 (不破坏原始数据, 保证可复现)；
  2. 注入"无息肉负样本"(来自 classification_v2 的 normal-* 等类别), 配空标签文件,
     用于降低假阳性 / 误诊率 (对应作业 PDF 要求的误诊率指标)；
  3. (可选) 合并额外的掩码型息肉数据集 (如 CVC-ColonDB), 自动把分割掩码转成 YOLO 框。

关键设计:
  - 测试集 (test) 保持与原始完全一致 —— 这样 baseline 与 v2 的对比才公平;
  - 负样本只加到 train (和少量 val 用于监控), 不污染 test;
  - 负样本数量按 "占正样本的比例" 上限控制, 避免模型变得过度保守。

用法:
    # 基本: 加入干净负样本 (normal-*), 数量为正样本的 30%
    python utils/build_detection_dataset_v2.py --neg-ratio 0.3

    # 额外加入"难负样本"(食管炎 / 溃疡性结肠炎等非息肉病变, 训练模型别对任何异常都报框)
    python utils/build_detection_dataset_v2.py --neg-ratio 0.3 --hard-neg

    # 合并一个掩码型数据集 (CVC-ColonDB 之类)
    python utils/build_detection_dataset_v2.py \
        --merge-mask-images data/raw/CVC-ColonDB/images \
        --merge-mask-masks  data/raw/CVC-ColonDB/masks

    # 先看一眼会做什么, 不真正写文件
    python utils/build_detection_dataset_v2.py --dry-run
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# classification_v2 里, 这些类别"不含息肉", 可作为检测任务的负样本
CLEAN_NEG_CLASSES = ["normal-cecum", "normal-pylorus", "normal-z-line"]
# 这些含其他病变但无息肉, 作为"难负样本"(可选)
HARD_NEG_CLASSES = ["esophagitis", "ulcerative-colitis"]
# 含息肉, 绝不能当负样本
POLYP_CLASSES = ["polyps", "dyed-lifted-polyps", "dyed-resection-margins"]

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def img_dir_to_label_dir(img_dir: Path) -> Path:
    """按 ultralytics 约定, 把 .../images/... 路径换成 .../labels/... """
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    # 没有 images 段时, 退化为同级 labels 目录
    return img_dir.parent / "labels" / img_dir.name


def resolve_split_dir(yaml_dir: Path, base_path: str, split_value: str) -> Path:
    """根据 dataset.yaml 解析某个 split 的图像目录绝对路径。"""
    split_p = Path(split_value)
    if split_p.is_absolute():
        return split_p
    base = Path(base_path)
    if not base.is_absolute():
        base = (yaml_dir / base).resolve()
    return (base / split_value).resolve()


def list_images(d: Path):
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


def count_positive_labels(label_dir: Path) -> int:
    """统计有非空标签 (含目标) 的样本数。"""
    if not label_dir.exists():
        return 0
    n = 0
    for p in label_dir.glob("*.txt"):
        if p.stat().st_size > 0 and p.read_text(encoding="utf-8").strip():
            n += 1
    return n


def copy_split(src_img: Path, dst_img: Path, dry: bool):
    """复制一个 split 的 images + labels 到目标。"""
    src_lbl = img_dir_to_label_dir(src_img)
    dst_lbl = img_dir_to_label_dir(dst_img)
    print(f"  复制 {src_img}  ->  {dst_img}")
    if dry:
        return
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    for f in list_images(src_img):
        shutil.copy2(f, dst_img / f.name)
    if src_lbl.exists():
        for f in src_lbl.glob("*.txt"):
            shutil.copy2(f, dst_lbl / f.name)


def inject_negatives(class_root: Path, classes, n_keep: int, dst_img: Path,
                     prefix: str, seed: int, dry: bool) -> int:
    """从 classification 数据集若干类别中采样负样本, 写到 dst, 配空标签。"""
    dst_lbl = img_dir_to_label_dir(dst_img)
    pool = []
    for c in classes:
        cdir = class_root / c
        for f in list_images(cdir):
            pool.append((c, f))
    if not pool:
        print(f"  [warn] 在 {class_root} 下没找到负样本类别 {classes}")
        return 0
    random.Random(seed).shuffle(pool)
    pool = pool[:n_keep]
    print(f"  注入负样本: {len(pool)} 张 (来自 {classes})  -> {dst_img}")
    if dry:
        return len(pool)
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    for c, f in pool:
        # 重命名避免与原数据/不同类别重名
        name = f"{prefix}_{c}_{f.stem}{f.suffix.lower()}"
        shutil.copy2(f, dst_img / name)
        # 空标签 = 纯背景负样本
        (dst_lbl / f"{Path(name).stem}.txt").write_text("", encoding="utf-8")
    return len(pool)


def masks_to_yolo(img_src: Path, mask_src: Path, dst_img: Path,
                  prefix: str, min_area_ratio: float, dry: bool) -> int:
    """把掩码型数据集 (image + binary mask) 转成 YOLO 框并合并进 train。"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("  [error] 合并掩码数据集需要 opencv-python 和 numpy, 请先 pip install", file=sys.stderr)
        return 0

    dst_lbl = img_dir_to_label_dir(dst_img)
    imgs = list_images(img_src)
    if not imgs:
        print(f"  [warn] {img_src} 下没有图像")
        return 0
    if not dry:
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

    added = 0
    for img_path in imgs:
        # 尝试匹配同名掩码 (后缀可能不同)
        mask_path = None
        for ext in IMG_EXTS:
            cand = mask_src / f"{img_path.stem}{ext}"
            if cand.exists():
                mask_path = cand
                break
        if mask_path is None:
            continue

        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        H, W = mask.shape[:2]
        _, binm = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        lines = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if (w * h) < min_area_ratio * (W * H):
                continue
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            nw = w / W
            nh = h / H
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        if not lines:
            continue

        name = f"{prefix}_{img_path.stem}{img_path.suffix.lower()}"
        print(f"    + {name}: {len(lines)} 个框") if added < 5 else None
        if not dry:
            shutil.copy2(img_path, dst_img / name)
            (dst_lbl / f"{Path(name).stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
        added += 1
    print(f"  合并掩码数据集: 新增 {added} 张带框样本")
    return added


def main():
    ap = argparse.ArgumentParser(description="构建改进版 YOLO 检测数据集 (加负样本 + 可选合并)")
    ap.add_argument("--src", default="data/processed", help="原始 YOLO 数据集目录 (含 dataset.yaml)")
    ap.add_argument("--dst", default="data/processed_v2", help="输出目录")
    ap.add_argument("--cls-root", default="data/classification_v2", help="分类数据集根 (负样本来源)")
    ap.add_argument("--neg-ratio", type=float, default=0.3, help="train 负样本数量上限 = 正样本数 * 该比例")
    ap.add_argument("--val-neg", type=int, default=30, help="val 集注入的负样本数量 (仅用于监控假阳性)")
    ap.add_argument("--hard-neg", action="store_true", help="同时加入难负样本 (食管炎/溃疡性结肠炎)")
    ap.add_argument("--merge-mask-images", default=None, help="待合并掩码数据集的图像目录")
    ap.add_argument("--merge-mask-masks", default=None, help="待合并掩码数据集的掩码目录")
    ap.add_argument("--min-area-ratio", type=float, default=0.0008, help="掩码转框的最小面积占比, 过滤噪点")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="只打印计划, 不写文件")
    args = ap.parse_args()

    src = (PROJECT_ROOT / args.src).resolve()
    dst = (PROJECT_ROOT / args.dst).resolve()
    cls_root = (PROJECT_ROOT / args.cls_root).resolve()
    dry = args.dry_run

    src_yaml = src / "dataset.yaml"
    if not src_yaml.exists():
        print(f"[error] 找不到 {src_yaml}", file=sys.stderr)
        sys.exit(1)

    cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    base_path = cfg.get("path", str(src))
    print(f"读取源数据集: {src_yaml}")
    print(f"  类别: nc={cfg.get('nc')}, names={cfg.get('names')}")

    # 解析三个 split 的图像目录
    split_dirs = {}
    for split in ("train", "val", "test"):
        if split in cfg and cfg[split]:
            split_dirs[split] = resolve_split_dir(src_yaml.parent, base_path, cfg[split])
    print(f"  split: {[ (k, str(v)) for k,v in split_dirs.items() ]}")

    if dst.exists() and not dry:
        print(f"[warn] 目标已存在, 将覆盖同名文件: {dst}")

    # 1) 复制每个 split (镜像 v2 目录结构: 用相对 path 下的同名子目录)
    dst_split_img = {}
    print("\n[1/3] 复制原始数据集 ...")
    for split, img_dir in split_dirs.items():
        # 在 v2 下复刻 "相对源 base 的相对路径"
        rel = cfg[split]
        d_img = (dst / rel).resolve()
        dst_split_img[split] = d_img
        copy_split(img_dir, d_img, dry)

    # 统计正样本数 (用于计算负样本上限)
    train_lbl = img_dir_to_label_dir(split_dirs["train"])
    n_pos = count_positive_labels(train_lbl)
    n_neg = int(n_pos * args.neg_ratio)
    print(f"\n[2/3] 注入负样本 (train 正样本数={n_pos}, 计划负样本<= {n_neg}) ...")

    neg_classes = list(CLEAN_NEG_CLASSES)
    if args.hard_neg:
        neg_classes += HARD_NEG_CLASSES

    # train 负样本来源用 classification 的 train, val 用 val
    train_neg = inject_negatives(cls_root / "train", neg_classes, n_neg,
                                 dst_split_img["train"], "neg", args.seed, dry)
    if "val" in dst_split_img and args.val_neg > 0:
        inject_negatives(cls_root / "val", neg_classes, args.val_neg,
                         dst_split_img["val"], "negval", args.seed + 1, dry)

    # 3) 可选合并掩码数据集到 train
    print("\n[3/3] 合并额外掩码数据集 ...")
    if args.merge_mask_images and args.merge_mask_masks:
        masks_to_yolo(
            (PROJECT_ROOT / args.merge_mask_images).resolve(),
            (PROJECT_ROOT / args.merge_mask_masks).resolve(),
            dst_split_img["train"], "cvc", args.min_area_ratio, dry)
    else:
        print("  (未指定 --merge-mask-images/--merge-mask-masks, 跳过)")

    # 写新的 dataset.yaml
    new_cfg = dict(cfg)
    new_cfg["path"] = str(dst)
    out_yaml = dst / "dataset.yaml"
    print(f"\n写出 {out_yaml}")
    if not dry:
        dst.mkdir(parents=True, exist_ok=True)
        out_yaml.write_text(yaml.safe_dump(new_cfg, allow_unicode=True, sort_keys=False),
                            encoding="utf-8")

    print("\n完成。摘要:")
    print(f"  正样本(train): {n_pos}")
    print(f"  注入负样本(train): {train_neg}")
    print(f"  新数据集: {dst}")
    print("  下一步: 用 models/yolov8_v2_train.py 在该数据集上训练, 与 baseline 对比。")


if __name__ == "__main__":
    main()
