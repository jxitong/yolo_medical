import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "processed" / "dataset.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_NAME = "yolov8n_baseline"
BEST_MODEL = RUNS_DIR / EXPERIMENT_NAME / "weights" / "best.pt"


def evaluate_split(split="test"):
    print(f"\n{'='*60}")
    print(f"评估 {split} 集")
    print(f"{'='*60}")

    model = YOLO(str(BEST_MODEL))
    metrics = model.val(data=str(DATASET_YAML), split=split, verbose=True)

    results = {
        "split": split,
        "mAP@0.5": float(metrics.box.map50),
        "mAP@0.5:0.95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "f1": float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-8)),
    }

    per_class_ap50 = metrics.box.ap50.tolist() if hasattr(metrics.box.ap50, "tolist") else metrics.box.ap50
    per_class_ap = metrics.box.ap.tolist() if hasattr(metrics.box.ap, "tolist") else metrics.box.ap

    results["per_class_ap50"] = per_class_ap50
    results["per_class_ap"] = per_class_ap

    print(f"\n{split} 集评估结果:")
    print(f"  mAP@0.5:       {results['mAP@0.5']:.4f}")
    print(f"  mAP@0.5:0.95:  {results['mAP@0.5:0.95']:.4f}")
    print(f"  Precision:      {results['precision']:.4f}")
    print(f"  Recall:         {results['recall']:.4f}")
    print(f"  F1-Score:       {results['f1']:.4f}")

    return results


def evaluate_all():
    if not BEST_MODEL.exists():
        print(f"模型权重不存在: {BEST_MODEL}")
        print("请先运行训练脚本: python models/yolov8n_train.py train")
        return

    val_results = evaluate_split("val")
    test_results = evaluate_split("test")

    all_results = {"val": val_results, "test": test_results}

    results_path = RESULTS_DIR / "baseline_metrics.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n评估结果已保存到: {results_path}")

    return all_results


def plot_training_curves():
    train_dir = RUNS_DIR / EXPERIMENT_NAME
    results_csv = train_dir / "results.csv"

    if not results_csv.exists():
        print(f"训练结果文件不存在: {results_csv}")
        return

    import pandas as pd

    df = pd.read_csv(str(results_csv))
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs = df["epoch"]

    if "train/box_loss" in df.columns:
        axes[0, 0].plot(epochs, df["train/box_loss"], label="Train Box Loss", color="blue")
        if "val/box_loss" in df.columns:
            axes[0, 0].plot(epochs, df["val/box_loss"], label="Val Box Loss", color="red")
        axes[0, 0].set_title("Box Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

    if "train/cls_loss" in df.columns:
        axes[0, 1].plot(epochs, df["train/cls_loss"], label="Train Cls Loss", color="blue")
        if "val/cls_loss" in df.columns:
            axes[0, 1].plot(epochs, df["val/cls_loss"], label="Val Cls Loss", color="red")
        axes[0, 1].set_title("Classification Loss")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

    if "metrics/mAP50(B)" in df.columns:
        axes[1, 0].plot(epochs, df["metrics/mAP50(B)"], label="mAP@0.5", color="green")
        axes[1, 0].set_title("mAP@0.5")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

    if "metrics/mAP50-95(B)" in df.columns:
        axes[1, 1].plot(epochs, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", color="purple")
        axes[1, 1].set_title("mAP@0.5:0.95")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("YOLOv8n Baseline Training Curves", fontsize=14)
    plt.tight_layout()
    save_path = RESULTS_DIR / "training_curves.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"训练曲线已保存到: {save_path}")


# ============================================================
# 阶段 5 扩展：三方案对比评估、消融实验、图表生成
# ============================================================

import time
import csv
import warnings
import argparse
import pandas as pd
import cv2

# 项目根目录
import sys as _sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


def _get_test_images(data_yaml: str) -> list[Path]:
    """从 dataset.yaml 获取 test 图像列表。"""
    import yaml as _yaml
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = _yaml.safe_load(f)
    base_path = Path(cfg["path"])
    test_dir = base_path / cfg["test"]
    images = sorted(test_dir.glob("*.jpg"))
    return images


def _get_label_path(image_path: Path, data_yaml: str) -> Path:
    """根据图像路径获取对应的 label 文件路径。"""
    import yaml as _yaml
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = _yaml.safe_load(f)
    base_path = Path(cfg["path"])
    label_path = base_path / "labels" / "test" / (image_path.stem + ".txt")
    return label_path


def _label_is_positive(label_path: Path) -> bool:
    """判断 label 文件是否非空（有标注 → gt=True）。"""
    if not label_path.exists():
        return False
    content = label_path.read_text(encoding="utf-8").strip()
    return len(content) > 0


def _compute_image_metrics(gt_list: list[bool], pred_list: list[bool]) -> dict:
    """计算图级二分类指标：accuracy, precision, recall, f1, fpr。"""
    tp = sum(1 for g, p in zip(gt_list, pred_list) if g and p)
    fp = sum(1 for g, p in zip(gt_list, pred_list) if not g and p)
    tn = sum(1 for g, p in zip(gt_list, pred_list) if not g and not p)
    fn = sum(1 for g, p in zip(gt_list, pred_list) if g and not p)

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0

    if tp + fp == 0:
        precision = 0.0
        warnings.warn("TP+FP=0, precision 设为 0")
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 0.0
        warnings.warn("TP+FN=0, recall 设为 0")
    else:
        recall = tp / (tp + fn)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    if fp + tn == 0:
        fpr = 0.0
        warnings.warn("FP+TN=0, FPR 设为 0")
    else:
        fpr = fp / (fp + tn)

    return {
        "accuracy_image": accuracy,
        "precision_image": precision,
        "recall_image": recall,
        "f1_image": f1,
        "fpr_image": fpr,
    }


def evaluate_scheme(
    scheme: str,
    data_yaml: str,
    output_dir: str = "results/metrics",
    detector_weights: str = "runs/yolov8n_baseline/weights/best.pt",
    classifier_weights: str = "runs/classifier/default/best.pt",
) -> dict:
    """评估单个方案的 mAP 与图级二分类指标。

    Args:
        scheme: "baseline" | "baseline+postprocess" | "two_stage"
        data_yaml: dataset.yaml 路径
        output_dir: 输出目录
        detector_weights: Detector 权重路径
        classifier_weights: Classifier 权重路径

    Returns:
        包含所有指标的字典
    """
    from ultralytics import YOLO

    print(f"\n{'='*60}")
    print(f"评估方案: {scheme}")
    print(f"{'='*60}")

    # ---- mAP 评估 ----
    model = YOLO(detector_weights)
    val_results = model.val(data=data_yaml, split="test", verbose=False)
    map50 = float(val_results.box.map50)
    map50_95 = float(val_results.box.map)

    # ---- 图级二分类评估 ----
    test_images = _get_test_images(data_yaml)
    gt_list = []
    pred_list = []
    total_inference_ms = 0.0

    if scheme == "two_stage":
        from inference.pipeline import TwoStagePipeline, PipelineConfig
        pipeline_cfg = PipelineConfig(
            detector_weights=Path(detector_weights),
            classifier_weights=Path(classifier_weights),
            enable_postprocess=True,
            enable_classifier=True,
        )
        pipeline = TwoStagePipeline(pipeline_cfg)

    # 对于 baseline 和 baseline+postprocess，加载一次 YOLO 模型
    if scheme in ("baseline", "baseline+postprocess"):
        det_model = YOLO(detector_weights)
        if scheme == "baseline+postprocess":
            from utils.postprocess import apply_postprocess, PostprocessConfig
            pp_config = PostprocessConfig()

    for img_path in test_images:
        label_path = _get_label_path(img_path, data_yaml)
        gt = _label_is_positive(label_path)
        gt_list.append(gt)

        t0 = time.perf_counter()

        if scheme == "baseline":
            results = det_model(str(img_path), verbose=False)
            boxes = results[0].boxes
            pred = len(boxes) > 0 if boxes is not None else False

        elif scheme == "baseline+postprocess":
            results = det_model(str(img_path), verbose=False)
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                from utils.postprocess import Detection as _Det
                image_bgr = cv2.imread(str(img_path))
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                dets = [
                    _Det(
                        bbox_xyxy=tuple(float(v) for v in xyxy[i]),
                        detector_confidence=float(confs[i]),
                    )
                    for i in range(len(xyxy))
                ]
                filtered = apply_postprocess(image_bgr, dets, pp_config)
                pred = len(filtered) > 0
            else:
                pred = False

        elif scheme == "two_stage":
            result = pipeline.predict(str(img_path))
            pred = len(result.detections) > 0

        else:
            raise ValueError(f"未知方案: {scheme}")

        t1 = time.perf_counter()
        total_inference_ms += (t1 - t0) * 1000.0
        pred_list.append(pred)

    avg_inference_ms = total_inference_ms / max(len(test_images), 1)

    # 计算图级指标
    metrics = _compute_image_metrics(gt_list, pred_list)
    metrics["map50"] = map50
    metrics["map50_95"] = map50_95
    metrics["avg_inference_ms"] = avg_inference_ms
    metrics["scheme"] = scheme

    # 写入 CSV
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / "comparison_metrics.csv"

    fieldnames = [
        "scheme", "accuracy_image", "precision_image", "recall_image",
        "f1_image", "fpr_image", "map50", "map50_95", "avg_inference_ms"
    ]

    # 如果文件存在，读取已有数据，去重后追加
    existing_rows = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["scheme"] != scheme:
                    existing_rows.append(row)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow(row)
        writer.writerow({k: metrics[k] for k in fieldnames})

    print(f"\n方案 [{scheme}] 评估结果:")
    print(f"  mAP@0.5:       {map50:.4f}")
    print(f"  mAP@0.5:0.95:  {map50_95:.4f}")
    print(f"  Accuracy:       {metrics['accuracy_image']:.4f}")
    print(f"  Precision:      {metrics['precision_image']:.4f}")
    print(f"  Recall:         {metrics['recall_image']:.4f}")
    print(f"  F1:             {metrics['f1_image']:.4f}")
    print(f"  FPR:            {metrics['fpr_image']:.4f}")
    print(f"  Avg Inference:  {avg_inference_ms:.2f} ms")
    print(f"  结果已写入: {csv_path}")

    return metrics


def evaluate_all_schemes(data_yaml: str, output_dir: str = "results") -> None:
    """依次评估三方案并生成对比图表与 summary。

    Args:
        data_yaml: dataset.yaml 路径
        output_dir: 输出根目录
    """
    metrics_dir = Path(output_dir) / "metrics"
    figures_dir = Path(output_dir) / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    schemes = ["baseline", "baseline+postprocess", "two_stage"]
    for scheme in schemes:
        evaluate_scheme(
            scheme=scheme,
            data_yaml=data_yaml,
            output_dir=str(metrics_dir),
        )

    # 读取 CSV 生成图表
    csv_path = metrics_dir / "comparison_metrics.csv"
    df = pd.read_csv(str(csv_path))

    # ---- 柱状对比图 ----
    _generate_comparison_bar(df, figures_dir)

    # ---- PR 曲线图 ----
    _generate_pr_curve(df, figures_dir)

    # ---- Summary Markdown ----
    _generate_comparison_summary(df, metrics_dir)

    print(f"\n对比图表已生成:")
    print(f"  {figures_dir / 'comparison_bar.png'}")
    print(f"  {figures_dir / 'comparison_pr_curve.png'}")
    print(f"  {metrics_dir / 'comparison_summary.md'}")


def _generate_comparison_bar(df: pd.DataFrame, figures_dir: Path) -> None:
    """生成分组柱状对比图。"""
    metrics_cols = ["accuracy_image", "precision_image", "recall_image", "f1_image", "map50", "map50_95"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "mAP@0.5", "mAP@0.5:0.95"]

    x = np.arange(len(labels))
    width = 0.25
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (_, row) in enumerate(df.iterrows()):
        values = [float(row[col]) for col in metrics_cols]
        ax.bar(x + i * width, values, width, label=row["scheme"], color=colors[i % len(colors)])

    ax.set_xlabel("指标")
    ax.set_ylabel("值")
    ax.set_title("三方案性能对比")
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(str(figures_dir / "comparison_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _generate_pr_curve(df: pd.DataFrame, figures_dir: Path) -> None:
    """生成三方案 PR 曲线叠加图。

    由于我们只有单阈值的 P/R 点，这里绘制各方案的 P-R 点并连线到原点。
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    markers = ["o", "s", "^"]

    for i, (_, row) in enumerate(df.iterrows()):
        p = float(row["precision_image"])
        r = float(row["recall_image"])
        # 绘制从 (0,1) → (r,p) → (1,0) 的简化 PR 曲线
        recall_pts = [0.0, r, 1.0]
        precision_pts = [1.0, p, 0.0]
        ax.plot(recall_pts, precision_pts, color=colors[i % len(colors)],
                marker=markers[i % len(markers)], label=row["scheme"], linewidth=2)
        # 标注实际工作点
        ax.annotate(f"({r:.2f}, {p:.2f})", (r, p),
                    textcoords="offset points", xytext=(10, 5), fontsize=9)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("三方案 Precision-Recall 曲线")
    ax.legend(loc="lower left")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(figures_dir / "comparison_pr_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _generate_comparison_summary(df: pd.DataFrame, metrics_dir: Path) -> None:
    """生成 comparison_summary.md，含三方案指标与相对 baseline 的变化百分比。"""
    baseline_row = df[df["scheme"] == "baseline"].iloc[0]
    metric_cols = ["accuracy_image", "precision_image", "recall_image",
                   "f1_image", "fpr_image", "map50", "map50_95", "avg_inference_ms"]

    lines = ["# 三方案对比汇总\n"]
    lines.append("| 指标 | baseline | baseline+postprocess | two_stage | Δ postprocess (%) | Δ two_stage (%) |")
    lines.append("|------|----------|---------------------|-----------|-------------------|-----------------|")

    for col in metric_cols:
        base_val = float(baseline_row[col])
        row_vals = []
        deltas = []
        for _, row in df.iterrows():
            val = float(row[col])
            row_vals.append(f"{val:.4f}")
            if base_val != 0:
                delta = ((val - base_val) / abs(base_val)) * 100
            else:
                delta = 0.0
            deltas.append(f"{delta:+.1f}%")

        # baseline, postprocess, two_stage
        line = f"| {col} | {row_vals[0]} | {row_vals[1]} | {row_vals[2]} | {deltas[1]} | {deltas[2]} |"
        lines.append(line)

    summary_path = metrics_dir / "comparison_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def run_postprocess_ablation(data_yaml: str, output_dir: str = "results/metrics") -> None:
    """后处理消融实验：三档配置对比。

    Args:
        data_yaml: dataset.yaml 路径
        output_dir: 输出目录
    """
    from ultralytics import YOLO
    from utils.postprocess import apply_postprocess, Detection as _Det, PostprocessConfig

    print(f"\n{'='*60}")
    print("后处理消融实验")
    print(f"{'='*60}")

    # 三档配置
    configs = {
        "no_rules": PostprocessConfig(
            min_area_ratio=0.0,
            max_area_ratio=1.0,
            aspect_min=0.001,
            aspect_max=1000.0,
            enable_color_rule=False,
        ),
        "rule_only": PostprocessConfig(
            min_area_ratio=0.001,
            max_area_ratio=0.5,
            aspect_min=0.2,
            aspect_max=5.0,
            enable_color_rule=False,
        ),
        "rule+color": PostprocessConfig(),  # 默认配置，全开
    }

    det_model = YOLO("runs/yolov8n_baseline/weights/best.pt")
    test_images = _get_test_images(data_yaml)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results_rows = []

    for config_name, pp_config in configs.items():
        print(f"\n  消融配置: {config_name}")
        gt_list = []
        pred_list = []

        for img_path in test_images:
            label_path = _get_label_path(img_path, data_yaml)
            gt = _label_is_positive(label_path)
            gt_list.append(gt)

            results = det_model(str(img_path), verbose=False)
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                image_bgr = cv2.imread(str(img_path))
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                dets = [
                    _Det(
                        bbox_xyxy=tuple(float(v) for v in xyxy[i]),
                        detector_confidence=float(confs[i]),
                    )
                    for i in range(len(xyxy))
                ]
                filtered = apply_postprocess(image_bgr, dets, pp_config)
                pred = len(filtered) > 0
            else:
                pred = False
            pred_list.append(pred)

        metrics = _compute_image_metrics(gt_list, pred_list)
        results_rows.append({
            "config": config_name,
            "precision_image": metrics["precision_image"],
            "recall_image": metrics["recall_image"],
            "f1_image": metrics["f1_image"],
        })
        print(f"    Precision: {metrics['precision_image']:.4f}")
        print(f"    Recall:    {metrics['recall_image']:.4f}")
        print(f"    F1:        {metrics['f1_image']:.4f}")

    # 写入 CSV
    csv_path = output_path / "postprocess_ablation.csv"
    fieldnames = ["config", "precision_image", "recall_image", "f1_image"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results_rows:
            writer.writerow(row)

    print(f"\n消融实验结果已写入: {csv_path}")


def _parse_args():
    """解析命令行参数，兼容旧的 sys.argv[1] 模式。"""
    # 如果第一个参数是旧模式的关键字，走旧逻辑
    if len(_sys.argv) > 1 and _sys.argv[1] in ("all", "eval", "curves"):
        return None  # 标记走旧逻辑

    parser = argparse.ArgumentParser(description="YOLO 医学影像评估工具")
    parser.add_argument("--scheme", type=str, choices=["baseline", "baseline+postprocess", "two_stage"],
                        help="评估单个方案")
    parser.add_argument("--all", action="store_true", help="评估所有三方案并生成对比图表")
    parser.add_argument("--ablation", action="store_true", help="运行后处理消融实验")
    parser.add_argument("--data-yaml", type=str, default="data/processed/dataset.yaml",
                        help="dataset.yaml 路径")
    parser.add_argument("--detector-weights", type=str, default="runs/yolov8n_baseline/weights/best.pt",
                        help="Detector 权重路径")
    parser.add_argument("--classifier-weights", type=str, default="runs/classifier/default/best.pt",
                        help="Classifier 权重路径")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="输出根目录")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    import sys

    # 兼容旧模式
    if len(sys.argv) > 1 and sys.argv[1] in ("all", "eval", "curves"):
        mode = sys.argv[1]
        if mode == "all":
            evaluate_all()
            plot_training_curves()
        elif mode == "eval":
            evaluate_all()
        elif mode == "curves":
            plot_training_curves()
    else:
        args = _parse_args()
        if args is None:
            # 无参数时默认走旧逻辑
            evaluate_all()
            plot_training_curves()
        elif args.scheme:
            evaluate_scheme(
                scheme=args.scheme,
                data_yaml=args.data_yaml,
                output_dir=str(Path(args.output_dir) / "metrics"),
                detector_weights=args.detector_weights,
                classifier_weights=args.classifier_weights,
            )
        elif args.all:
            evaluate_all_schemes(
                data_yaml=args.data_yaml,
                output_dir=args.output_dir,
            )
        elif args.ablation:
            run_postprocess_ablation(
                data_yaml=args.data_yaml,
                output_dir=str(Path(args.output_dir) / "metrics"),
            )
        else:
            print("请指定 --scheme、--all 或 --ablation")
            print("用法示例:")
            print("  python utils/evaluate.py --scheme baseline --data-yaml data/processed/dataset.yaml")
            print("  python utils/evaluate.py --all --data-yaml data/processed/dataset.yaml")
            print("  python utils/evaluate.py --ablation --data-yaml data/processed/dataset.yaml")
            print("  python utils/evaluate.py all  # 旧模式")
