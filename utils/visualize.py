import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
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

TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "processed" / "images" / "test"
TEST_LABELS_DIR = PROJECT_ROOT / "data" / "processed" / "labels" / "test"


def visualize_predictions(num_samples=12, conf_threshold=0.25):
    if not BEST_MODEL.exists():
        print(f"模型权重不存在: {BEST_MODEL}")
        return

    model = YOLO(str(BEST_MODEL))

    image_files = sorted(list(TEST_IMAGES_DIR.glob("*")))
    np.random.seed(42)
    indices = np.random.choice(len(image_files), min(num_samples, len(image_files)), replace=False)
    selected = [image_files[i] for i in indices]

    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()

    for idx, img_path in enumerate(selected):
        results = model.predict(str(img_path), conf=conf_threshold, verbose=False)
        annotated = results[0].plot()

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        axes[idx].imshow(annotated_rgb)
        axes[idx].set_title(f"{img_path.name}", fontsize=9)
        axes[idx].axis("off")

        num_boxes = len(results[0].boxes)
        if num_boxes > 0:
            confs = results[0].boxes.conf.cpu().numpy()
            axes[idx].text(
                5,
                15,
                f"Det: {num_boxes}, Conf: {confs.max():.2f}",
                fontsize=8,
                color="yellow",
                bbox=dict(facecolor="black", alpha=0.5),
            )

    for idx in range(len(selected), len(axes)):
        axes[idx].axis("off")

    plt.suptitle(f"YOLOv8n Baseline Predictions (conf>={conf_threshold})", fontsize=14)
    plt.tight_layout()
    save_path = RESULTS_DIR / "prediction_samples.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"预测可视化已保存到: {save_path}")


def visualize_gt_vs_pred(num_samples=6, conf_threshold=0.25):
    if not BEST_MODEL.exists():
        print(f"模型权重不存在: {BEST_MODEL}")
        return

    model = YOLO(str(BEST_MODEL))

    image_files = sorted(list(TEST_IMAGES_DIR.glob("*")))
    np.random.seed(123)
    indices = np.random.choice(len(image_files), min(num_samples, len(image_files)), replace=False)
    selected = [image_files[i] for i in indices]

    fig, axes = plt.subplots(num_samples, 2, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx, img_path in enumerate(selected):
        img = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w = img.shape[:2]

        gt_img = img_rgb.copy()
        label_path = TEST_LABELS_DIR / (img_path.stem + ".txt")
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, w, h = map(float, parts[:5])
                        x1 = int((xc - w / 2) * img_w)
                        y1 = int((yc - h / 2) * img_h)
                        x2 = int((xc + w / 2) * img_w)
                        y2 = int((yc + h / 2) * img_h)
                        cv2.rectangle(gt_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(gt_img, "GT: polyp", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        results = model.predict(str(img_path), conf=conf_threshold, verbose=False)
        pred_img = img_rgb.copy()
        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0])
                cv2.rectangle(pred_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(
                    pred_img, f"Pred: {conf:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
                )

        axes[idx, 0].imshow(gt_img)
        axes[idx, 0].set_title(f"Ground Truth - {img_path.name}", fontsize=9)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(pred_img)
        axes[idx, 1].set_title(f"Prediction", fontsize=9)
        axes[idx, 1].axis("off")

    plt.suptitle("Ground Truth vs Prediction Comparison", fontsize=14)
    plt.tight_layout()
    save_path = RESULTS_DIR / "gt_vs_pred.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"GT vs Pred 对比已保存到: {save_path}")


def plot_pr_curve():
    if not BEST_MODEL.exists():
        print(f"模型权重不存在: {BEST_MODEL}")
        return

    model = YOLO(str(BEST_MODEL))
    metrics = model.val(data=str(DATASET_YAML), split="test", plots=True, verbose=False)

    pr_curve_dir = RUNS_DIR / EXPERIMENT_NAME
    for f in pr_curve_dir.glob("PR_curve.png"):
        import shutil

        shutil.copy2(str(f), str(RESULTS_DIR / "PR_curve.png"))
        print(f"PR 曲线已复制到: {RESULTS_DIR / 'PR_curve.png'}")

    for f in pr_curve_dir.glob("confusion_matrix.png"):
        import shutil

        shutil.copy2(str(f), str(RESULTS_DIR / "confusion_matrix.png"))
        print(f"混淆矩阵已复制到: {RESULTS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "all"

    if mode == "all":
        visualize_predictions()
        visualize_gt_vs_pred()
        plot_pr_curve()
    elif mode == "pred":
        visualize_predictions()
    elif mode == "compare":
        visualize_gt_vs_pred()
    elif mode == "pr":
        plot_pr_curve()
    else:
        print(f"未知模式: {mode}")
        print("用法: python visualize.py [all|pred|compare|pr]")
