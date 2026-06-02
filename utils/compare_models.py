from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUNS_DIR = _PROJECT_ROOT / "runs"
RESULTS_DIR = _PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESNET_LOG = RUNS_DIR / "resnet_classifier" / "default" / "train_log.csv"
VIT_LOG = RUNS_DIR / "vit_classifier" / "default" / "train_log.csv"
RESNET_REPORT = RUNS_DIR / "resnet_classifier" / "default" / "classification_report.txt"
VIT_REPORT = RUNS_DIR / "vit_classifier" / "default" / "classification_report.txt"

RESNET_COLOR = "#2196F3"
VIT_COLOR = "#FF5722"
RESNET_LIGHT = "#90CAF9"
VIT_LIGHT = "#FFAB91"


def load_train_logs():
    resnet_df = pd.read_csv(RESNET_LOG)
    vit_df = pd.read_csv(VIT_LOG)
    return resnet_df, vit_df


def plot_training_curves(resnet_df: pd.DataFrame, vit_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax_loss = axes[0]
    ax_loss.plot(resnet_df["epoch"], resnet_df["train_loss"], color=RESNET_COLOR,
                 linestyle="-", linewidth=1.8, label="ResNet Train Loss")
    ax_loss.plot(resnet_df["epoch"], resnet_df["val_loss"], color=RESNET_COLOR,
                 linestyle="--", linewidth=1.8, label="ResNet Val Loss", alpha=0.7)
    ax_loss.plot(vit_df["epoch"], vit_df["train_loss"], color=VIT_COLOR,
                 linestyle="-", linewidth=1.8, label="ViT Train Loss")
    ax_loss.plot(vit_df["epoch"], vit_df["val_loss"], color=VIT_COLOR,
                 linestyle="--", linewidth=1.8, label="ViT Val Loss", alpha=0.7)
    ax_loss.set_xlabel("Epoch", fontsize=12)
    ax_loss.set_ylabel("Loss", fontsize=12)
    ax_loss.set_title("Loss Curves: ResNet vs ViT", fontsize=14, fontweight="bold")
    ax_loss.legend(fontsize=9, loc="upper right")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.set_xlim(1, max(resnet_df["epoch"].max(), vit_df["epoch"].max()))

    ax_acc = axes[1]
    ax_acc.plot(resnet_df["epoch"], resnet_df["train_acc"], color=RESNET_COLOR,
                linestyle="-", linewidth=1.8, label="ResNet Train Acc")
    ax_acc.plot(resnet_df["epoch"], resnet_df["val_acc"], color=RESNET_COLOR,
                linestyle="--", linewidth=1.8, label="ResNet Val Acc", alpha=0.7)
    ax_acc.plot(vit_df["epoch"], vit_df["train_acc"], color=VIT_COLOR,
                linestyle="-", linewidth=1.8, label="ViT Train Acc")
    ax_acc.plot(vit_df["epoch"], vit_df["val_acc"], color=VIT_COLOR,
                linestyle="--", linewidth=1.8, label="ViT Val Acc", alpha=0.7)
    ax_acc.set_xlabel("Epoch", fontsize=12)
    ax_acc.set_ylabel("Accuracy", fontsize=12)
    ax_acc.set_title("Accuracy Curves: ResNet vs ViT", fontsize=14, fontweight="bold")
    ax_acc.legend(fontsize=9, loc="lower right")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.set_xlim(1, max(resnet_df["epoch"].max(), vit_df["epoch"].max()))
    ax_acc.set_ylim(0.4, 1.02)

    plt.tight_layout()
    save_path = RESULTS_DIR / "model_comparison_curves.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线对比图已保存: {save_path}")
    return save_path


def plot_metrics_comparison() -> Path:
    metrics = ["Accuracy", "Recall", "F1", "Misdiagnosis"]
    resnet_values = [0.9225, 0.9225, 0.9222, 0.0775]
    vit_values = [0.7750, 0.7750, 0.7724, 0.2250]

    x = np.arange(len(metrics))
    bar_width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_resnet = ax.bar(x - bar_width / 2, resnet_values, bar_width,
                         label="ResNet34", color=RESNET_COLOR, alpha=0.85, edgecolor="white", linewidth=0.8)
    bars_vit = ax.bar(x + bar_width / 2, vit_values, bar_width,
                      label="ViT", color=VIT_COLOR, alpha=0.85, edgecolor="white", linewidth=0.8)

    for bar in bars_resnet:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.008,
                f"{height:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=RESNET_COLOR)
    for bar in bars_vit:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.008,
                f"{height:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=VIT_COLOR)

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Performance Metrics: ResNet34 vs ViT", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11, loc="upper right")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = RESULTS_DIR / "model_comparison_metrics.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"性能指标对比柱状图已保存: {save_path}")
    return save_path


def plot_per_class_f1() -> Path:
    classes = [
        "dyed-lifted-polyps", "dyed-resection-margins", "esophagitis",
        "normal-cecum", "normal-pylorus", "normal-z-line",
        "polyps", "ulcerative-colitis",
    ]
    resnet_f1 = [0.9265, 0.9338, 0.8235, 0.9603, 0.9732, 0.8537, 0.9467, 0.9600]
    vit_f1 = [0.7192, 0.7216, 0.7045, 0.9016, 0.9360, 0.7932, 0.6689, 0.7338]

    x = np.arange(len(classes))
    bar_width = 0.32

    fig, ax = plt.subplots(figsize=(14, 6))

    bars_resnet = ax.bar(x - bar_width / 2, resnet_f1, bar_width,
                         label="ResNet34", color=RESNET_COLOR, alpha=0.85, edgecolor="white", linewidth=0.8)
    bars_vit = ax.bar(x + bar_width / 2, vit_f1, bar_width,
                      label="ViT", color=VIT_COLOR, alpha=0.85, edgecolor="white", linewidth=0.8)

    for bar in bars_resnet:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.008,
                f"{height:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=RESNET_COLOR)
    for bar in bars_vit:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.008,
                f"{height:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=VIT_COLOR)

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("F1-Score", fontsize=12)
    ax.set_title("Per-Class F1-Score: ResNet34 vs ViT", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=25, ha="right", fontsize=10)
    ax.legend(fontsize=11, loc="upper left")
    ax.set_ylim(0.5, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = RESULTS_DIR / "model_comparison_per_class.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"每类别F1对比图已保存: {save_path}")
    return save_path


def main():
    generated = []

    resnet_df, vit_df = load_train_logs()
    generated.append(plot_training_curves(resnet_df, vit_df))
    generated.append(plot_metrics_comparison())
    generated.append(plot_per_class_f1())

    print("\n所有图表生成完毕:")
    for p in generated:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
