"""
性能仪表盘脚本 (Performance Dashboard)

用途：
    读取 results/metrics/comparison_metrics.csv 与批量推理 summary CSV，
    在 stdout 输出各方案关键指标对比表格，
    并生成 results/figures/performance_dashboard.png 仪表盘图。

输入：
    - results/metrics/comparison_metrics.csv（必需）
    - results/inference/batch/<run>/summary.csv（可选，用于推理耗时）

输出：
    - stdout: 各方案 mAP50, mAP50_95, Precision, Recall, F1, avg_inference_ms 表格
    - results/figures/performance_dashboard.png: 仪表盘图（子图1: 指标柱状图, 子图2: 推理耗时柱状图）

示例命令：
    python utils/performance_dashboard.py

Requirements: R8.1, R8.2, R8.3
"""

from __future__ import annotations

import sys
from pathlib import Path

# 将项目根目录加入 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_comparison_metrics(metrics_path: Path) -> pd.DataFrame:
    """加载对比指标 CSV。"""
    if not metrics_path.exists():
        print(
            f"[ERROR] comparison_metrics.csv 不存在: {metrics_path}\n"
            f"请先运行评估脚本 (python utils/evaluate.py) 生成对比指标。",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.read_csv(metrics_path)
    return df


def print_metrics_table(df: pd.DataFrame) -> None:
    """在 stdout 输出格式化的指标表格。"""
    # 选择展示的列
    display_cols = ["scheme", "map50", "map50_95", "precision_image", "recall_image", "f1_image", "avg_inference_ms"]
    available_cols = [c for c in display_cols if c in df.columns]

    # 重命名列以便展示
    rename_map = {
        "scheme": "Scheme",
        "map50": "mAP@0.5",
        "map50_95": "mAP@0.5:0.95",
        "precision_image": "Precision",
        "recall_image": "Recall",
        "f1_image": "F1",
        "avg_inference_ms": "Avg Inference (ms)",
    }

    display_df = df[available_cols].copy()
    display_df = display_df.rename(columns=rename_map)

    # 格式化数值
    for col in display_df.columns:
        if col == "Scheme":
            continue
        if col == "Avg Inference (ms)":
            display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}")
        else:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")

    # 打印表格
    print("\n" + "=" * 90)
    print("Performance Comparison Dashboard")
    print("=" * 90)

    # 计算列宽
    col_widths = {}
    for col in display_df.columns:
        max_width = max(len(col), display_df[col].astype(str).str.len().max())
        col_widths[col] = max_width + 2

    # 打印表头
    header = ""
    for col in display_df.columns:
        header += f"{col:<{col_widths[col]}}"
    print(header)
    print("-" * len(header))

    # 打印数据行
    for _, row in display_df.iterrows():
        line = ""
        for col in display_df.columns:
            line += f"{str(row[col]):<{col_widths[col]}}"
        print(line)

    print("=" * 90)


def generate_dashboard_figure(df: pd.DataFrame, output_path: Path) -> None:
    """生成性能仪表盘图（两个子图）。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    schemes = df["scheme"].tolist()
    x = np.arange(len(schemes))
    bar_width = 0.15

    # ── 子图 1: 关键指标柱状图 ──
    ax1 = axes[0]
    metrics = ["map50", "map50_95", "precision_image", "recall_image", "f1_image"]
    metric_labels = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        if metric in df.columns:
            values = df[metric].tolist()
            offset = (i - len(metrics) / 2) * bar_width
            ax1.bar(x + offset, values, bar_width, label=label, color=color, alpha=0.85)

    ax1.set_xlabel("Scheme")
    ax1.set_ylabel("Score")
    ax1.set_title("Performance Metrics Comparison")
    ax1.set_xticks(x)
    ax1.set_xticklabels(schemes, rotation=15, ha="right")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.set_ylim(0, 1.1)
    ax1.grid(axis="y", alpha=0.3)

    # ── 子图 2: 推理耗时柱状图 ──
    ax2 = axes[1]
    if "avg_inference_ms" in df.columns:
        inference_times = df["avg_inference_ms"].tolist()
        bars = ax2.bar(x, inference_times, 0.5, color=["#2196F3", "#4CAF50", "#FF9800"][:len(schemes)], alpha=0.85)

        # 在柱子上方标注数值
        for bar, val in zip(bars, inference_times):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{val:.1f}ms", ha="center", va="bottom", fontsize=9)

    ax2.set_xlabel("Scheme")
    ax2.set_ylabel("Inference Time (ms)")
    ax2.set_title("Average Inference Time per Image")
    ax2.set_xticks(x)
    ax2.set_xticklabels(schemes, rotation=15, ha="right")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nDashboard figure saved: {output_path}")


def main():
    # 路径定义
    metrics_path = Path("results/metrics/comparison_metrics.csv")
    output_fig_path = Path("results/figures/performance_dashboard.png")

    # 加载数据
    df = load_comparison_metrics(metrics_path)

    # 打印表格
    print_metrics_table(df)

    # 生成仪表盘图
    generate_dashboard_figure(df, output_fig_path)


if __name__ == "__main__":
    main()
