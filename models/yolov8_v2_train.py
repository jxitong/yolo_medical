"""
改进版 YOLO 检测训练脚本 (第 1 步整合: 数据 + 分辨率 + 增强)

相比 yolov8n_train.py (baseline) 的改动:
  - 数据集换成 processed_v2 (含负样本 / 合并数据);
  - 默认分辨率 640 -> 800, 对小息肉更友好 (链条第 2 步);
  - 内镜专用增强组合, 并在最后 close_mosaic 收尾 (链条第 3 步);
  - 训练后自动在 test 集上评估, 直接打印与 baseline 对比所需的指标。

关键: 评测 split 与 baseline 完全一致 (test 集没动过), 对比才公平。

用法:
    # 标准改进训练 (yolov8n, imgsz 800)
    python models/yolov8_v2_train.py --name yolov8n_v2 --imgsz 800 --epochs 100

    # 换更大模型 (8GB 显存下建议把 batch 降到 8~12)
    python models/yolov8_v2_train.py --model yolov8s.pt --batch 10 --name yolov8s_v2

    # 只评估已训练好的模型
    python models/yolov8_v2_train.py --mode eval --name yolov8n_v2

显存提示 (RTX 4060 8GB):
    yolov8n @ imgsz800 batch16  -> 一般可行
    yolov8s @ imgsz800 batch16  -> 可能 OOM, 把 batch 调到 8~12
    若报 CUDA out of memory: 优先降 batch, 其次降 imgsz 到 768/704。
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_DIR = PROJECT_ROOT / "runs"
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed_v2" / "dataset.yaml"


def train(args):
    print(f"\n{'='*60}")
    print(f"训练改进版 YOLO: model={args.model}  imgsz={args.imgsz}  data={args.data}")
    print(f"实验名: {args.name}")
    print(f"{'='*60}\n")

    model = YOLO(args.model)

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=str(PROJECT_DIR),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # ---- 内镜专用增强 (链条第 3 步) ----
        hsv_h=0.015,      # 色调: 轻微, 内镜色彩相对固定
        hsv_s=0.7,        # 饱和度
        hsv_v=0.4,        # 明度: 模拟内镜光照变化
        degrees=10.0,     # 旋转: 内镜无固定朝向
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        flipud=0.5,       # 上下翻转: 内镜图像无重力朝向, 可开
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,  # 最后 10 轮关掉 mosaic, 让模型在真实分布上收敛
        mixup=0.1,
        # 注意: copy_paste 在 ultralytics 中仅对"分割标签"生效;
        # 当前是 bbox 检测数据集, 这里设小值, 想用 copy_paste 需保留分割格式标签。
        copy_paste=0.1,
        erasing=0.4,
        val=True,
        plots=True,       # 产出 results.png / PR 曲线 / 混淆矩阵 -> 给 PPT
        save=True,
        save_period=10,
        device=args.device,
        workers=args.workers,
        seed=42,
        deterministic=True,
        verbose=True,
    )

    print(f"\n训练完成。权重: {PROJECT_DIR / args.name / 'weights' / 'best.pt'}")


def evaluate(args):
    best = PROJECT_DIR / args.name / "weights" / "best.pt"
    if not best.exists():
        print(f"[error] 权重不存在: {best}")
        return
    model = YOLO(str(best))

    print(f"\n>>> 在 test 集上评估 {args.name} (与 baseline 同一 test 集)")
    m = model.val(data=str(args.data), split="test", imgsz=args.imgsz)
    print("\n  ----- 测试集指标 -----")
    print(f"  mAP@0.5:       {m.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:  {m.box.map:.4f}")
    print(f"  Precision:     {m.box.mp:.4f}")
    print(f"  Recall:        {m.box.mr:.4f}")
    print("\n  把这四个数字与 baseline 的对应值并排, 就是报告里的对比表第一行。")


def main():
    ap = argparse.ArgumentParser(description="改进版 YOLO 训练 + 评估")
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt / yolov8s.pt 等")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--name", default="yolov8n_v2")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.data = Path(args.data)

    if args.mode == "train":
        train(args)
        evaluate(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
