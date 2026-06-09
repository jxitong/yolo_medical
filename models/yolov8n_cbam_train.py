"""
YOLOv8n + CBAM 训练脚本

为保证与基线(yolov8n_train.py)的公平对比,除"是否嵌入 CBAM"这一唯一变量外,
全部超参数、数据增强、随机种子均与基线保持完全一致。这样得到的指标差异
才能归因于注意力机制本身,可直接写进对比实验报告。

用法:
    conda activate yolo_medical
    python models/yolov8n_cbam_train.py train   # 训练
    python models/yolov8n_cbam_train.py val     # 验证集评估
    python models/yolov8n_cbam_train.py test    # 测试集评估
"""

import sys
from pathlib import Path

# 导入即完成 CBAM 注册;build_cbam_yolo 用于构建模型
from yolo_cbam import build_cbam_yolo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "processed" / "dataset.yaml"
PROJECT_DIR = PROJECT_ROOT / "runs"
EXPERIMENT_NAME = "yolov8n_cbam"


def train_cbam():
    # 加载嵌入 CBAM 的模型 + 预训练权重迁移
    model = build_cbam_yolo(pretrained=True)

    # 下列超参数与 yolov8n_train.py 的基线逐项对齐
    results = model.train(
        data=str(DATASET_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,
        project=str(PROJECT_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=True,
        pretrained=False,  # 权重已在 build_cbam_yolo 中迁移,这里不再覆盖
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        label_smoothing=0.0,
        nbs=64,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.4,
        val=True,
        plots=True,
        save=True,
        save_period=10,
        device=0,
        workers=4,
        seed=42,
        deterministic=True,
        verbose=True,
    )

    print("\n训练完成！")
    print(f"最佳模型权重: {PROJECT_DIR / EXPERIMENT_NAME / 'weights' / 'best.pt'}")
    print(f"最后模型权重: {PROJECT_DIR / EXPERIMENT_NAME / 'weights' / 'last.pt'}")
    return results


def _load_best():
    """加载训练好的 CBAM 权重。注意:导入 yolo_cbam 已完成注册,
    否则反序列化含自定义 CBAM 的模型会失败。"""
    from ultralytics import YOLO

    best = PROJECT_DIR / EXPERIMENT_NAME / "weights" / "best.pt"
    if not best.exists():
        print(f"模型权重不存在: {best}")
        return None
    return YOLO(str(best))


def _report(metrics, split):
    print(f"\n{split} 评估结果:")
    print(f"  mAP@0.5:       {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:  {metrics.box.map:.4f}")
    print(f"  Precision:     {metrics.box.mp:.4f}")
    print(f"  Recall:        {metrics.box.mr:.4f}")


def validate_model():
    model = _load_best()
    if model is None:
        return
    metrics = model.val(data=str(DATASET_YAML), split="val")
    _report(metrics, "验证集")
    return metrics


def test_model():
    model = _load_best()
    if model is None:
        return
    metrics = model.val(data=str(DATASET_YAML), split="test")
    _report(metrics, "测试集")
    return metrics


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"

    if mode == "train":
        train_cbam()
    elif mode == "val":
        validate_model()
    elif mode == "test":
        test_model()
    else:
        print(f"未知模式: {mode}")
        print("用法: python models/yolov8n_cbam_train.py [train|val|test]")
