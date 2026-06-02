from ultralytics import YOLO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "processed" / "dataset.yaml"
PROJECT_DIR = PROJECT_ROOT / "runs"
EXPERIMENT_NAME = "yolov8n_baseline"


def train_baseline():
    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(DATASET_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,
        project=str(PROJECT_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=True,
        pretrained=True,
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
        pose=12.0,
        kobj=2.0,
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
        crop_fraction=1.0,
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


def validate_model():
    best_model_path = PROJECT_DIR / EXPERIMENT_NAME / "weights" / "best.pt"
    if not best_model_path.exists():
        print(f"模型权重不存在: {best_model_path}")
        return

    model = YOLO(str(best_model_path))

    metrics = model.val(data=str(DATASET_YAML), split="val")

    print("\n验证集评估结果:")
    print(f"  mAP@0.5:       {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:  {metrics.box.map:.4f}")
    print(f"  Precision:      {metrics.box.mp:.4f}")
    print(f"  Recall:         {metrics.box.mr:.4f}")

    return metrics


def test_model():
    best_model_path = PROJECT_DIR / EXPERIMENT_NAME / "weights" / "best.pt"
    if not best_model_path.exists():
        print(f"模型权重不存在: {best_model_path}")
        return

    model = YOLO(str(best_model_path))

    metrics = model.val(data=str(DATASET_YAML), split="test")

    print("\n测试集评估结果:")
    print(f"  mAP@0.5:       {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:  {metrics.box.map:.4f}")
    print(f"  Precision:      {metrics.box.mp:.4f}")
    print(f"  Recall:         {metrics.box.mr:.4f}")

    return metrics


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "train"

    if mode == "train":
        train_baseline()
    elif mode == "val":
        validate_model()
    elif mode == "test":
        test_model()
    else:
        print(f"未知模式: {mode}")
        print("用法: python yolov8n_train.py [train|val|test]")
