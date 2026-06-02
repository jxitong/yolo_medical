import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "kvasir-dataset-v2"
OUTPUT_DIR = PROJECT_ROOT / "data" / "classification_v2"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

CLASS_NAMES = sorted([
    d.name for d in SOURCE_DIR.iterdir()
    if d.is_dir() and not d.name.startswith(".")
])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def prepare_kvasir_v2():
    random.seed(SEED)

    print(f"Kvasir-v2 数据准备")
    print(f"源目录: {SOURCE_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"类别数: {len(CLASS_NAMES)}")
    print(f"类别: {CLASS_NAMES}")

    if not SOURCE_DIR.exists():
        print(f"[ERROR] 源目录不存在: {SOURCE_DIR}")
        return

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    total_train = 0
    total_val = 0
    total_test = 0

    for class_name in CLASS_NAMES:
        class_dir = SOURCE_DIR / class_name
        images = sorted([
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if not images:
            print(f"  [WARN] {class_name}: 无图像文件，跳过")
            continue

        random.shuffle(images)

        n_total = len(images)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)

        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]

        splits = {"train": train_images, "val": val_images, "test": test_images}

        for split_name, split_images in splits.items():
            split_class_dir = OUTPUT_DIR / split_name / class_name
            split_class_dir.mkdir(parents=True, exist_ok=True)

            for img_path in tqdm(split_images, desc=f"{class_name}/{split_name}", leave=False):
                dst = split_class_dir / img_path.name
                if not dst.exists():
                    shutil.copy2(str(img_path), str(dst))

        total_train += len(train_images)
        total_val += len(val_images)
        total_test += len(test_images)

        print(f"  {class_name}: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")

    dataset_info = {
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "class_to_idx": class_to_idx,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "total_train": total_train,
        "total_val": total_val,
        "total_test": total_test,
    }

    import yaml
    info_path = OUTPUT_DIR / "dataset_info.yaml"
    with open(info_path, "w", encoding="utf-8") as f:
        yaml.dump(dataset_info, f, default_flow_style=False, allow_unicode=True)

    print(f"\n数据准备完成！")
    print(f"  训练集: {total_train}")
    print(f"  验证集: {total_val}")
    print(f"  测试集: {total_test}")
    print(f"  配置文件: {info_path}")


if __name__ == "__main__":
    prepare_kvasir_v2()
