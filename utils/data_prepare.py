import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"
LABELS_DIR = PROCESSED_DIR / "labels"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

CLASS_NAMES = ["polyp"]
NUM_CLASSES = 1


def mask_array_to_yolo_bbox(mask_arr: np.ndarray, img_w: int, img_h: int):
    if len(mask_arr.shape) == 3:
        mask_gray = cv2.cvtColor(mask_arr, cv2.COLOR_RGB2GRAY)
    else:
        mask_gray = mask_arr

    _, binary = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        norm_w = w / img_w
        norm_h = h / img_h
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))
        bboxes.append(f"0 {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

    return bboxes


def load_and_process_dataset():
    from datasets import load_dataset

    print("正在从 Hugging Face 加载 Kvasir-SEG 数据集...")
    dataset = load_dataset("kowndinya23/Kvasir-SEG")
    print(f"数据集加载完成: {dataset}")

    train_ds = dataset["train"]
    val_ds = dataset["validation"]

    all_data = []
    for item in tqdm(train_ds, desc="处理训练集数据"):
        all_data.append(("train", item))
    for item in tqdm(val_ds, desc="处理验证集数据"):
        all_data.append(("val_origin", item))

    print(f"总数据量: {len(all_data)}")

    import random
    random.seed(42)
    random.shuffle(all_data)

    n_total = len(all_data)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    train_data = all_data[:n_train]
    val_data = all_data[n_train : n_train + n_val]
    test_data = all_data[n_train + n_val :]

    print(f"训练集: {len(train_data)}, 验证集: {len(val_data)}, 测试集: {len(test_data)}")

    splits = {"train": train_data, "val": val_data, "test": test_data}

    for split_name, data_list in splits.items():
        img_out = IMAGES_DIR / split_name
        lbl_out = LABELS_DIR / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        saved = 0
        skipped = 0
        for idx, (_, item) in enumerate(tqdm(data_list, desc=f"保存 {split_name}")):
            pil_image = item["image"]
            pil_mask = item["annotation"]
            name = item.get("name", f"img_{idx}")

            if isinstance(name, str):
                stem = Path(name).stem
            else:
                stem = f"img_{idx}"

            img_arr = np.array(pil_image)
            mask_arr = np.array(pil_mask)

            if img_arr.size == 0 or mask_arr.size == 0:
                skipped += 1
                continue

            img_h, img_w = img_arr.shape[:2]

            bboxes = mask_array_to_yolo_bbox(mask_arr, img_w, img_h)
            if len(bboxes) == 0:
                skipped += 1
                continue

            img_filename = f"{stem}.jpg"
            cv2.imwrite(str(img_out / img_filename), cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR))

            label_name = f"{stem}.txt"
            with open(lbl_out / label_name, "w") as f:
                f.write("\n".join(bboxes))

            saved += 1

        print(f"  {split_name}: 保存 {saved}, 跳过 {skipped}")

    return n_total


def create_dataset_yaml():
    yaml_content = """train: images/train
val: images/val
test: images/test

nc: {nc}
names: {names}
""".format(nc=NUM_CLASSES, names=CLASS_NAMES)
    yaml_path = PROCESSED_DIR / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"dataset.yaml 已生成: {yaml_path}")
    return yaml_path


def main():
    load_and_process_dataset()
    create_dataset_yaml()
    print("数据预处理完成！")


if __name__ == "__main__":
    main()
