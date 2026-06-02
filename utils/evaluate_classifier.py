import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score, f1_score, classification_report, confusion_matrix

CLASS_NAMES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]

NUM_CLASSES = len(CLASS_NAMES)


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.classes = CLASS_NAMES
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples = []
        self.targets = []

        for class_name, class_idx in self.class_to_idx.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((str(img_path), class_idx))
                    self.targets.append(class_idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target


def build_classifier(num_classes: int = NUM_CLASSES):
    model = models.resnet34(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(in_features, num_classes),
    )
    return model


def get_transforms():
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])


def evaluate():
    model_path = Path(r"E:\homework\runs\resnet_classifier\default\best.pt")
    test_dir = Path(r"E:\homework\data\classification_v2\test")
    output_dir = Path(r"E:\homework\runs\resnet_classifier\default")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    checkpoint = torch.load(model_path, map_location=device)
    print(f"[INFO] Loaded checkpoint from epoch {checkpoint['epoch']} with val_acc={checkpoint['val_acc']:.4f}")

    model = build_classifier(num_classes=checkpoint.get("num_classes", NUM_CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    test_dataset = TestDataset(test_dir, transform=get_transforms())
    print(f"[INFO] Test dataset: {len(test_dataset)} images")

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    accuracy = accuracy_score(all_targets, all_preds)
    recall = recall_score(all_targets, all_preds, average="macro")
    f1 = f1_score(all_targets, all_preds, average="macro")
    misdiagnosis_rate = 1.0 - accuracy

    print(f"\n{'='*60}")
    print("Test Set Evaluation Results")
    print(f"{'='*60}")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Recall (Macro):  {recall:.4f}")
    print(f"F1-Score (Macro): {f1:.4f}")
    print(f"Misdiagnosis Rate: {misdiagnosis_rate:.4f}")
    print(f"{'='*60}\n")

    report = classification_report(
        all_targets,
        all_preds,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    report_path = output_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Test Set Evaluation Results\n")
        f.write(f"{'='*60}\n")
        f.write(f"Accuracy:         {accuracy:.4f}\n")
        f.write(f"Recall (Macro):  {recall:.4f}\n")
        f.write(f"F1-Score (Macro): {f1:.4f}\n")
        f.write(f"Misdiagnosis Rate: {misdiagnosis_rate:.4f}\n")
        f.write(f"{'='*60}\n\n")
        f.write(report)
    print(f"[INFO] Classification report saved: {report_path}")

    cm = confusion_matrix(all_targets, all_preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix - Test Set", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved: {cm_path}")

    per_class_report = classification_report(
        all_targets,
        all_preds,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    precisions = [per_class_report[name]["precision"] for name in CLASS_NAMES]
    recalls = [per_class_report[name]["recall"] for name in CLASS_NAMES]
    f1s = [per_class_report[name]["f1-score"] for name in CLASS_NAMES]

    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width, precisions, width, label="Precision", color="#4C72B0")
    bars2 = ax.bar(x, recalls, width, label="Recall", color="#55A868")
    bars3 = ax.bar(x + width, f1s, width, label="F1-Score", color="#C44E52")

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Metrics - Test Set", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    plt.tight_layout()
    metrics_path = output_dir / "per_class_metrics.png"
    plt.savefig(metrics_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Per-class metrics saved: {metrics_path}")

    print(f"\n[INFO] All outputs saved to: {output_dir}")


if __name__ == "__main__":
    evaluate()