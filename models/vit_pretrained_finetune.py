import argparse
import csv
import os
import random
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from torchvision.models import vit_b_16, ViT_B_16_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])


class SafeImageFolder(torch.utils.data.Dataset):
    def __init__(self, root: Path, transform=None, class_names: list = None):
        self.root = Path(root)
        self.transform = transform
        if class_names is not None:
            self.classes = class_names
        else:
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
        from PIL import Image
        path, target = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target

    def get_class_counts(self) -> dict:
        from collections import Counter
        counts = Counter(self.targets)
        for idx in range(len(self.classes)):
            if idx not in counts:
                counts[idx] = 0
        return dict(counts)


def compute_class_weights(class_counts: dict, num_classes: int) -> torch.Tensor:
    total = sum(class_counts.values())
    weights = []
    for c in range(num_classes):
        n_c = class_counts.get(c, 0)
        if n_c == 0:
            warnings.warn(f"类别 {c} ({CLASS_NAMES[c] if c < len(CLASS_NAMES) else 'unknown'}) 样本数为 0")
            n_c = 1
        w_c = total / (num_classes * n_c) if total > 0 else 1.0
        weights.append(w_c)
    return torch.tensor(weights, dtype=torch.float32)


def build_pretrained_vit(
    model_name: str = "vit_b_16",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    if model_name == "vit_b_16" or model_name == "vit_base_patch16_224":
        if pretrained:
            weights = ViT_B_16_Weights.IMAGENET1K_V1
            model = vit_b_16(weights=weights)
            model.heads.head = nn.Linear(model.hidden_dim, num_classes)
        else:
            model = vit_b_16(num_classes=num_classes)
        
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in model.heads.head.parameters():
                param.requires_grad = True
        return model
    else:
        try:
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
            )
            if freeze_backbone:
                for param in model.parameters():
                    param.requires_grad = False
                if hasattr(model, 'head'):
                    for param in model.head.parameters():
                        param.requires_grad = True
                elif hasattr(model, 'fc'):
                    for param in model.fc.parameters():
                        param.requires_grad = True
            return model
        except Exception as e:
            print(f"[WARN] timm加载失败: {e}, 使用torchvision vit_b_16")
            weights = ViT_B_16_Weights.IMAGENET1K_V1
            model = vit_b_16(weights=weights)
            model.heads.head = nn.Linear(model.hidden_dim, num_classes)
            if freeze_backbone:
                for param in model.parameters():
                    param.requires_grad = False
                for param in model.heads.head.parameters():
                    param.requires_grad = True
            return model


def train_pretrained_vit(
    data_root: Path,
    exp_name: str = "pretrained_finetune",
    model_name: str = "vit_base_patch16_224",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-4,
    img_size: int = 224,
    seed: int = 42,
    device: str = "auto",
    patience: int = 10,
    freeze_backbone: bool = False,
) -> Path:
    set_seed(seed)

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
            print(f"[INFO] 使用 CUDA: {torch.cuda.get_device_name(0)}")
            print(f"[INFO] 显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            device = "cpu"
            warnings.warn("CUDA 不可用，使用 CPU")
    device_obj = torch.device(device)

    output_dir = PROJECT_ROOT / "runs" / "vit_pretrained" / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "val"

    if not train_dir.exists():
        print(f"[ERROR] 训练集目录不存在: {train_dir}", file=sys.stderr)
        sys.exit(1)

    train_dataset = SafeImageFolder(train_dir, transform=get_transforms(img_size, is_train=True))
    val_dataset = SafeImageFolder(val_dir, transform=get_transforms(img_size, is_train=False))

    train_counts = train_dataset.get_class_counts()
    val_counts = val_dataset.get_class_counts()

    print(f"[INFO] 训练集: {len(train_dataset)} 样本")
    print(f"[INFO] 验证集: {len(val_dataset)} 样本")

    if len(train_dataset) == 0:
        print("[ERROR] 训练集为空", file=sys.stderr)
        sys.exit(1)

    class_weights = compute_class_weights(train_counts, NUM_CLASSES)
    class_weights = class_weights.to(device_obj)

    num_workers = 0
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device == "cuda"), drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device == "cuda"), drop_last=False,
    )

    print(f"[INFO] 构建 ViT 模型: {model_name} (ImageNet预训练权重)")
    if freeze_backbone:
        print("[INFO] 冻结骨干网络，仅训练分类头")
    model = build_pretrained_vit(model_name=model_name, num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=freeze_backbone)

    model = model.to(device_obj)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] 模型参数: {total_params:,} (可训练: {trainable_params:,})")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    use_amp = device == "cuda"

    best_acc = -1.0
    best_epoch = -1
    history = []
    no_improve_count = 0

    csv_path = output_dir / "train_log.csv"
    csv_fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:
                images = images.to(device_obj)
                labels = labels.to(device_obj)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            scheduler.step()

            train_loss = running_loss / total if total > 0 else 0.0
            train_acc = correct / total if total > 0 else 0.0

            model.eval()
            val_loss_sum = 0.0
            val_total = 0
            val_correct = 0
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device_obj)
                    labels = labels.to(device_obj)

                    with torch.cuda.amp.autocast(enabled=use_amp):
                        outputs = model(images)
                        loss = criterion(outputs, labels)

                    val_loss_sum += loss.item() * images.size(0)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

                    all_preds.extend(predicted.cpu().tolist())
                    all_targets.extend(labels.cpu().tolist())

            val_loss = val_loss_sum / val_total if val_total > 0 else 0.0
            val_acc = val_correct / val_total if val_total > 0 else 0.0

            row = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.4f}",
                "train_acc": f"{train_acc:.4f}",
                "val_loss": f"{val_loss:.4f}",
                "val_acc": f"{val_acc:.4f}",
            }
            writer.writerow(row)
            csv_file.flush()

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            })

            if device == "cuda":
                mem_used = torch.cuda.max_memory_allocated() / 1024**3
                mem_reserved = torch.cuda.max_memory_reserved() / 1024**3
                print(
                    f"  Epoch [{epoch}/{epochs}] "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                    f"GPU显存: {mem_used:.2f}/{mem_reserved:.2f} GB"
                )
            else:
                print(
                    f"  Epoch [{epoch}/{epochs}] "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
                )

            if val_acc >= best_acc:
                best_acc = val_acc
                best_epoch = epoch
                no_improve_count = 0
                best_path = output_dir / "best.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": best_acc,
                    "model_name": model_name,
                    "num_classes": NUM_CLASSES,
                    "class_names": CLASS_NAMES,
                    "model_type": "vit_pretrained",
                    "pretrained": True,
                }, best_path)
            else:
                no_improve_count += 1
                if no_improve_count >= patience:
                    print(f"\n[INFO] 早停触发！连续 {patience} 个 epoch 无提升")
                    break

    print(f"\n[INFO] 训练完成！最佳 epoch={best_epoch}, val_acc={best_acc:.4f}")
    print(f"[INFO] 最佳权重: {best_path.resolve()}")

    _plot_training_curves(history, output_dir / "training_curves.png")

    _evaluate_and_report(model, val_loader, device_obj, output_dir)

    return best_path


def _plot_training_curves(history: list, save_path: Path) -> None:
    epochs_list = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_list, train_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs_list, val_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("ViT (Pretrained) Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_list, train_acc, label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs_list, val_acc, label="Val Acc", marker="s", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("ViT (Pretrained) Accuracy Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _evaluate_and_report(model, val_loader, device, output_dir) -> None:
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    report = classification_report(
        all_targets, all_preds,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    report_path = output_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[INFO] 分类报告已保存: {report_path}")

    cm = confusion_matrix(all_targets, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("ViT (Pretrained) Confusion Matrix")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 混淆矩阵已保存: {cm_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="ViT ImageNet预训练微调 (Kvasir-v2) - 使用timm库",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=str, default="data/classification_v2",
                        help="分类数据集根目录")
    parser.add_argument("--exp-name", type=str, default="pretrained_finetune",
                        help="实验名称")
    parser.add_argument("--model-name", type=str, default="vit_base_patch16_224",
                        help="ViT 模型名称 (timm支持的所有ViT模型)")
    parser.add_argument("--epochs", type=int, default=30,
                        help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="批大小")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="学习率 (微调建议使用较小学习率)")
    parser.add_argument("--img-size", type=int, default=224,
                        help="输入图像尺寸")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="训练设备")
    parser.add_argument("--patience", type=int, default=10,
                        help="早停耐心值")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="冻结骨干网络，仅训练分类头")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_pretrained_vit(
        data_root=Path(args.data_root),
        exp_name=args.exp_name,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        seed=args.seed,
        device=args.device,
        patience=args.patience,
        freeze_backbone=args.freeze_backbone,
    )