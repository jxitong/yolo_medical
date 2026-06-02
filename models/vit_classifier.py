import argparse
import csv
import math
import os
import random
import sys
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms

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


class PatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    def __init__(self, embed_dim: int = 768, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_classes: int = 1000,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        cls_output = x[:, 0]
        x = self.head(cls_output)
        return x


def build_vit_classifier(
    model_name: str = "vit_base_patch16_224",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
) -> nn.Module:
    config_map = {
        "vit_base_patch16_224": {
            "img_size": 224,
            "patch_size": 16,
            "embed_dim": 768,
            "depth": 12,
            "num_heads": 12,
            "mlp_ratio": 4.0,
        },
        "vit_small_patch16_224": {
            "img_size": 224,
            "patch_size": 16,
            "embed_dim": 384,
            "depth": 8,
            "num_heads": 6,
            "mlp_ratio": 4.0,
        },
        "vit_tiny_patch16_224": {
            "img_size": 224,
            "patch_size": 16,
            "embed_dim": 192,
            "depth": 4,
            "num_heads": 3,
            "mlp_ratio": 4.0,
        },
    }

    config = config_map.get(model_name, config_map["vit_base_patch16_224"])

    model = VisionTransformer(
        img_size=config["img_size"],
        patch_size=config["patch_size"],
        in_channels=3,
        embed_dim=config["embed_dim"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        mlp_ratio=config["mlp_ratio"],
        dropout=0.1,
        num_classes=num_classes,
    )

    return model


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
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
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


def train_classifier(
    data_root: Path,
    exp_name: str = "default",
    model_name: str = "vit_base_patch16_224",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    img_size: int = 224,
    seed: int = 42,
    device: str = "auto",
    patience: int = 10,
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

    output_dir = PROJECT_ROOT / "runs" / "vit_classifier" / exp_name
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

    num_workers = 4 if device == "cuda" else 0
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device == "cuda"), drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device == "cuda"), drop_last=False,
    )

    print(f"[INFO] 构建 ViT 模型: {model_name} (无预训练权重，从头训练)")
    model = build_vit_classifier(model_name=model_name, num_classes=NUM_CLASSES, pretrained=False)
    model = model.to(device_obj)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] 模型参数: {total_params:,} (可训练: {trainable_params:,})")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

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
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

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
                    "model_type": "vit",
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
    axes[0].set_title("ViT Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_list, train_acc, label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs_list, val_acc, label="Val Acc", marker="s", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("ViT Accuracy Curve")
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
    ax.set_title("ViT Confusion Matrix")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 混淆矩阵已保存: {cm_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="ViT 八分类训练 (Kvasir-v2) - 手动构建模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=str, default="data/classification_v2",
                        help="分类数据集根目录")
    parser.add_argument("--exp-name", type=str, default="default",
                        help="实验名称")
    parser.add_argument("--model-name", type=str, default="vit_base_patch16_224",
                        choices=["vit_base_patch16_224", "vit_small_patch16_224", "vit_tiny_patch16_224"],
                        help="ViT 模型配置")
    parser.add_argument("--epochs", type=int, default=30,
                        help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="批大小")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="学习率")
    parser.add_argument("--img-size", type=int, default=224,
                        help="输入图像尺寸")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="训练设备")
    parser.add_argument("--patience", type=int, default=10,
                        help="早停耐心值")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_classifier(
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
    )