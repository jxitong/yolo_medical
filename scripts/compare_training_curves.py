import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_training_log(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return None

def plot_comparison():
    resnet_log = load_training_log(PROJECT_ROOT / "runs" / "resnet_classifier" / "default" / "train_log.csv")
    vit_scratch_log = load_training_log(PROJECT_ROOT / "runs" / "vit_classifier" / "default" / "train_log.csv")
    vit_pretrained_log = load_training_log(PROJECT_ROOT / "runs" / "vit_pretrained" / "vit_pretrained_full" / "train_log.csv")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {
        "ResNet34": "#2196F3",
        "ViT (Scratch)": "#FF5722",
        "ViT (Pretrained)": "#4CAF50",
    }
    
    ax_loss = axes[0, 0]
    if resnet_log is not None:
        ax_loss.plot(resnet_log["epoch"], resnet_log["val_loss"], label="ResNet34", color=colors["ResNet34"], linewidth=2)
    if vit_scratch_log is not None:
        ax_loss.plot(vit_scratch_log["epoch"], vit_scratch_log["val_loss"], label="ViT (Scratch)", color=colors["ViT (Scratch)"], linewidth=2)
    if vit_pretrained_log is not None:
        ax_loss.plot(vit_pretrained_log["epoch"], vit_pretrained_log["val_loss"], label="ViT (Pretrained)", color=colors["ViT (Pretrained)"], linewidth=2)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Validation Loss")
    ax_loss.set_title("Validation Loss Comparison")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)
    
    ax_acc = axes[0, 1]
    if resnet_log is not None:
        ax_acc.plot(resnet_log["epoch"], resnet_log["val_acc"], label="ResNet34", color=colors["ResNet34"], linewidth=2)
    if vit_scratch_log is not None:
        ax_acc.plot(vit_scratch_log["epoch"], vit_scratch_log["val_acc"], label="ViT (Scratch)", color=colors["ViT (Scratch)"], linewidth=2)
    if vit_pretrained_log is not None:
        ax_acc.plot(vit_pretrained_log["epoch"], vit_pretrained_log["val_acc"], label="ViT (Pretrained)", color=colors["ViT (Pretrained)"], linewidth=2)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation Accuracy")
    ax_acc.set_title("Validation Accuracy Comparison")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)
    
    ax_train_loss = axes[1, 0]
    if resnet_log is not None:
        ax_train_loss.plot(resnet_log["epoch"], resnet_log["train_loss"], label="ResNet34", color=colors["ResNet34"], linewidth=2)
    if vit_scratch_log is not None:
        ax_train_loss.plot(vit_scratch_log["epoch"], vit_scratch_log["train_loss"], label="ViT (Scratch)", color=colors["ViT (Scratch)"], linewidth=2)
    if vit_pretrained_log is not None:
        ax_train_loss.plot(vit_pretrained_log["epoch"], vit_pretrained_log["train_loss"], label="ViT (Pretrained)", color=colors["ViT (Pretrained)"], linewidth=2)
    ax_train_loss.set_xlabel("Epoch")
    ax_train_loss.set_ylabel("Training Loss")
    ax_train_loss.set_title("Training Loss Comparison")
    ax_train_loss.legend()
    ax_train_loss.grid(True, alpha=0.3)
    
    ax_bar = axes[1, 1]
    models = ["ResNet34", "ViT (Scratch)", "ViT (Pretrained)"]
    
    best_accs = []
    if resnet_log is not None:
        best_accs.append(resnet_log["val_acc"].max())
    else:
        best_accs.append(0)
    
    if vit_scratch_log is not None:
        best_accs.append(vit_scratch_log["val_acc"].max())
    else:
        best_accs.append(0)
    
    if vit_pretrained_log is not None:
        best_accs.append(vit_pretrained_log["val_acc"].max())
    else:
        best_accs.append(0)
    
    bars = ax_bar.bar(models, best_accs, color=[colors[m] for m in models])
    ax_bar.set_ylabel("Best Validation Accuracy")
    ax_bar.set_title("Best Accuracy Comparison")
    ax_bar.set_ylim(0, 1.0)
    
    for bar, acc in zip(bars, best_accs):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                   f"{acc:.2%}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    
    plt.tight_layout()
    
    output_path = PROJECT_ROOT / "results" / "model_comparison_curves.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"[INFO] Comparison curves saved to: {output_path}")
    
    return {
        "ResNet34": best_accs[0],
        "ViT (Scratch)": best_accs[1],
        "ViT (Pretrained)": best_accs[2],
    }

if __name__ == "__main__":
    results = plot_comparison()
    print("\n[INFO] Best Validation Accuracy Summary:")
    for model, acc in results.items():
        print(f"  {model}: {acc:.2%}")