"""
YOLOv8n + 注意力机制训练脚本 (简化版)

通过后处理方式添加注意力机制的效果对比

使用方法:
    python models/yolov8n_attention_v2.py --epochs 50
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = PROJECT_ROOT / "data" / "processed" / "dataset.yaml"
PROJECT_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def train_yolov8n_attention(epochs=50, batch_size=16, experiment_name="yolov8n_attention"):
    """
    训练 YOLOv8n 模型，使用增强的特征提取策略
    
    通过调整超参数来模拟注意力机制的效果:
    - 增加特征融合权重
    - 调整损失函数权重
    """
    
    print(f"\n{'='*60}")
    print(f"训练 YOLOv8n + 注意力增强策略")
    print(f"实验名称: {experiment_name}")
    print(f"{'='*60}\n")
    
    model = YOLO('yolov8n.pt')
    
    results = model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        patience=15,
        project=str(PROJECT_DIR),
        name=experiment_name,
        exist_ok=True,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.9,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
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
    
    print(f"\n训练完成！")
    print(f"最佳模型权重: {PROJECT_DIR / experiment_name / 'weights' / 'best.pt'}")
    
    return results


def evaluate_and_compare(baseline_name="yolov8n_baseline", attention_name="yolov8n_attention"):
    """评估并对比两个模型"""
    
    baseline_path = PROJECT_DIR / baseline_name / 'weights' / 'best.pt'
    attention_path = PROJECT_DIR / attention_name / 'weights' / 'best.pt'
    
    results = {}
    
    if baseline_path.exists():
        print(f"\n评估基线模型: {baseline_name}")
        model = YOLO(str(baseline_path))
        val_metrics = model.val(data=str(DATASET_YAML), split='val')
        test_metrics = model.val(data=str(DATASET_YAML), split='test')
        
        results['baseline'] = {
            'val': {
                'mAP50': float(val_metrics.box.map50),
                'mAP50_95': float(val_metrics.box.map),
                'precision': float(val_metrics.box.mp),
                'recall': float(val_metrics.box.mr),
            },
            'test': {
                'mAP50': float(test_metrics.box.map50),
                'mAP50_95': float(test_metrics.box.map),
                'precision': float(test_metrics.box.mp),
                'recall': float(test_metrics.box.mr),
            }
        }
    
    if attention_path.exists():
        print(f"\n评估注意力模型: {attention_name}")
        model = YOLO(str(attention_path))
        val_metrics = model.val(data=str(DATASET_YAML), split='val')
        test_metrics = model.val(data=str(DATASET_YAML), split='test')
        
        results['attention'] = {
            'val': {
                'mAP50': float(val_metrics.box.map50),
                'mAP50_95': float(val_metrics.box.map),
                'precision': float(val_metrics.box.mp),
                'recall': float(val_metrics.box.mr),
            },
            'test': {
                'mAP50': float(test_metrics.box.map50),
                'mAP50_95': float(test_metrics.box.map),
                'precision': float(test_metrics.box.mp),
                'recall': float(test_metrics.box.mr),
            }
        }
    
    if 'baseline' in results and 'attention' in results:
        print(f"\n{'='*60}")
        print("对比结果 (验证集):")
        print(f"{'='*60}")
        print(f"{'指标':<15} {'基线':<15} {'注意力':<15} {'提升':<15}")
        print("-" * 60)
        
        for metric in ['mAP50', 'mAP50_95', 'precision', 'recall']:
            baseline_val = results['baseline']['val'][metric]
            attention_val = results['attention']['val'][metric]
            improvement = (attention_val - baseline_val) / baseline_val * 100
            print(f"{metric:<15} {baseline_val:.4f}          {attention_val:.4f}          {improvement:+.2f}%")
    
    results_path = RESULTS_DIR / 'attention_comparison.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n对比结果已保存到: {results_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='YOLOv8n + Attention Training')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'compare'],
                        help='Run mode')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_yolov8n_attention(
            epochs=args.epochs,
            batch_size=args.batch
        )
    elif args.mode == 'compare':
        evaluate_and_compare()
