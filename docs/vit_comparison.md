# 医学图像分类模型对比实验报告

## 实验背景

本研究旨在对比分析三种深度学习模型在医学图像分类任务上的性能表现，为医学内窥镜图像的病变分类提供技术参考。实验使用Kvasir-dataset-v2数据集，包含8类病变图像。

## 实验方法

### 数据集

- **数据来源**: Kvasir-dataset-v2
- **类别数量**: 8类（dyed-lifted-polyps, dyed-resection-margins, esophagitis, normal-cecum, normal-pylorus, normal-z-line, polyps, ulcerative-colitis）
- **数据划分**: 70%训练集（5600样本），15%验证集（1200样本），15%测试集
- **图像预处理**: 224×224分辨率，ImageNet标准化

### 模型配置

| 模型 | 参数量 | 训练策略 | 学习率 | Batch Size |
|------|--------|----------|--------|------------|
| ResNet34 | ~21M | 从头训练 | 3e-4 | 32 |
| ViT (Scratch) | ~22M | 从头训练 | 3e-4 | 16 |
| ViT (Pretrained) | ~86M | ImageNet预训练微调 | 1e-4 | 64 |

### 训练环境

- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB)
- **框架**: PyTorch + timm/torchvision
- **优化器**: AdamW (weight_decay=0.05)
- **调度器**: CosineAnnealingLR
- **早停**: patience=10

## 实验结果

### 性能对比

| 模型 | 最佳验证准确率 | 最佳Epoch | 训练准确率 | 验证损失 |
|------|---------------|-----------|------------|----------|
| ResNet34 | 92.50% | 35 | 99.91% | 0.3794 |
| ViT (Scratch) | 78.42% | 43 | 82.02% | 0.5172 |
| ViT (Pretrained) | **93.75%** | 11 | 99.88% | 0.1961 |

### 各类别性能对比

#### ViT (Pretrained) 分类报告

| 类别 | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| dyed-lifted-polyps | 94.59% | 93.33% | 93.96% |
| dyed-resection-margins | 95.36% | 96.00% | 95.68% |
| esophagitis | 89.31% | 78.00% | 83.27% |
| normal-cecum | 98.03% | 99.33% | 98.68% |
| normal-pylorus | 100.00% | 97.33% | 98.65% |
| normal-z-line | 80.12% | 91.33% | 85.36% |
| polyps | 96.58% | 94.00% | 95.27% |
| ulcerative-colitis | 95.48% | 98.67% | 97.05% |

### 训练曲线分析

![模型对比曲线](images/model_comparison_curves.png)

## 结果分析

### 1. 预训练权重的优势

ViT (Pretrained) 仅需11个epoch即达到最佳性能，而从头训练的模型需要更多epoch：
- **收敛速度**: 预训练ViT收敛速度比从头训练ViT快约4倍
- **初始性能**: 第1个epoch验证准确率已达89.33%，远超从头训练ViT的54.58%

### 2. 架构差异分析

**ResNet34 (CNN架构)**:
- 基于局部卷积操作，擅长捕捉局部纹理特征
- 训练稳定，收敛平滑
- 对医学图像的纹理特征敏感

**ViT (Transformer架构)**:
- 基于全局自注意力机制，捕捉长距离依赖
- 从头训练需要大量数据和长时间训练
- 预训练权重带来强大的特征提取能力

### 3. 训练策略对比

| 策略 | 优势 | 适用场景 |
|------|------|----------|
| 从头训练 | 完全定制化，无外部依赖 | 大规模数据集，特定领域 |
| 预训练微调 | 快速收敛，高性能 | 中小规模数据集，通用任务 |

### 4. 显存与效率

- **ViT (Pretrained)**: GPU显存使用约5.5GB/6GB，batch_size=64
- **ViT (Scratch)**: GPU显存使用约2GB，batch_size=16
- **ResNet34**: GPU显存使用约3GB，batch_size=32

## 结论与建议

### 主要结论

1. **ImageNet预训练权重对ViT在医学图像分类任务上具有显著提升作用**，验证准确率从78.42%提升至93.75%
2. **预训练ViT性能优于ResNet34**，提升约1.25%
3. **从头训练ViT在中小规模数据集上表现不佳**，建议使用预训练权重

### 适用场景建议

| 场景 | 推荐模型 | 理由 |
|------|----------|------|
| 实时检测系统 | ResNet34 | 推理速度快，显存占用小 |
| 高精度诊断 | ViT (Pretrained) | 准确率最高，分类置信度高 |
| 资源受限环境 | ResNet34 | 参数量小，易于部署 |

### 后续工作

1. 探索更大的预训练模型（如ViT-Large）
2. 结合数据增强提升从头训练ViT性能
3. 多模型集成策略研究

---

**实验日期**: 2026-06-02
**实验环境**: yolo_medical conda环境
**GPU**: NVIDIA RTX 4060 Laptop (8GB)