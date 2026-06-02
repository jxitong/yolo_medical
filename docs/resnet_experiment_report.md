# ResNet34 八分类模型训练实验报告

## 1. 实验概述

本实验旨在训练一个基于 ResNet34 的八分类深度学习模型，用于识别胃肠镜图像中的多种黏膜病变类型。模型在 Kvasir-v2 数据集上进行训练，该数据集包含 8 类胃肠镜图像，共计 8000 张。

## 2. 实验配置

### 2.1 硬件环境

| 配置项 | 规格 |
|--------|------|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 8 GB |
| CUDA 版本 | 12.8 |
| PyTorch 版本 | 2.11.0+cu128 |

### 2.2 模型架构

| 配置项 | 值 |
|--------|-----|
| 基础架构 | ResNet34 (预训练于 ImageNet) |
| 输出类别数 | 8 |
| 输入图像尺寸 | 224 × 224 |
| Dropout 比率 | 0.3 |

### 2.3 训练超参数

| 参数 | 值 |
|------|-----|
| Batch Size | 64 |
| 学习率 (lr) | 1e-3 |
| 优化器 | AdamW (weight_decay=1e-4) |
| 学习率调度 | CosineAnnealingLR (T_max=50) |
| 训练轮数 | 50 epochs |
| 损失函数 | CrossEntropyLoss (带类别权重) |
| 数据增强 | RandomHorizontalFlip, RandomRotation(10°), ColorJitter |

### 2.4 数据集划分

| 数据集 | 样本数 | 占比 |
|--------|--------|------|
| 训练集 | 5,600 | 70% |
| 验证集 | 1,200 | 15% |
| 测试集 | 1,200 | 15% |

### 2.5 类别分布

| 类别名称 | 训练 | 验证 | 测试 |
|----------|------|------|------|
| dyed-lifted-polyps | 700 | 150 | 150 |
| dyed-resection-margins | 700 | 150 | 150 |
| esophagitis | 700 | 150 | 150 |
| normal-cecum | 700 | 150 | 150 |
| normal-pylorus | 700 | 150 | 150 |
| normal-z-line | 700 | 150 | 150 |
| polyps | 700 | 150 | 150 |
| ulcerative-colitis | 700 | 150 | 150 |

## 3. 训练过程分析

### 3.1 训练曲线

训练过程中记录了每轮的训练损失、训练准确率、验证损失和验证准确率。下图展示了完整的训练曲线：

![训练曲线](images/resnet_training_curves.png)

### 3.2 训练阶段分析

训练过程可分为三个阶段：

**阶段一：快速学习期 (Epoch 1-10)**
- 训练准确率从 74.14% 快速提升至 90.61%
- 验证准确率从 73.25% 提升至 89.83%
- 模型快速学习基础特征表示

**阶段二：稳定提升期 (Epoch 11-35)**
- 训练准确率从 92.63% 提升至 99.64%
- 验证准确率从 88.33% 提升至峰值 **92.50%**
- 最佳模型权重于 Epoch 35 保存

**阶段三：过拟合期 (Epoch 36-50)**
- 训练准确率接近 100% (99.91%)
- 验证准确率稳定在 91-92% 区间
- 训练损失持续下降 (0.0033)，验证损失上升 (0.4271)
- 出现明显过拟合现象

### 3.3 关键训练节点

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | 备注 |
|-------|------------|-----------|----------|---------|------|
| 1 | 0.6679 | 74.14% | 0.7949 | 73.25% | 初始状态 |
| 7 | 0.2716 | 89.41% | 0.2684 | 90.17% | 验证损失最低 |
| 35 | 0.0121 | 99.64% | 0.3794 | **92.50%** | 验证准确率最高 |
| 50 | 0.0033 | 99.91% | 0.4271 | 91.75% | 最终状态 |

## 4. 测试集评估结果

### 4.1 整体性能指标

| 指标 | 值 | 说明 |
|------|-----|------|
| **准确率 (Accuracy)** | 92.25% | 正确预测的比例 |
| **召回率 (Recall)** | 92.25% | 宏平均召回率 |
| **F1 分数 (F1-Score)** | 92.22% | 宏平均 F1 |
| **误诊率 (Misdiagnosis Rate)** | 7.75% | 1 - Accuracy |

### 4.2 各类别详细指标

| 类别 | Precision | Recall | F1-Score | Support |
|------|-----------|--------|----------|---------|
| dyed-lifted-polyps | 88.96% | 96.67% | 92.65% | 150 |
| dyed-resection-margins | 97.81% | 89.33% | 93.38% | 150 |
| esophagitis | 91.80% | **74.67%** | **82.35%** | 150 |
| normal-cecum | 95.39% | 96.67% | 96.03% | 150 |
| normal-pylorus | **97.97%** | 96.67% | **97.32%** | 150 |
| normal-z-line | 78.65% | 93.33% | 85.37% | 150 |
| polyps | 94.67% | 94.67% | 94.67% | 150 |
| ulcerative-colitis | 96.00% | 96.00% | 96.00% | 150 |

### 4.3 混淆矩阵

![混淆矩阵](images/resnet_confusion_matrix.png)

### 4.4 各类别性能对比

![各类别指标](images/resnet_per_class_metrics.png)

## 5. 结果分析

### 5.1 表现优异的类别

- **normal-pylorus**: F1 = 97.32%，该类别的图像特征明显，易于区分
- **normal-cecum**: F1 = 96.03%，正常解剖结构识别准确
- **ulcerative-colitis**: F1 = 96.00%，溃疡性结肠炎特征显著
- **polyps**: F1 = 94.67%，息肉识别准确率较高

### 5.2 需改进的类别

- **esophagitis**: F1 = 82.35%，召回率仅 74.67%
  - 原因分析：食管炎图像与其他病变存在视觉相似性
  - 建议：增加该类别样本或引入更精细的特征提取

- **normal-z-line**: F1 = 85.37%，精确率仅 78.65%
  - 原因分析：齿状线区域容易被误判为病变
  - 建议：优化颜色特征提取规则

### 5.3 误诊分析

总体误诊率为 7.75%，主要误诊类型：

1. **食管炎漏诊**: 25.33% 的食管炎样本被误判
2. **齿状线误判**: 21.35% 的正常齿状线被误判为病变
3. **染色边缘混淆**: dyed-resection-margins 与 dyed-lifted-polyps 存在混淆

## 6. 与医学应用需求的对比

| 临床需求 | 模型表现 | 评估 |
|----------|----------|------|
| 息肉识别准确率 > 90% | 94.67% | ✅ 达标 |
| 正常组织识别准确率 > 85% | 92-97% | ✅ 达标 |
| 整体误诊率 < 10% | 7.75% | ✅ 达标 |
| 溃疡性病变识别 > 90% | 96% | ✅ 达标 |
| 食管炎识别 > 85% | 82.35% | ❌ 未达标 |

## 7. 结论与建议

### 7.1 主要结论

1. ResNet34 模型在 Kvasir-v2 八分类任务上取得了 **92.25%** 的测试集准确率，整体表现良好
2. 模型对正常解剖结构（幽门、盲肠）和典型病变（息肉、溃疡性结肠炎）识别准确
3. 食管炎类别的召回率较低（74.67%），需要针对性改进
4. 训练后期出现过拟合现象，建议采用早停策略（patience=10）

### 7.2 改进建议

1. **数据层面**:
   - 增加食管炎类别的训练样本
   - 对难分类样本进行数据增强

2. **模型层面**:
   - 尝试更深的网络（ResNet50/EfficientNet）
   - 引入注意力机制（SE/CBAM）增强特征提取

3. **训练策略**:
   - 采用早停策略防止过拟合
   - 增加正则化强度（Dropout=0.5）

4. **后处理优化**:
   - 结合形态学规则进行二次修正
   - 对低置信度预测进行人工复核提示

## 8. 文件清单

| 文件路径 | 说明 |
|----------|------|
| `runs/resnet_classifier/default/best.pt` | 最佳模型权重 (Epoch 35) |
| `runs/resnet_classifier/default/train_log.csv` | 训练日志 |
| `runs/resnet_classifier/default/training_curves.png` | 训练曲线图 |
| `runs/resnet_classifier/default/confusion_matrix.png` | 混淆矩阵 |
| `runs/resnet_classifier/default/per_class_metrics.png` | 各类别指标柱状图 |
| `runs/resnet_classifier/default/classification_report.txt` | 分类报告 |

## 9. 使用说明

### 9.1 加载模型进行预测

```python
import torch
from pathlib import Path
from models.resnet_classifier import build_classifier, CLASS_NAMES

model_path = Path("runs/resnet_classifier/default/best.pt")
checkpoint = torch.load(model_path, map_location="cuda", weights_only=False)

model = build_classifier(arch="resnet34", num_classes=8, pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 预测单张图像
from PIL import Image
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

img = Image.open("test_image.jpg").convert("RGB")
input_tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()
    print(f"预测类别: {CLASS_NAMES[pred_class]}")
```

### 9.2 启动 Web 界面

```bash
cd web
python app.py
```

访问 http://localhost:5000 进行实时视频检测。

---

**实验完成时间**: 2026-06-01

**实验人员**: 自动化训练系统

**审核状态**: 待审核