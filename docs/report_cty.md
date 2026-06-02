# 基于YOLO的实时胃肠镜黏膜病变检测系统的开发

**作者**：崔天昱 2451783

---

## 摘要

本研究开发了一套基于深度学习的实时胃肠镜黏膜病变检测系统，采用"检测-分类"两阶段流水线架构。检测阶段使用YOLOv8n对息肉区域进行定位，分类阶段采用ResNet34或ViT对检测到的病变进行八分类识别，中间辅以形态学后处理规则过滤误检。系统基于Flask框架实现了Web可视化界面，支持实时视频检测、模型切换、GradCAM注意力可视化等功能。实验结果表明，YOLOv8n检测模型在Kvasir-SEG数据集上达到mAP@0.5=0.907；在Kvasir-v2八分类任务上，ImageNet预训练微调的ViT-B/16以93.75%的验证准确率优于ResNet34（92.50%）和从头训练的ViT-Small（78.42%）。系统整体误诊率低于8%，可满足临床辅助筛查需求。

**关键词**：胃肠镜；息肉检测；YOLOv8；ResNet；Vision Transformer；迁移学习

---

## 1 引言

### 1.1 研究背景与意义

胃肠镜检查是消化道疾病筛查与诊断的金标准，在结直肠癌及癌前病变的早期检出中发挥着不可替代的作用[1]。然而，传统人工阅片方式存在漏检率高（常规结肠镜息肉漏检率可达22%–28%）、主观性强、工作负荷大等问题。计算机辅助检测（CADe）与诊断（CADx）系统能够有效降低漏检率、提高诊断一致性，具有重要的临床价值。

### 1.2 国内外研究现状

近年来，深度学习在医学图像分析领域取得了显著进展。以YOLO系列为代表的目标检测算法在息肉定位任务中展现出接近甚至超越人类专家的性能[2]。在分类任务中，ResNet[3]凭借残差连接和预训练迁移学习成为医学图像分类的主流骨干网络；Vision Transformer (ViT)[4]则通过自注意力机制建模全局依赖关系，在大规模数据上展现了超越CNN的潜力，但在小数据集上面临欠拟合风险。

### 1.3 研究目标与内容

本研究旨在开发一套完整的实时胃肠镜黏膜病变检测系统，主要工作包括：

1. 基于YOLOv8n的息肉检测模型训练与评估
2. 基于ResNet34和ViT的八分类病变识别模型训练与对比
3. 形态学后处理规则的设计与消融分析
4. 基于Flask的Web可视化系统开发，集成实时检测与GradCAM可视化

---

## 2 系统总体设计

### 2.1 系统架构设计

本系统采用"检测-分类"两阶段流水线架构，如图1所示。输入图像首先经YOLOv8n检测器定位息肉区域，随后通过形态学后处理规则过滤误检，最终由分类器对检测区域进行八分类识别。

```mermaid
flowchart LR
    A[输入图像/视频帧] --> B[YOLOv8n 检测器]
    B --> C[候选检测框]
    C --> D[形态学后处理]
    D --> E[过滤后检测框]
    E --> F[分类器 ResNet/ViT]
    F --> G[病变类别 + 置信度]
    G --> H[结构化输出 + 可视化]
    B -.零检出.-> I[正常帧]
```

**图1** 系统两阶段流水线架构

该架构的核心优势在于：YOLO检测器在每帧上运行，仅当检测到息肉时才触发分类器，有效降低了计算开销。

### 2.2 技术选型

| 模块 | 技术方案 | 选型理由 |
|------|----------|----------|
| 检测器 | YOLOv8n | 轻量级，实时推理，Anchor-Free设计 |
| 分类器 | ResNet34 / ViT-B/16 | 预训练迁移学习，医学分类精度高 |
| 后处理 | 形态学规则 | 可解释性强，无需额外训练 |
| Web框架 | Flask + OpenCV | 轻量级，支持视频流处理 |
| 可视化 | GradCAM | 增强模型可解释性 |

### 2.3 开发环境与工具

| 配置项 | 规格 |
|--------|------|
| GPU | NVIDIA GeForce RTX 4060 Laptop (8GB) |
| CUDA | 12.8 |
| PyTorch | 2.11.0+cu128 |
| Python环境 | conda yolo_medical |
| 操作系统 | Windows 11 |

---

## 3 数据集与预处理

### 3.1 Kvasir-SEG息肉检测数据集

Kvasir-SEG[5]是由SimulaMet发布的胃肠镜息肉分割数据集，包含1000张息肉图像及对应像素级分割掩码。本实验将像素级掩码转换为YOLO边界框标注格式，按7:1.5:1.5比例划分为训练集（700张）、验证集（150张）和测试集（150张）。

### 3.2 Kvasir-v2八分类病变数据集

Kvasir-v2[6]包含8类胃肠镜图像，每类1000张，共计8000张。8个类别分别为：染色抬举息肉、染色切除边缘、食管炎、正常盲肠、正常幽门、正常齿状线、息肉和溃疡性结肠炎。

### 3.3 数据划分策略

两个数据集均采用70%/15%/15%的训练/验证/测试划分，划分过程中保持各类别样本比例一致（分层划分），具体分布如表1所示。

**表1** Kvasir-v2数据集划分

| 类别 | 训练集 | 验证集 | 测试集 |
|------|--------|--------|--------|
| dyed-lifted-polyps | 700 | 150 | 150 |
| dyed-resection-margins | 700 | 150 | 150 |
| esophagitis | 700 | 150 | 150 |
| normal-cecum | 700 | 150 | 150 |
| normal-pylorus | 700 | 150 | 150 |
| normal-z-line | 700 | 150 | 150 |
| polyps | 700 | 150 | 150 |
| ulcerative-colitis | 700 | 150 | 150 |

### 3.4 数据预处理流程

数据预处理包括以下步骤：

1. 从HuggingFace下载Kvasir-SEG原始数据（mask + image）
2. 将像素级分割掩码转换为YOLO边界框标注格式
3. 按固定随机种子进行分层划分
4. 生成`dataset.yaml`配置文件供Ultralytics训练使用
5. 对分类数据集应用ImageNet标准化（mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]）

---

## 4 模型训练与优化

### 4.1 YOLOv8n息肉检测模型训练

YOLOv8n采用Ultralytics框架进行训练，以`yolov8n.pt`预训练权重初始化，训练89个epoch。训练超参数如表2所示。

**表2** YOLOv8n训练配置

| 参数 | 值 |
|------|-----|
| 预训练权重 | yolov8n.pt |
| 输入尺寸 | 640×640 |
| 优化器 | SGD |
| 初始学习率 | 0.01 |
| 训练轮数 | 89 epochs |

训练过程曲线如图2所示，模型在训练过程中持续收敛，最终mAP@0.5达到0.907，mAP@0.5:0.95达到0.678。

![YOLOv8n训练结果](images/yolo_training_results.png)

**图2** YOLOv8n训练过程曲线

### 4.2 ResNet34八分类模型训练

ResNet34采用ImageNet预训练权重进行迁移学习，训练50个epoch。训练超参数如表3所示。

**表3** ResNet34训练配置

| 参数 | 值 |
|------|-----|
| 预训练权重 | ImageNet-1K |
| 输入尺寸 | 224×224 |
| 优化器 | AdamW (weight_decay=1e-4) |
| 学习率 | 1e-3 |
| 学习率调度 | CosineAnnealingLR |
| 批大小 | 64 |
| 损失函数 | CrossEntropyLoss (带类别权重) |
| Dropout | 0.3 |

训练过程可分为三个阶段：

- **快速学习期（Epoch 1-10）**：验证准确率从73.25%快速提升至89.83%
- **稳定提升期（Epoch 11-35）**：验证准确率提升至峰值92.50%，最佳模型权重于Epoch 35保存
- **过拟合期（Epoch 36-50）**：训练准确率接近100%，验证损失持续上升

![ResNet34训练曲线](images/resnet_training_curves.png)

**图3** ResNet34训练损失与准确率曲线

### 4.3 ViT模型训练

本实验对ViT模型进行了两种训练策略的对比：从头训练和ImageNet预训练微调。

#### 4.3.1 从头训练的ViT-Small

ViT-Small采用手动构建方式，从零开始训练，未使用任何预训练权重。配置如表4所示。

**表4** ViT-Small训练配置

| 参数 | 值 |
|------|-----|
| Patch大小 | 16×16 |
| 编码器层数 | 8 |
| 嵌入维度 | 384 |
| 注意力头数 | 6 |
| 参数量 | 14,570,888 |
| 优化器 | AdamW (weight_decay=0.05) |
| 学习率 | 3e-4 |
| 批大小 | 16 |

从头训练的ViT-Small收敛缓慢，Epoch 1验证准确率仅50.34%，最终仅达78.42%，远低于ResNet34。

![ViT从头训练曲线](images/vit_scratch_training_curves.png)

**图4** ViT-Small（从头训练）训练曲线

#### 4.3.2 ImageNet预训练微调的ViT-B/16

ViT-B/16使用torchvision提供的ImageNet预训练权重进行微调，采用混合精度训练（AMP）以节省显存。配置如表5所示。

**表5** ViT-B/16预训练微调配置

| 参数 | 值 |
|------|-----|
| 预训练权重 | ImageNet-1K (torchvision) |
| 参数量 | 85,804,808 |
| 优化器 | AdamW (weight_decay=0.05) |
| 学习率 | 1e-4 |
| 批大小 | 64 |
| 混合精度 | AMP |
| 早停 | patience=10 |

预训练ViT展现出极强的迁移学习能力：Epoch 1验证准确率即达89.33%，Epoch 11达到最佳验证准确率93.75%，此后触发早停。

![ViT预训练微调曲线](images/vit_pretrained_training_curves.png)

**图5** ViT-B/16（预训练微调）训练曲线

### 4.4 训练策略对比分析

三种分类模型的训练策略对比如图6和表6所示。

![模型对比曲线](images/model_comparison_curves.png)

**图6** 三种分类模型训练曲线对比

**表6** 三种分类模型性能对比

| 模型 | 参数量 | 最佳验证准确率 | 最佳Epoch | 训练策略 | GPU显存 |
|------|--------|---------------|-----------|----------|---------|
| ResNet34 | ~21M | 92.50% | 35 | ImageNet预训练微调 | ~3 GB |
| ViT-Small (Scratch) | ~15M | 78.42% | 43 | 从头训练 | ~2 GB |
| **ViT-B/16 (Pretrained)** | **~86M** | **93.75%** | **11** | **ImageNet预训练微调** | **~5.5 GB** |

关键发现：

1. **预训练权重的决定性作用**：ViT-B/16预训练微调（93.75%）比从头训练的ViT-Small（78.42%）高出15.33%，证明ImageNet预训练权重对ViT在医学图像分类任务上具有显著提升
2. **收敛速度差异**：预训练ViT仅需11个epoch即达最佳性能，而从头训练ViT需要43个epoch，ResNet需要35个epoch
3. **架构与策略的交互效应**：ViT架构本身并非性能瓶颈，缺乏预训练才是关键制约因素

---

## 5 形态学后处理模块

### 5.1 后处理规则设计

形态学后处理模块对YOLO检测器的输出进行二次过滤，基于以下规则去除误检：

| 规则 | 参数 | 作用 |
|------|------|------|
| 最小面积比 | min_area_ratio=0.001 | 过滤极小误检框 |
| 最大面积比 | max_area_ratio=0.5 | 过滤过大误检框 |
| 最小宽高比 | aspect_min=0.2 | 过滤极端细长框 |
| 最大宽高比 | aspect_max=5.0 | 过滤极端细长框 |
| 颜色规则 | enable_color_rule=True | 基于HSV颜色空间过滤 |

### 5.2 消融实验分析

对后处理规则进行了消融实验，结果如表7所示。

**表7** 后处理消融实验结果

| 配置 | Precision | Recall | F1 |
|------|-----------|--------|------|
| 无后处理（基线） | 1.000 | 0.960 | 0.980 |
| 仅面积+长宽比规则 | 1.000 | 0.847 | 0.917 |
| 全部规则（含颜色） | 1.000 | 0.847 | 0.917 |

分析表明：面积与长宽比规则是主要的过滤手段，将Recall从0.960降至0.847；颜色规则在当前数据集上未产生额外过滤效果。Precision始终为1.0，说明基线检测器几乎无误检。

---

## 6 Web可视化系统开发

### 6.1 Flask后端设计

系统基于Flask框架构建Web应用，核心架构包括：

- **模型管理**：支持动态加载YOLO检测器和多种分类器（ResNet34、ViT-Scratch、ViT-Pretrained）
- **视频处理**：通过OpenCV捕获视频帧，逐帧进行检测与分类
- **线程安全**：使用`model_lock`和`video_lock`保证多线程安全
- **状态管理**：全局`detection_state`跟踪运行状态、FPS、检测计数、类别统计等

### 6.2 实时视频检测功能

系统支持对视频文件进行实时检测，核心流程如下：

```mermaid
flowchart LR
    A[视频帧捕获] --> B[YOLOv8n 检测]
    B -->|有检测| C[形态学后处理]
    C --> D[裁剪检测区域]
    D --> E[分类器识别]
    E --> F[结果叠加显示]
    B -->|无检测| G[标注为正常]
    F --> H[Web前端推送]
    G --> H
```

### 6.3 GradCAM可视化集成

系统集成了GradCAM（Gradient-weighted Class Activation Mapping）注意力可视化功能，通过梯度加权的类激活映射展示模型关注的图像区域。GradCAM热力图中红色区域表示模型高注意力区域，蓝色区域表示低注意力区域，增强了分类结果的可解释性。

### 6.4 模型切换与结果展示

Web界面支持以下交互功能：

- **模型选择**：下拉菜单选择YOLO检测模型和分类器模型
- **GradCAM开关**：按钮切换注意力可视化（橙色关闭/绿色开启）
- **实时统计**：显示病灶检测计数、平均置信度、各类别分布
- **视频进度**：显示当前视频播放进度

---

## 7 实验结果与分析

### 7.1 检测模型评估

YOLOv8n检测模型在Kvasir-SEG测试集上的评估结果如表8所示。

**表8** YOLOv8n检测性能

| 指标 | 值 |
|------|-----|
| mAP@0.5 | 0.907 |
| mAP@0.5:0.95 | 0.678 |
| Precision | 1.000 |
| Recall | 0.960 |
| F1 | 0.980 |
| 平均推理时间 | 16.7 ms/帧 |

![YOLO PR曲线](images/yolo_pr_curve.png)

**图7** YOLOv8n PR曲线

![YOLO混淆矩阵](images/yolo_confusion_matrix.png)

**图8** YOLOv8n混淆矩阵

### 7.2 分类模型对比

三种分类模型在Kvasir-v2测试集上的详细对比如表9所示。

**表9** 分类模型测试集性能对比

| 指标 | ResNet34 | ViT-Small (Scratch) | ViT-B/16 (Pretrained) |
|------|----------|---------------------|----------------------|
| Accuracy | 92.25% | 77.50% | **93.50%** |
| Recall (Macro) | 92.25% | 77.50% | **93.50%** |
| F1-Score (Macro) | 92.22% | 77.24% | **93.49%** |
| 误诊率 | 7.75% | 22.50% | **6.50%** |

各类别F1分数对比如表10所示。

**表10** 各类别F1分数对比

| 类别 | ResNet34 | ViT-Small | ViT-Pretrained |
|------|----------|-----------|----------------|
| dyed-lifted-polyps | 0.9265 | 0.7192 | **0.9396** |
| dyed-resection-margins | 0.9338 | 0.7216 | **0.9568** |
| esophagitis | 0.8235 | 0.7045 | **0.8327** |
| normal-cecum | 0.9603 | 0.9016 | **0.9868** |
| normal-pylorus | 0.9732 | 0.9360 | **0.9865** |
| normal-z-line | 0.8537 | 0.7932 | **0.8536** |
| polyps | 0.9467 | 0.6689 | **0.9527** |
| ulcerative-colitis | 0.9600 | 0.7338 | **0.9705** |

![ResNet混淆矩阵](images/resnet_confusion_matrix.png)

**图9** ResNet34混淆矩阵

![ViT预训练混淆矩阵](images/vit_pretrained_confusion_matrix.png)

**图10** ViT-B/16（预训练微调）混淆矩阵

![ViT从头训练混淆矩阵](images/vit_scratch_confusion_matrix.png)

**图11** ViT-Small（从头训练）混淆矩阵

### 7.3 系统整体性能评估

系统整体性能评估如表11所示。

**表11** 系统整体性能

| 方案 | mAP@0.5 | Precision | Recall | F1 | 推理时间(ms) |
|------|---------|-----------|--------|------|-------------|
| YOLO基线 | 0.907 | 1.000 | 0.960 | 0.980 | 16.7 |
| YOLO+后处理 | 0.907 | 1.000 | 0.847 | 0.917 | 73.4 |
| YOLO+后处理+分类 | 0.907 | 1.000 | 0.840 | 0.913 | 94.7 |

![性能仪表盘](images/performance_dashboard.png)

**图12** 系统性能仪表盘

![方案对比柱状图](images/comparison_bar.png)

**图13** 三方案指标柱状对比

---

## 8 总结与展望

### 8.1 主要工作总结

本研究完成了一套基于深度学习的实时胃肠镜黏膜病变检测系统的开发，主要贡献如下：

1. **构建了完整的两阶段检测-分类流水线**：YOLOv8n检测息肉区域，ResNet34/ViT进行八分类识别，形态学后处理过滤误检
2. **系统对比了三种分类策略**：ImageNet预训练微调的ViT-B/16以93.75%准确率最优，优于ResNet34（92.50%）和从头训练ViT-Small（78.42%）
3. **证明了预训练权重对ViT的关键作用**：预训练ViT收敛速度是从头训练的4倍，准确率提升15.33%
4. **开发了功能完善的Web可视化系统**：支持实时视频检测、模型切换、GradCAM注意力可视化

### 8.2 不足与改进方向

1. **数据规模有限**：Kvasir-SEG仅1000张图像，模型泛化能力有待在更大规模数据上验证
2. **ViT从头训练性能不足**：受限于数据量和计算资源，建议使用更大规模的预训练模型
3. **后处理规则缺乏自适应性**：阈值基于经验设定，未来可引入可学习的后处理模块
4. **实时性优化**：两阶段方案推理耗时约95ms/帧，可通过模型蒸馏或TensorRT加速

---

## 参考文献

[1] R. L. Siegel, K. D. Miller, and A. Jemal, "Cancer statistics, 2019," *CA: A Cancer Journal for Clinicians*, vol. 69, no. 1, pp. 7–34, 2019.

[2] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLO (Version 8.0)," https://github.com/ultralytics/ultralytics, 2023.

[3] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016.

[4] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proceedings of the ICLR*, 2021.

[5] D. Jha et al., "Kvasir-SEG: A segmented polyp dataset," in *International Conference on Multimedia Modeling*, pp. 451–462, 2020.

[6] K. Pogorelov et al., "Kvasir: A multi-class image dataset for computer aided gastrointestinal disease detection," in *Proceedings of the 8th ACM on Multimedia Systems Conference*, pp. 164–169, 2017.

[7] G. Litjens et al., "A survey on deep learning in medical image analysis," *Medical Image Analysis*, vol. 42, pp. 60–88, 2017.

[8] P. Wang et al., "Development and validation of a deep-learning algorithm for the detection of polyps during colonoscopy," *Nature Biomedical Engineering*, vol. 2, no. 10, pp. 741–748, 2018.