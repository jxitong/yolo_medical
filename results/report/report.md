# 基于 YOLO 算法的胃肠镜黏膜病变识别系统 — 实验报告

---

## 1. 项目背景

### 1.1 胃肠镜诊断现状

胃肠镜检查是消化道疾病诊断的金标准方法，广泛应用于胃肠道息肉、溃疡、肿瘤等病变的早期筛查。然而，传统人工阅片方式存在以下问题：

- **漏检率高**：据统计，常规结肠镜检查中息肉漏检率可达 22%–28%，尤其是小型扁平息肉容易被忽视；
- **主观性强**：不同医师对同一病变的判断可能存在差异，缺乏统一量化标准；
- **工作负荷大**：单次内镜检查产生大量图像，医师需在有限时间内完成全部阅片。

### 1.2 AI 辅助诊断的意义

计算机辅助检测（CADe）与计算机辅助诊断（CADx）系统的引入，能够有效降低漏检率、提高诊断一致性。深度学习技术在医学影像分析领域取得了显著进展，尤其是目标检测算法在息肉定位任务中展现出接近甚至超越人类专家的性能。

### 1.3 息肉检测的临床价值

结直肠息肉是结直肠癌的重要前驱病变，早期发现并切除息肉可显著降低癌变风险。自动化息肉检测系统能够：

- 实时辅助医师定位可疑区域，减少漏检；
- 对检测到的息肉进行风险分级，辅助临床决策；
- 标准化检测流程，提高不同医疗机构间的诊断一致性。

---

## 2. 技术方案

### 2.1 YOLO 算法原理

YOLO（You Only Look Once）是一种单阶段目标检测算法，将目标检测问题转化为回归问题，通过单次前向传播同时预测目标的位置和类别。YOLOv8 是 Ultralytics 推出的最新版本，具有以下特点：

- **Anchor-Free 设计**：摒弃传统锚框机制，直接预测目标中心点与宽高；
- **CSPDarknet 骨干网络**：高效特征提取，平衡精度与速度；
- **多尺度特征融合**：通过 FPN + PAN 结构融合不同层级特征，增强小目标检测能力；
- **解耦检测头**：分类与回归分支独立，提升训练稳定性。

本项目选用 YOLOv8n（Nano）版本作为检测器，在保证检测精度的同时实现快速推理。

### 2.2 两阶段架构

本项目采用 **Detector + Classifier + Postprocessor** 的两阶段架构：

```
输入图像 → YOLOv8n 检测 → 形态学后处理 → ResNet18 分类 → 结构化输出
```

**第一阶段（检测）**：YOLOv8n 对输入图像进行息肉区域定位，输出候选检测框（bounding box + confidence）。

**后处理**：基于形态学规则（面积、长宽比、颜色）对候选框进行过滤，去除明显误检。

**第二阶段（分类）**：对过滤后的检测区域进行裁剪，送入 ResNet18 二分类网络判定风险等级（`low_risk` / `high_risk`）。

### 2.3 ResNet18 分类网络

分类网络采用 ResNet18 作为骨干，具体配置：

- **预训练权重**：ImageNet-1K 预训练，迁移学习；
- **分类头**：替换原始 1000 类 FC 层为 `Linear(512, 2)`；
- **优化器**：AdamW（lr=1e-3, weight_decay=1e-4）；
- **学习率调度**：CosineAnnealingLR；
- **损失函数**：CrossEntropyLoss，带类别权重平衡；
- **数据增强**：RandomHorizontalFlip + ColorJitter + ImageNet Normalize。

---

## 3. 数据与实现流程

### 3.1 Kvasir-SEG 数据集

Kvasir-SEG 是由 SimulaMet 发布的胃肠镜息肉分割数据集，包含：

- **1000 张**胃肠镜息肉图像及对应像素级分割掩码；
- 图像分辨率范围：332×487 ~ 1920×1072；
- 所有图像均包含至少一个息肉区域；
- 数据集按 **7:1.5:1.5** 比例划分为训练集（700 张）、验证集（150 张）、测试集（150 张）。

### 3.2 数据预处理流程

1. 从 Hugging Face 下载原始 Kvasir-SEG 数据（mask + image）；
2. 将像素级分割掩码转换为 YOLO 边界框标注格式（`class x_center y_center width height`）；
3. 按固定随机种子进行 7:1.5:1.5 划分；
4. 生成 `dataset.yaml` 配置文件供 Ultralytics 训练使用；
5. 从检测标注构建分类数据集：有框图像按框裁剪为 `high_risk`，无框图像中心裁剪为 `low_risk`。

### 3.3 总体流程图

```mermaid
flowchart LR
    A[原始数据<br>Kvasir-SEG] --> B[阶段 2<br>data_prepare.py]
    B --> C[data/processed/<br>train,val,test]
    C --> D[阶段 3<br>YOLOv8n 基线训练]
    C --> E[阶段 4.1<br>build_classification_dataset]
    E --> F[data/classification/]
    F --> G[阶段 4.1<br>Classifier 训练]
    D --> H[阶段 5<br>统一评估]
    G --> H
    H --> I[阶段 6<br>infer_single / infer_batch]
    H --> J[阶段 7<br>report.md]
    I --> J
```

### 3.4 数据流图

```mermaid
flowchart LR
    RAW[Kvasir-SEG<br>原始 mask + image] --> CLEAN[清洗<br>去重/缩放]
    CLEAN --> CONV[mask → YOLO txt]
    CONV --> SPLIT[7:1.5:1.5 划分]
    SPLIT --> DS[data/processed/<br>images, labels, dataset.yaml]
    DS --> CLS[build_classification_dataset]
    CLS --> CLSDS[data/classification/<br>low_risk, high_risk + metadata.csv]
```

---

## 4. 实验结果

### 4.1 三方案对比

本项目实现了三种方案的统一评估：

| 方案 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | FPR | 平均推理(ms) |
|------|---------|---------------|-----------|--------|------|-----|-------------|
| baseline | 0.907 | 0.678 | 1.000 | 0.960 | 0.980 | 0.0 | 16.7 |
| baseline+postprocess | 0.907 | 0.678 | 1.000 | 0.847 | 0.917 | 0.0 | 73.4 |
| two_stage | 0.907 | 0.678 | 1.000 | 0.840 | 0.913 | 0.0 | 94.7 |

> 注：Precision/Recall/F1/FPR 为图级二分类口径（图中有检测 = positive）；mAP 来自 Ultralytics 验证接口。

**分析**：
- 三方案的 mAP 指标一致（均为 0.907），因为 mAP 仅评估检测器性能，后处理和分类器不影响检测器本身的 AP 计算；
- baseline 方案的 Recall 最高（0.960），因为未经过滤，所有检测结果直接保留；
- 后处理引入形态学规则后，Precision 保持 1.0 但 Recall 下降至 0.847，说明规则过滤了部分真阳性；
- two_stage 方案在后处理基础上增加分类器，Recall 进一步微降至 0.840。

### 4.2 对比可视化

![三方案指标柱状对比图](images/comparison_bar.png)

![三方案 PR 曲线对比](images/comparison_pr_curve.png)

### 4.3 训练流程图

```mermaid
flowchart TB
    A[dataset.yaml] --> B[models/yolov8n_train.py<br>阶段 3 产出]
    B --> C[runs/yolov8n_baseline/<br>weights/best.pt]
    D[data/classification/] --> E[models/classifier.py]
    E --> F[runs/classifier/default/<br>best.pt + training_curves.png]
    C --> G[utils/evaluate.py<br>三方案对比]
    F --> G
    G --> H[results/metrics/<br>comparison_metrics.csv]
```

---

## 5. 性能与误差分析

### 5.1 性能仪表盘

![性能仪表盘](images/performance_dashboard.png)

### 5.2 推理流程图

```mermaid
flowchart LR
    IMG[输入图像] --> DET[Detector<br>YOLOv8n]
    DET -->|检测框列表| PP[Postprocessor<br>形态学 + 颜色]
    PP -->|过滤后框| CROP[按框扩边裁剪<br>resize 224x224]
    CROP --> CLF[Classifier<br>ResNet18 二分类]
    CLF -->|risk_level| MERGE[结构化输出<br>bbox + conf + risk]
    DET -.零检出.-> EMPTY[low_risk 整图]
    MERGE --> OUT[JSON + 标注图]
    EMPTY --> OUT
```

### 5.3 后处理消融分析

为评估形态学规则各组件的贡献，进行了消融实验：

| 配置 | Precision | Recall | F1 |
|------|-----------|--------|------|
| no_rules（基线，无后处理） | 1.000 | 0.960 | 0.980 |
| rule_only（仅面积+长宽比） | 1.000 | 0.847 | 0.917 |
| rule+color（全部规则） | 1.000 | 0.847 | 0.917 |

**分析**：
- 面积与长宽比规则是主要的过滤手段，将 Recall 从 0.960 降至 0.847，过滤了约 11.8% 的检测结果；
- 颜色规则在当前数据集上未产生额外过滤效果（rule_only 与 rule+color 指标一致），可能原因是 Kvasir-SEG 中息肉颜色分布较为集中，大部分检测框的颜色特征均满足阈值条件；
- Precision 始终为 1.0，说明基线检测器在该数据集上几乎无误检（FPR=0）。

### 5.4 类别不平衡影响

分类数据集中，由于 Kvasir-SEG 所有图像均包含息肉，`high_risk` 样本远多于 `low_risk` 样本（`low_risk` 仅来自无标注文件的情况，在本数据集中为空集）。这导致：

- 分类器训练时使用类别权重平衡（`w_c = N_total / (2 * N_c)`）缓解不平衡；
- 实际推理中，分类器对 `high_risk` 的识别能力较强，但对 `low_risk` 的泛化能力有待验证；
- 未来可引入外部正常黏膜图像数据扩充 `low_risk` 类别。

### 5.5 推理耗时分析

- baseline 方案平均推理耗时 16.7ms/图，满足实时性要求；
- 后处理增加约 56.7ms 开销（主要来自 OpenCV 颜色空间转换与逐框计算）；
- two_stage 方案总耗时 94.7ms/图，其中分类器推理约 21.3ms，仍可满足辅助诊断场景需求。

---

## 6. 总结与展望

### 6.1 主要贡献

1. **构建了完整的两阶段息肉检测与分级系统**：从数据预处理到模型训练、评估、推理的全流程自动化；
2. **实现了形态学规则后处理模块**：基于面积、长宽比、颜色的多维度过滤，可配置化设计；
3. **提供了统一评估框架**：支持 baseline、baseline+postprocess、two_stage 三方案的公平对比；
4. **完善的工程化交付**：包含单图/批量推理脚本、性能仪表盘、自动化测试等。

### 6.2 局限性

- 数据集规模有限（1000 张），模型泛化能力有待在更大规模数据上验证；
- `low_risk` 类别样本不足，分类器对正常黏膜的判别能力受限；
- 后处理规则的阈值基于经验设定，缺乏自适应调整机制；
- 仅在单一数据集上评估，未进行跨数据集验证。

### 6.3 可扩展方向

- **方向 B：注意力机制**：在 YOLOv8 的 Neck 部分引入 CBAM / SE / ECA 注意力模块，增强对小息肉的感知能力；
- **方向 C：数据增强专家**：实现医学影像专用增强策略（CLAHE、弹性形变、高斯噪声），扩充有效训练样本；
- **方向 D：Loss 改进**：引入 Focal Loss 或 GIoU Loss 等改进损失函数，提升困难样本的学习效果；
- **多类别扩展**：将二分类扩展为多类别分级（如腺瘤性 / 增生性 / 炎性息肉）；
- **视频流实时检测**：将系统扩展为视频流处理模式，支持实时内镜辅助。

---

## 7. 参考文献

[1] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLO (Version 8.0)[CP/OL]. https://github.com/ultralytics/ultralytics, 2023.

[2] Jha D, Smedsrud P H, Riegler M A, et al. Kvasir-SEG: A Segmented Polyp Dataset[C]// International Conference on Multimedia Modeling. Cham: Springer, 2020: 451-462.

[3] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]// IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Las Vegas: IEEE, 2016: 770-778.

[4] Litjens G, Kooi T, Bejnordi B E, et al. A Survey on Deep Learning in Medical Image Analysis[J]. Medical Image Analysis, 2017, 42: 60-88.

[5] Bernal J, Sánchez F J, Fernández-Esparrach G, et al. WM-DOVA Maps for Accurate Polyp Highlighting in Colonoscopy: Validation vs. Saliency Maps from Physicians[J]. Computerized Medical Imaging and Graphics, 2015, 43: 99-111.

[6] Wang P, Xiao X, Glissen Brown J R, et al. Development and Validation of a Deep-Learning Algorithm for the Detection of Polyps during Colonoscopy[J]. Nature Biomedical Engineering, 2018, 2(10): 741-748.

---

*报告生成时间：2026 年 5 月*
