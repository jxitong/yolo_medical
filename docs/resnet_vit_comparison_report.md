# ResNet34 与 Vision Transformer 在胃肠镜黏膜病变八分类任务中的对比研究

## 1 摘要

本研究旨在对比卷积神经网络 ResNet34 与 Vision Transformer (ViT-Small) 在胃肠镜黏膜病变八分类任务中的性能差异。实验基于 Kvasir-v2 数据集，包含 8 类共 8000 张胃肠镜图像，按 70%/15%/15% 的比例划分为训练集、验证集和测试集。ResNet34 采用 ImageNet 预训练权重进行微调，ViT-Small 则从零开始训练。实验结果表明，ResNet34 在测试集上取得了 92.25% 的准确率、92.25% 的宏平均召回率和 92.22% 的宏平均 F1 分数，均显著优于 ViT-Small 的 77.50%、77.50% 和 77.24%。ResNet34 的误诊率仅为 7.75%，远低于 ViT-Small 的 22.50%。分析认为，ResNet34 凭借卷积操作的归纳偏置与预训练权重的优势，在小规模医学图像数据集上具有更优的分类性能；而 ViT-Small 因缺乏归纳偏置且未使用预训练，在有限数据条件下难以充分学习空间局部特征。本研究为胃肠镜辅助诊断系统的模型选型提供了实证依据。

## 2 引言

胃肠镜检查是消化道疾病筛查与诊断的金标准，在早期胃癌、结直肠癌及癌前病变的检出中发挥着不可替代的作用[1]。然而，胃肠镜检查的诊断准确性高度依赖于内镜医师的经验与专注度，长时间操作易导致视觉疲劳，从而增加漏诊与误诊的风险。因此，开发可靠的计算机辅助诊断系统具有重要的临床价值。

近年来，深度学习在医学图像分类领域取得了显著进展[2]。以卷积神经网络 (CNN) 为代表的深度模型已广泛应用于皮肤病变分类、眼底图像诊断及病理切片分析等任务，其性能在部分场景下已接近甚至达到专业医师水平。ResNet[3] 通过引入残差连接有效缓解了深层网络的梯度消失问题，成为医学图像分析中最常用的骨干网络之一。

Vision Transformer (ViT)[4] 作为一种基于自注意力机制的架构，最初在自然图像分类任务中展现了超越 CNN 的潜力。ViT 将图像分割为固定大小的图像块 (patch)，并将其视为序列输入至 Transformer 编码器中进行处理。与 CNN 不同，ViT 不具备局部性和平移不变性等归纳偏置，其空间关系的建模完全依赖数据驱动学习。这一特性使得 ViT 在大规模数据集上表现优异，但在小数据集上可能面临欠拟合的风险。

尽管已有研究分别探索了 CNN 与 ViT 在胃肠镜图像分类中的应用，但二者在同一数据集、统一评估框架下的系统性对比仍较为匮乏。本研究的贡献在于：(1) 在 Kvasir-v2 数据集上对 ResNet34 与从零训练的 ViT-Small 进行严格对比实验；(2) 从收敛速度、整体性能、类别级表现及资源消耗等多维度进行深入分析；(3) 探讨两种架构在小规模医学图像数据集上的适用性，为临床辅助诊断系统的模型选型提供参考。

## 3 方法

### 3.1 数据集

本实验采用 Kvasir-v2 数据集[5]，该数据集由 Vestre Viken 医院通过胃肠镜检查采集并经专业内镜医师标注。数据集包含 8 个类别，共计 8000 张图像，各类别均为 1000 张。8 个类别分别为：dyed-lifted-polyps（染色抬举息肉）、dyed-resection-margins（染色切除边缘）、esophagitis（食管炎）、normal-cecum（正常盲肠）、normal-pylorus（正常幽门）、normal-z-line（正常齿状线）、polyps（息肉）和 ulcerative-colitis（溃疡性结肠炎）。

数据集按 70%/15%/15% 的比例随机划分为训练集（5600 张）、验证集（1200 张）和测试集（1200 张），划分过程中保持各类别样本比例一致（分层划分）。

### 3.2 模型架构

#### 3.2.1 ResNet34

ResNet34[3] 是一种 34 层残差网络，通过跳跃连接 (skip connection) 实现恒等映射，有效解决了深层网络的退化问题。本实验中 ResNet34 的配置如下：

- **预训练策略**：采用 ImageNet 预训练权重进行迁移学习
- **参数量**：约 21.3M
- **分类头修改**：将最后全连接层输出维度由 1000 替换为 8，以适配八分类任务
- **优化器**：SGD (Stochastic Gradient Descent)
- **学习率**：0.001
- **批大小**：64
- **训练轮数**：50
- **早停机制**：patience = 10

#### 3.2.2 Vision Transformer (ViT-Small)

ViT-Small[4] 采用手动构建方式，从零开始训练，未使用任何预训练权重。其核心思想是将图像分割为固定大小的图像块，经线性投影后输入 Transformer 编码器进行分类。具体配置如下：

- **图像块嵌入**：PatchEmbedding，patch 大小为 16×16
- **Transformer 编码器**：8 层
- **嵌入维度**：384
- **注意力头数**：6
- **MLP 比率**：4.0
- **参数量**：14,570,888
- **分类头**：MLP Head，输出维度为 8
- **优化器**：AdamW
- **学习率**：3×10⁻⁴
- **权重衰减**：0.05
- **批大小**：16
- **训练轮数**：50
- **学习率调度**：CosineAnnealingLR
- **早停机制**：patience = 10

### 3.3 评估指标

本实验采用以下评估指标对模型性能进行全面衡量：

1. **准确率 (Accuracy)**：正确分类样本数占总样本数的比例
2. **宏平均召回率 (Recall, Macro)**：各类别召回率的算术平均值
3. **宏平均 F1 分数 (F1-Score, Macro)**：各类别 F1 分数的算术平均值，综合反映精确率与召回率的平衡
4. **误诊率 (Misdiagnosis Rate)**：定义为 1 - Accuracy，即错误分类样本占总样本的比例

所有指标均在测试集上计算，以验证集上的最佳准确率作为模型选择依据。

## 4 结果

### 4.1 训练过程分析

如图 1 所示，两种模型在训练过程中呈现出显著不同的收敛特性。

![模型训练曲线对比](images/model_comparison_curves.png)

**图 1** ResNet34 与 ViT-Small 的训练损失与验证准确率曲线对比

ResNet34 在训练初期即展现出较强的学习能力。Epoch 1 时验证准确率已达 74.14%，训练损失为 0.6679。随着训练推进，模型迅速收敛，至 Epoch 35 达到最佳验证准确率 92.50%，训练损失降至 0.0121。此后模型进入平台期，性能趋于稳定。

ViT-Small 的收敛过程明显缓慢。Epoch 1 时验证准确率仅为 50.34%，训练损失为 1.0743。模型在训练过程中波动较大，至 Epoch 43 才达到最佳验证准确率 78.42%，训练损失降至 0.4367。与 ResNet34 相比，ViT-Small 不仅收敛速度更慢，最终训练损失也显著更高，表明模型在训练集上尚未充分拟合。

综合来看，ResNet34 的收敛速度远快于 ViT-Small，且在训练集和验证集上均达到更高的性能水平。这一差异主要归因于预训练权重提供的良好初始化以及卷积架构固有的归纳偏置。

### 4.2 测试集性能对比

表 1 展示了两种模型在测试集上的整体性能对比。

**表 1** ResNet34 与 ViT-Small 测试集性能对比

| 指标 | ResNet34 | ViT-Small | 差值 |
|------|----------|-----------|------|
| Accuracy | 92.2500% | 77.5000% | +14.7500% |
| Recall (Macro) | 92.2500% | 77.5000% | +14.7500% |
| F1-Score (Macro) | 92.2200% | 77.2400% | +14.9800% |
| Misdiagnosis Rate | 7.7500% | 22.5000% | -14.7500% |

由表 1 可见，ResNet34 在所有评估指标上均显著优于 ViT-Small。在准确率方面，ResNet34 达到 92.2500%，较 ViT-Small 高出 14.75 个百分点。宏平均 F1 分数的差距更为明显，ResNet34 以 92.2200% 领先 ViT-Small 的 77.2400%，差值达 14.9800%。在临床应用中尤为关键的误诊率指标上，ResNet34 仅为 7.7500%，而 ViT-Small 高达 22.5000%，二者相差近 3 倍。

### 4.3 各类别 F1 分数对比

表 2 展示了两种模型在 8 个类别上的 F1 分数详细对比。

**表 2** 各类别 F1 分数对比

| 类别 | ResNet34 | ViT-Small | 差值 |
|------|----------|-----------|------|
| dyed-lifted-polyps | 0.9265 | 0.7192 | +0.2073 |
| dyed-resection-margins | 0.9338 | 0.7216 | +0.2122 |
| esophagitis | 0.8235 | 0.7045 | +0.1190 |
| normal-cecum | 0.9603 | 0.9016 | +0.0587 |
| normal-pylorus | 0.9732 | 0.9360 | +0.0372 |
| normal-z-line | 0.8537 | 0.7932 | +0.0605 |
| polyps | 0.9467 | 0.6689 | +0.2778 |
| ulcerative-colitis | 0.9600 | 0.7338 | +0.2262 |

由表 2 可见，ResNet34 在所有 8 个类别上的 F1 分数均高于 ViT-Small，但不同类别间的差距存在显著差异。在 normal-pylorus 类别上，二者差距最小，仅为 0.0372；而在 polyps 类别上差距最大，达到 0.2778。值得注意的是，ViT-Small 在 normal-cecum (0.9016) 和 normal-pylorus (0.9360) 等正常组织类别上表现相对较好，但在 polyps (0.6689) 和 ulcerative-colitis (0.7338) 等病变类别上性能明显不足。这表明 ViT-Small 在区分形态相似的病变组织时面临更大困难，可能与其缺乏局部特征提取能力有关。

### 4.4 GPU 显存使用

在 GPU 显存消耗方面，两种模型表现出不同的资源需求特征。ResNet34 在批大小为 64 的配置下，显存占用约为 2-3 GB；ViT-Small 在批大小为 16 的配置下，显存占用约为 1.12 GB。尽管 ViT-Small 的参数量 (14,570,888) 少于 ResNet34 (约 21.3M)，但由于其批大小仅为 ResNet34 的四分之一，实际显存占用差异并不如参数量差异所暗示的那样显著。若将 ViT-Small 的批大小提升至与 ResNet34 相同水平，其显存需求预计将大幅增加。

## 5 讨论

### 5.1 为什么 ResNet34 在小数据集上优于 ViT

本实验中 ResNet34 显著优于 ViT-Small 的结果可从以下几方面加以解释。

首先，ViT 缺乏归纳偏置 (inductive bias)[4]。CNN 的卷积操作天然具有局部性 (locality) 和平移不变性 (translation equivariance)，这使得模型能够高效地提取图像的局部纹理和边缘特征。而 ViT 的自注意力机制对全局关系进行建模，空间局部性需要从数据中学习获得。在训练样本有限的情况下，ViT 难以充分学习到这些先验知识，导致分类性能受限。

其次，预训练权重的使用是影响本实验结果的关键因素。ResNet34 采用了 ImageNet 预训练权重，其底层特征提取器已在大规模数据上学习到通用的视觉特征（如边缘、纹理和形状），迁移至医学图像后仅需微调即可获得良好的分类性能。而 ViT-Small 从零开始训练，所有参数均需在 5600 张训练图像上从头学习，这远远不足以训练一个具有 14,570,888 个参数的 Transformer 模型。

此外，数据规模不足也是制约 ViT 性能的重要因素。Dosovitskiy 等人[4]指出，ViT 在数据量不足时表现不如 CNN，仅当训练数据量达到数百万级别时才能充分发挥其优势。本实验中 5600 张训练图像远未达到 ViT 发挥优势所需的数据量阈值。

### 5.2 ViT 的优势和改进方向

尽管 ViT-Small 在本实验中表现不佳，但这并不意味着 ViT 架构在医学图像分类中缺乏潜力。已有研究表明，在大规模数据集上预训练的 ViT 模型能够超越同等规模的 CNN[6]。针对本实验的不足，以下改进方向值得探索：

1. **引入预训练权重**：使用 ImageNet-21k 或更大的医学图像数据集进行预训练，可为 ViT 提供更优的参数初始化，显著提升下游任务性能。
2. **增强数据增强策略**：采用 RandAugment、MixUp、CutMix 等高级数据增强方法，可在有限数据条件下扩充训练样本的多样性，缓解 ViT 的过拟合或欠拟合问题。
3. **增大批大小与延长训练时间**：ViT 的训练通常需要较大的批大小和更长的训练轮数。受限于 GPU 显存，本实验中 ViT 的批大小仅为 16，这可能影响了 Batch Normalization 统计量的估计精度和训练稳定性。
4. **探索混合架构**：结合 CNN 的局部特征提取能力与 Transformer 的全局建模能力，如 CvT[7] 和 CoAtNet[8] 等混合架构，有望在小数据集上取得更优性能。

### 5.3 临床意义

从临床应用角度分析，ResNet34 达到的 92.2500% 准确率已接近临床辅助诊断系统的可用水平。在胃肠镜检查中，7.7500% 的误诊率虽仍需进一步降低，但作为辅助筛查工具已可为内镜医师提供有价值的参考意见。相比之下，ViT-Small 的 22.5000% 误诊率意味着约每 5 例中即有 1 例被错误分类，这一水平尚不满足临床部署的基本要求。

值得注意的是，不同类别的误诊风险具有不同的临床影响。例如，将息肉 (polyps) 误诊为正常组织可能导致癌前病变的漏诊，其后果远比将正常组织误诊为炎症严重。本实验中 ViT-Small 在 polyps 类别上的 F1 分数仅为 0.6689，远低于 ResNet34 的 0.9467，这一差异在临床实践中尤为值得关注。

## 6 结论

本研究在 Kvasir-v2 胃肠镜图像数据集上对 ResNet34 与 ViT-Small 进行了系统性对比实验，主要结论如下：

1. ResNet34 在所有评估指标上均显著优于从零训练的 ViT-Small，测试集准确率分别为 92.2500% 和 77.5000%，差值达 14.7500%。
2. ResNet34 的收敛速度远快于 ViT-Small，前者在第 35 轮即达到最佳验证准确率，后者则需至第 43 轮。
3. 预训练权重对小数据集上的分类性能至关重要。ResNet34 借助 ImageNet 预训练权重实现了高效迁移学习，而 ViT-Small 因从零训练在有限数据条件下难以充分拟合。
4. ViT-Small 在病变类别（尤其是 polyps 和 ulcerative-colitis）上的分类性能明显不足，表明缺乏归纳偏置对医学图像中细粒度特征的提取产生了不利影响。

未来工作将围绕以下方向展开：(1) 使用预训练 ViT 模型（如 ViT-Base pretrained on ImageNet-21k）重新评估 ViT 的性能上限；(2) 增加训练数据量，探索 ViT 在更大规模医学图像数据集上的表现；(3) 研究混合架构（如 CNN-Transformer 级联模型）在胃肠镜图像分类中的适用性；(4) 引入注意力可视化技术，增强模型预测结果的可解释性，以更好地满足临床应用需求。

## 参考文献

[1] R. L. Siegel, K. D. Miller, and A. Jemal, "Cancer statistics, 2019," *CA: A Cancer Journal for Clinicians*, vol. 69, no. 1, pp. 7–34, 2019.

[2] G. Litjens, T. Kooi, B. E. Bejnordi, A. A. A. Setio, F. Ciompi, M. Ghafoorian, J. A. W. M. van der Laak, B. van Ginneken, and C. I. Sánchez, "A survey on deep learning in medical image analysis," *Medical Image Analysis*, vol. 42, pp. 60–88, 2017.

[3] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016.

[4] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby, "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proceedings of the International Conference on Learning Representations (ICLR)*, 2021.

[5] K. Pogorelov, K. R. Randel, C. Griwodz, S. L. Eskeland, T. de Lange, D. Johansen, C. Spampinato, D.-T. Dang-Nguyen, M. Lux, P. T. Schmidt, M. Riegler, and P. Halvorsen, "Kvasir: A multi-class image dataset for computer aided gastrointestinal disease detection," in *Proceedings of the 8th ACM on Multimedia Systems Conference*, pp. 164–169, 2017.

[6] M. Chen, A. Radford, W. Xin, and J. Wu, "Generative pretraining from pixels," in *Proceedings of the International Conference on Machine Learning (ICML)*, pp. 1691–1703, 2020.

[7] H. Wu, B. Xiao, N. Codella, M. Liu, X. Dai, L. Yuan, and L. Zhang, "CvT: Introducing convolutions to vision transformers," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 22–31, 2021.

[8] Z. Dai, H. Liu, Q. V. Le, and M. Tan, "CoAtNet: Marrying convolution and attention for all data sizes," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 3965–3977, 2021.