# 基于YOLO的实时胃肠镜黏膜病变检测系统

基于深度学习的胃肠镜黏膜病变检测与分类系统，采用"检测-分类"两阶段流水线架构：YOLOv8n负责息肉定位，ResNet34/ViT负责病变分类，辅以形态学后处理规则过滤误检，并通过Flask Web界面实现实时视频检测与GradCAM可视化。

## 项目结构

```
E:\homework\
├── models/                     # 模型定义与训练脚本
├── utils/                      # 工具函数与数据处理
├── web/                        # Flask Web应用
├── notebooks/                  # Jupyter可视化笔记本
├── data/                       # 数据集（处理后）
├── runs/                       # 训练输出与权重
├── results/                    # 推理结果与对比图表
├── docs/                       # 实验报告与文档
├── yolov8n.pt                  # YOLOv8n预训练权重
└── demo_video.mp4              # 演示视频
```

## 目录详细说明

### `models/` — 模型定义与训练

| 文件 | 功能 |
|------|------|
| `yolov8n_train.py` | YOLOv8n息肉检测模型训练脚本，基于Ultralytics框架，加载`yolov8n.pt`预训练权重进行迁移学习 |
| `yolov8n_attention_v2.py` | YOLOv8n+CBAM注意力机制检测模型训练脚本（实验性） |
| `attention_modules.py` | CBAM等注意力模块定义 |
| `resnet_classifier.py` | ResNet34八分类模型定义与训练脚本，支持自定义深度，使用ImageNet预训练权重微调 |
| `vit_classifier.py` | ViT-Small分类模型定义与从头训练脚本，手动构建PatchEmbedding+TransformerEncoder |
| `vit_pretrained_finetune.py` | ViT-B/16预训练微调脚本，使用torchvision提供的ImageNet权重，支持冻结骨干网络、混合精度训练、早停策略 |

### `utils/` — 工具函数与数据处理

| 文件 | 功能 |
|------|------|
| `data_prepare.py` | Kvasir-SEG数据集预处理，将像素级分割掩码转换为YOLO边界框标注格式，执行70/15/15划分 |
| `prepare_kvasir_v2.py` | Kvasir-v2数据集预处理，按8类进行分层划分，生成train/val/test目录结构 |
| `download_datasets.py` | 数据集下载脚本，从HuggingFace下载Kvasir-SEG数据 |
| `build_classification_dataset.py` | 分类数据集构建工具 |
| `postprocess.py` | 形态学后处理模块，定义`Detection`数据类和`PostprocessConfig`，基于面积比、宽高比、颜色规则过滤误检 |
| `evaluate.py` | YOLO检测模型评估工具，计算mAP、Precision、Recall等指标 |
| `evaluate_classifier.py` | 分类模型评估工具，生成分类报告和混淆矩阵 |
| `compare_models.py` | 多模型性能对比工具，生成对比曲线图和指标表 |
| `performance_dashboard.py` | 性能仪表盘生成工具，绘制多维度可视化图表 |
| `visualize.py` | 通用可视化工具函数 |
| `seed.py` | 随机种子设置，保证实验可复现 |
| `attention_comparison.py` | 注意力机制对比实验工具 |
| `configs/postprocess_default.yaml` | 后处理默认配置文件，定义面积比、宽高比阈值等参数 |

### `web/` — Flask Web应用

| 文件 | 功能 |
|------|------|
| `app.py` | Flask后端主程序，包含模型加载、视频帧处理、检测-分类流水线、GradCAM可视化、REST API端点 |
| `templates/index.html` | 前端页面，实时视频显示、模型选择下拉菜单、GradCAM开关按钮、病灶统计表格 |
| `static/style.css` | 前端样式，包括GradCAM按钮样式（橙色关闭/绿色开启）、检测框样式、统计表格样式 |

**Web系统核心功能：**
- 实时视频检测：逐帧运行YOLO检测+分类器识别
- 模型切换：支持选择不同YOLO检测器和分类器（ResNet34/ViT-Scratch/ViT-Pretrained）
- GradCAM可视化：热力图叠加在检测框上，红色=高注意力，蓝色=低注意力
- 病灶统计：实时显示检测计数、平均置信度、各类别分布

### `notebooks/` — Jupyter可视化笔记本

| 文件 | 功能 |
|------|------|
| `train_yolo_detection.ipynb` | YOLOv8n训练过程可视化，展示训练曲线、PR曲线、检测结果 |
| `train_resnet_classification.ipynb` | ResNet34训练过程可视化，展示损失曲线、混淆矩阵、GradCAM |
| `morphological_postprocess.ipynb` | 形态学后处理可视化，展示消融实验结果和过滤效果 |

### `data/` — 数据集

| 目录 | 内容 |
|------|------|
| `data/processed/` | YOLO检测数据集（Kvasir-SEG转换后），包含`dataset.yaml`配置和train/val/test图像+标签 |
| `data/classification_v2/` | Kvasir-v2八分类数据集，按train/val/test划分，8个类别子目录 |
| `data/classification/` | 早期分类数据集（含metadata.csv） |
| `data/raw/` | 原始数据集，包含CVC-ColonDB等 |

**Kvasir-v2八分类类别：**
1. dyed-lifted-polyps（染色抬举息肉）
2. dyed-resection-margins（染色切除边缘）
3. esophagitis（食管炎）
4. normal-cecum（正常盲肠）
5. normal-pylorus（正常幽门）
6. normal-z-line（正常齿状线）
7. polyps（息肉）
8. ulcerative-colitis（溃疡性结肠炎）

### `runs/` — 训练输出与权重

| 目录 | 内容 |
|------|------|
| `runs/yolov8n_baseline/` | YOLOv8n基线模型训练结果，`weights/best.pt`为最佳权重，含训练曲线、PR曲线、混淆矩阵 |
| `runs/yolov8n_attention/` | YOLOv8n+CBAM注意力模型训练结果 |
| `runs/resnet_classifier/default/` | ResNet34分类器训练结果，`best.pt`为最佳权重（Epoch 35, Acc=92.50%） |
| `runs/vit_classifier/default/` | ViT-Small从头训练结果，`best.pt`为最佳权重（Epoch 43, Acc=78.42%） |
| `runs/vit_pretrained/vit_pretrained_full/` | ViT-B/16预训练微调结果，`best.pt`为最佳权重（Epoch 11, Acc=93.75%） |
| `runs/vit_pretrained/vit_pretrained_frozen/` | ViT-B/16冻结骨干网络训练结果 |
| `runs/detect/` | YOLO验证检测结果 |
| `runs/classifier/` | 早期分类器训练结果 |

### `results/` — 推理结果与对比图表

| 目录/文件 | 内容 |
|-----------|------|
| `results/figures/` | 模型对比图表（柱状图、PR曲线、仪表盘） |
| `results/inference/` | 推理结果，含单图和批量预测输出 |
| `results/metrics/` | 对比指标CSV和消融实验数据 |
| `results/model_comparison_curves.png` | 三模型训练曲线对比图 |
| `results/model_comparison_metrics.png` | 三模型指标对比图 |
| `results/model_comparison_per_class.png` | 各类别性能对比图 |

### `docs/` — 实验报告与文档

| 文件 | 内容 |
|------|------|
| `report_cty.md` | 项目完整研究报告：基于YOLO的实时胃肠镜黏膜病变检测系统的开发 |
| `resnet_experiment_report.md` | ResNet34八分类模型训练详细实验报告 |
| `resnet_vit_comparison_report.md` | ResNet34 vs ViT-Small学术对比研究 |
| `vit_comparison.md` | ViT预训练微调 vs 从头训练对比分析 |
| `yolo_detection_report.md` | YOLO息肉检测系统实验报告 |
| `docs/images/` | 报告引用的所有图片（相对路径） |

## 模型性能对比

| 模型 | 任务 | 最佳验证准确率 | mAP@0.5 |
|------|------|---------------|---------|
| YOLOv8n | 息肉检测 | — | 0.907 |
| ResNet34 (ImageNet预训练) | 八分类 | 92.50% | — |
| ViT-Small (从头训练) | 八分类 | 78.42% | — |
| ViT-B/16 (ImageNet预训练) | 八分类 | **93.75%** | — |

## 快速开始

### 环境配置

```bash
conda activate yolo_medical
```

### 训练模型

```bash
# YOLOv8n息肉检测训练
python models/yolov8n_train.py

# ResNet34八分类训练
python models/resnet_classifier.py --data-root data/classification_v2 --epochs 50 --batch-size 64 --lr 1e-3

# ViT-B/16预训练微调
python models/vit_pretrained_finetune.py --data-root data/classification_v2 --exp-name vit_pretrained_full --model-name vit_b_16 --epochs 30 --batch-size 64 --lr 1e-4 --patience 10
```

### 启动Web系统

```bash
cd web
python app.py
```

访问 http://localhost:5000 进行实时视频检测。

## 技术栈

- **检测框架**: Ultralytics YOLOv8
- **分类框架**: PyTorch + torchvision
- **Web框架**: Flask + OpenCV
- **可视化**: Matplotlib, Seaborn, GradCAM
- **硬件**: NVIDIA RTX 4060 Laptop (8GB)
- **环境**: conda yolo_medical (Python 3.10, PyTorch 2.11, CUDA 12.8)