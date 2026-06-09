"""
将 CBAM 注意力机制真正嵌入 YOLOv8 网络结构。

与 yolov8n_attention_v2.py(仅调超参、模型结构未变)不同:本模块通过向
Ultralytics 的模块解析器(parse_model)注册自定义 CBAM 层,并配合
cfg/yolov8n_cbam.yaml,在检测头前对 P3/P4/P5 特征图施加注意力,
使模型结构在物理上区别于基线。

关键:无需修改 Ultralytics 安装目录(site-packages)下的任何源码。
注册在运行时动态完成 —— 这解决了 models/README.md 里 Q3 提到的
"自定义模块难以嵌入" 的问题。

用法:
    from yolo_cbam import build_cbam_yolo, verify
    verify()                       # 先验证 CBAM 已被插入并能前向
    model = build_cbam_yolo()      # 构建模型并加载可匹配的预训练权重
"""

from pathlib import Path

import torch
import ultralytics.nn.tasks as tasks
from ultralytics import YOLO

# 复用项目已有的 CBAM 实现(models/attention_modules.py)
from attention_modules import CBAM

# ---------------------------------------------------------------------------
# 核心:把 CBAM 注入 Ultralytics 解析器的命名空间
# ---------------------------------------------------------------------------
# parse_model 解析 yaml 时,对非 "nn.*" 的层名用 globals()[name] 查找类。
# 给 ultralytics.nn.tasks 模块设置同名属性,其值即进入该模块的 globals(),
# 于是 yaml 里写的 "CBAM" 就能被解析到对应的类。
tasks.CBAM = CBAM

# 兼容部分版本会从 ultralytics.nn.modules 命名空间查找的情况
try:
    import ultralytics.nn.modules as _modules

    _modules.CBAM = CBAM
except Exception:  # noqa: BLE001  不同版本结构差异,失败可忽略
    pass

CFG_PATH = Path(__file__).resolve().parent / "cfg" / "yolov8n_cbam.yaml"
PRETRAINED = Path(__file__).resolve().parent.parent / "yolov8n.pt"


def build_cbam_yolo(pretrained: bool = True) -> YOLO:
    """
    构建嵌入 CBAM 的 YOLOv8n。

    Args:
        pretrained: 是否从 yolov8n.pt 迁移可匹配的权重。
            backbone / neck 的卷积层会按层名加载预训练权重;
            新增的 CBAM 层与 Detect 头(类别数不同)保持随机初始化,
            这与基线 yolov8n_train.py 从预训练微调的行为一致。
    """
    model = YOLO(str(CFG_PATH))
    if pretrained and PRETRAINED.exists():
        model.load(str(PRETRAINED))
        print(f"[INFO] 已从 {PRETRAINED.name} 加载匹配的预训练权重(CBAM 层为随机初始化)")
    elif pretrained:
        print(f"[WARN] 未找到预训练权重 {PRETRAINED},将从头初始化")
    return model


def verify() -> YOLO:
    """验证 CBAM 确实被插入网络,并能完成一次前向传播。"""
    model = build_cbam_yolo(pretrained=False)

    n_cbam = sum(1 for m in model.model.modules() if isinstance(m, CBAM))
    print(f"[INFO] 模型中 CBAM 模块数量: {n_cbam}")
    assert n_cbam == 3, f"期望 3 个 CBAM(P3/P4/P5),实际 {n_cbam} 个,请检查 yaml 与注册逻辑"

    model.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        _ = model.model(x)
    print("[INFO] 前向传播成功 —— CBAM 已真正嵌入 YOLOv8 网络结构。")

    # 打印含 CBAM 的层,便于在报告里展示结构
    for i, m in enumerate(model.model.model):
        if isinstance(m, CBAM):
            print(f"        layer[{i}] = {m.__class__.__name__}")
    return model


if __name__ == "__main__":
    verify()
