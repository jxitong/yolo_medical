"""
全局随机种子设置工具

用途：
    统一设置 random / numpy / torch / torch.cuda 的随机种子，
    确保实验可复现。

示例：
    from utils.seed import set_seed
    set_seed(42)

Requirements: R11.1
"""


def set_seed(seed: int) -> None:
    """设置全局随机种子，覆盖 random/numpy/torch/torch.cuda。

    Args:
        seed: 随机种子值
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
