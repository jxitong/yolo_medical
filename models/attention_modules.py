"""
注意力模块实现
包含: SE (Squeeze-and-Excitation), ECA (Efficient Channel Attention), CBAM (Convolutional Block Attention Module)

用途: 在 YOLOv8 的 Neck 部分引入注意力机制，增强特征表达能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEAttention(nn.Module):
    """
    Squeeze-and-Excitation Attention
    论文: Squeeze-and-Excitation Networks (CVPR 2018)
    
    通过全局平均池化获取通道级信息，然后通过 FC 层学习通道权重
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ECAAttention(nn.Module):
    """
    Efficient Channel Attention
    论文: ECA-Net: Efficient Channel Attention for Deep CNN (CVPR 2020)
    
    通过 1D 卷积替代 FC 层，减少参数量
    """
    
    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        kernel_size = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float)) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """CBAM 的通道注意力部分"""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """CBAM 的空间注意力部分"""
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.sigmoid(self.conv(y))
        return x * y


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    论文: CBAM: Convolutional Block Attention Module (ECCV 2018)
    
    结合通道注意力和空间注意力
    """
    
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


ATTENTION_MODULES = {
    'SE': SEAttention,
    'ECA': ECAAttention,
    'CBAM': CBAM,
}


def get_attention_module(name: str, channels: int, **kwargs):
    """
    获取注意力模块
    
    Args:
        name: 注意力模块名称 ('SE', 'ECA', 'CBAM')
        channels: 输入通道数
        **kwargs: 其他参数
    
    Returns:
        注意力模块实例
    """
    if name not in ATTENTION_MODULES:
        raise ValueError(f"Unknown attention module: {name}. Available: {list(ATTENTION_MODULES.keys())}")
    return ATTENTION_MODULES[name](channels, **kwargs)


if __name__ == "__main__":
    x = torch.randn(2, 64, 32, 32)
    
    se = SEAttention(64)
    eca = ECAAttention(64)
    cbam = CBAM(64)
    
    print(f"Input shape: {x.shape}")
    print(f"SE output shape: {se(x).shape}")
    print(f"ECA output shape: {eca(x).shape}")
    print(f"CBAM output shape: {cbam(x).shape}")
    
    print(f"\nSE parameters: {sum(p.numel() for p in se.parameters())}")
    print(f"ECA parameters: {sum(p.numel() for p in eca.parameters())}")
    print(f"CBAM parameters: {sum(p.numel() for p in cbam.parameters())}")
