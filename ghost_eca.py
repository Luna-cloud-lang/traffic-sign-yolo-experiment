"""自主改进模块一：GhostConvECA（Ghost 卷积 + ECA 通道注意力）。

设计动机：
- Ghost 卷积仅用一半通道做标准卷积（固有特征图），另一半通过对固有
  特征图做廉价线性变换（深度可分离 3x3 卷积）生成"幻影特征图"，
  参数量与计算量约为标准卷积的 50%~60%；
- 廉价变换会带来通道间信息交互的损失，因此在拼接后接 ECA 通道注意力，
  以近乎零参数的代价（一维卷积）自适应地重新校准通道响应，
  补偿轻量化带来的精度损失。
"""

import math

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


def eca_kernel_size(channels: int, gamma: int = 2, b: int = 1) -> int:
    """ECA 自适应一维卷积核大小：k 与通道数呈对数关系，保证奇数且不小于 3。"""
    t = int(abs((math.log2(channels) + b) / gamma))
    k = t if t % 2 else t + 1
    return max(3, k)


class ECA(nn.Module):
    """ECA 通道注意力模块（Efficient Channel Attention）。

    结构：全局平均池化 -> 一维卷积（跨通道信息交互）-> Sigmoid 加权。
    相比 SE 模块省去了全连接层，参数量仅为一维卷积核大小个。
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        k = eca_kernel_size(channels, gamma, b)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B,C,H,W -> B,C -> B,1,C，经一维卷积后恢复为通道权重
        y = x.mean(dim=(2, 3))
        y = self.conv(y.unsqueeze(1)).sigmoid()  # B,1,C
        return x * y.squeeze(1).unsqueeze(-1).unsqueeze(-1)


class GhostConvECA(nn.Module):
    """Ghost 卷积 + ECA 注意力（本组自主设计）。

    参数约定与 ultralytics 的 Conv 一致：(c1, c2, k, s, act)，
    以便模型 yaml 中直接以 GhostConvECA 替换 Conv。
    """

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, act: bool = True) -> None:
        super().__init__()
        assert c2 % 2 == 0, "GhostConvECA 要求输出通道数为偶数（width=8 对齐时恒成立）"
        inter = c2 // 2
        # 固有特征图：标准卷积，通道减半
        self.primary = Conv(c1, inter, k, s, act=act)
        # 幻影特征图：对固有特征做廉价线性变换（深度可分离卷积）
        self.cheap = Conv(inter, inter, 3, 1, act=act)
        # ECA 通道注意力：校准拼接后的全部通道
        self.eca = ECA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.primary(x)
        y2 = self.cheap(y1)
        return self.eca(torch.cat((y1, y2), dim=1))