"""自主改进模块二：LWHead（Lightweight shared detection Head，跨尺度共享轻量检测头）。

设计动机（相对标准 Detect 头的改进）：
1. 3x3 卷积全部替换为 1x1 卷积，单层参数量降为原来的 1/9；
2. 三个检测尺度（P3/P4/P5）各自先经"尺度专属 1x1 降维层"对齐到统一
   通道数，再复用同一组"共享中间层"提取 cls/reg 特征，中间层参数
   只计算一次、三尺度共享，进一步压缩检测头参数量；
3. 每个尺度仍保留专属输出层（1x1），保证各尺度回归/分类输出通道
   与官方 Detect 完全一致（4*reg_max 与 nc），因此可直接复用父类
   的 forward / 推理 / 导出逻辑，兼容性零改动。
"""

import torch.nn as nn
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect


class LWHead(Detect):
    """跨尺度共享轻量检测头（本组自主设计）。

    参数约定与官方 Detect 一致：__init__(nc, ch)，其中 nc 为类别数、
    ch 为各输入尺度的通道数列表，可在模型 yaml 中直接替换 Detect。
    """

    def __init__(self, nc: int, ch=()) -> None:
        super().__init__(nc, ch)
        # 读取父类 DFL 的 reg_max 推导回归分支输出通道（4*reg_max），
        # 不依赖父类 cv2 的内部结构，兼容不同 ultralytics 8.3.x 小版本
        reg_out = 4 * self.dfl.conv.in_channels  # DFL 卷积输入通道数即 reg_max
        cls_out = nc
        c_ = max(16, ch[0] // 4)  # 中间通道数，与官方 hidden 通道保持一致量级

        # 共享中间层：三个尺度复用同一实例（参数共享的核心）
        shared_reg = Conv(c_, c_, 1)
        shared_cls = Conv(c_, c_, 1)

        # 每个尺度：专属降维(1x1) -> 共享中间层(1x1) -> 专属输出(原生 nn.Conv2d)
        # 末层用原生 nn.Conv2d：与官方 Detect 一致（带 .bias 供 bias_init 使用，且输出层不应带激活）
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(ch[i], c_, 1), shared_reg, nn.Conv2d(c_, reg_out, 1))
            for i in range(self.nl)
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(ch[i], c_, 1), shared_cls, nn.Conv2d(c_, cls_out, 1))
            for i in range(self.nl)
        )