"""模型模块包：本组自主设计的轻量化改进模块。

模块清单：
- GhostConvECA : Ghost 卷积 + ECA 通道注意力（替换标准 Conv 下采样）
- LWHead      : 跨尺度共享轻量检测头（替换标准 Detect 头）
- register    : 将自定义模块注入 ultralytics，使模型 yaml 可识别
"""

from .ghost_eca import ECA, GhostConvECA
from .lw_head import LWHead
from .register import register_modules

__all__ = ["ECA", "GhostConvECA", "LWHead", "register_modules"]