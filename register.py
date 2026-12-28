"""自定义模块注册：以"官方名替换"方式将本组自主设计的模块注入 ultralytics。

适配原理（针对 ultralytics 8.3.x 的 parse_model 实现）：
parse_model 通过 frozenset 成员测试（base_modules / 检测头集合）决定参数
注入方式。自定义类即使注入 tasks 命名空间也不在这些集合中，会掉入兜底
分支导致参数错位。因此本文件不注册新名字，而是把官方模块名绑定替换为
改进版本：
- tasks.GhostConv -> GhostConvECA（yaml 中写 GhostConv）
- tasks.Detect    -> LWHead（yaml 中写 Detect）
parse_model 构建 frozenset 时读取的正是 tasks 命名空间中的这些名字，
因此成员测试与参数注入完全按官方约定进行，兼容性最佳。

消融实验需要"只启用部分改进"时，通过 ghost / head 参数细粒度控制。
"""

from ultralytics.nn import tasks

from .ghost_eca import GhostConvECA
from .lw_head import LWHead

# 保存官方模块引用，供消融实验按需恢复
_OFFICIAL_GHOSTCONV = tasks.GhostConv
_OFFICIAL_DETECT = tasks.Detect


def register_modules(ghost: bool = True, head: bool = True) -> None:
    """将官方模块名绑定替换为自主改进模块（幂等，可重复调用）。

    Args:
        ghost: True 时 GhostConv -> GhostConvECA（改进一）。
        head:  True 时 Detect -> LWHead（改进二）。
    """
    tasks.GhostConv = GhostConvECA if ghost else _OFFICIAL_GHOSTCONV
    tasks.Detect = LWHead if head else _OFFICIAL_DETECT