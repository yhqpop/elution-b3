"""测试全局配置 — 所有测试自动使用的 fixture。

解决 MetaMonitor 全局单例跨测试污染的问题：
  _get_meta_monitor() 返回一个全局缓存的 MetaMonitor 实例，
  其 rate limit 在测试之间累积，导致后续测试被静默阻塞。
  
  本 conftest 在每个测试前重置该单例。
"""

import pytest


@pytest.fixture(autouse=True)
def reset_meta_monitor():
    """每个测试前重置 MetaMonitor 全局单例，防止 rate limit 跨测试污染。"""
    from src.core.evolution_engine import _reset_meta_monitor
    _reset_meta_monitor()
    yield
