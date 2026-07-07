"""InsightQueue 测试矩阵

测试覆盖以下模块：
  1. FeedbackStyle 数据类 — 默认值与自定义值
  2. InsightQueue.__init__ — 默认与自定义构造参数
  3. size / is_empty — 基本查询属性
  4. push() — 入队、排序、满队替换
  5. peek() — 查看最高优先级
  6. pop() — 弹出、冷却、回调
  7. pop_all() — 批量弹出、冷却
  8. pop_combined() — 合并弹出、按类别分组、阈值合并
  9. clear() — 清空队列
 10. set_cooldown() — 冷却时间控制
 11. _format_insight() — 格式化、截断

共约 41 个测试用例。
"""

import sys
import time

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.insight_filter import Insight
from src.core.insight_queue import FeedbackStyle, InsightQueue


# ============================================================================
# 辅助工厂
# ============================================================================

def make_insight(
    message: str = "测试洞察",
    importance: float = 0.5,
    category: str = "general",
):
    """创建一个 Insight 实例。"""
    return Insight(
        message=message,
        importance=importance,
        category=category,
        evolution_data={},
    )


# ============================================================================
# 1. TestFeedbackStyle — 反馈样式数据类
# ============================================================================

class TestFeedbackStyle:

    def test_default_prefix(self):
        """默认前缀应为 '💡 '。"""
        style = FeedbackStyle()
        assert style.prefix == "💡 "

    def test_default_max_length(self):
        """默认最大长度应为 100。"""
        style = FeedbackStyle()
        assert style.max_length == 100

    def test_custom_values(self):
        """自定义前缀、后缀、最大长度和合并阈值。"""
        style = FeedbackStyle(
            prefix="[提示] ",
            suffix="！",
            max_length=200,
            combine_threshold=5,
        )
        assert style.prefix == "[提示] "
        assert style.suffix == "！"
        assert style.max_length == 200
        assert style.combine_threshold == 5


# ============================================================================
# 2. TestInsightQueueInit — 初始化
# ============================================================================

class TestInsightQueueInit:

    def test_default_max_size(self):
        """默认最大队列为 10。"""
        q = InsightQueue()
        assert q.max_size == 10

    def test_default_style(self):
        """默认样式为 FeedbackStyle()。"""
        q = InsightQueue()
        assert isinstance(q.style, FeedbackStyle)
        assert q.style.prefix == "💡 "

    def test_default_on_notify_none(self):
        """默认 on_notify 为 None。"""
        q = InsightQueue()
        assert q.on_notify is None

    def test_custom_values(self):
        """自定义 max_size、style、on_notify。"""
        style = FeedbackStyle(prefix=">>> ")
        callback_called = []
        def cb(msg):
            callback_called.append(msg)
        q = InsightQueue(max_size=5, style=style, on_notify=cb)
        assert q.max_size == 5
        assert q.style.prefix == ">>> "
        assert q.on_notify is not None
        q.set_cooldown(0)
        q.push(make_insight())
        msg = q.pop()
        assert msg is not None
        assert len(callback_called) == 1
        assert msg in callback_called


# ============================================================================
# 3. TestInsightQueueSizeEmpty — 基本查询
# ============================================================================

class TestInsightQueueSizeEmpty:

    def test_initial_empty(self):
        """新队列为空。"""
        q = InsightQueue()
        assert q.is_empty is True

    def test_initial_size_zero(self):
        """新队列大小为 0。"""
        q = InsightQueue()
        assert q.size == 0

    def test_after_push_size_one(self):
        """推入一条后大小为 1。"""
        q = InsightQueue()
        q.push(make_insight())
        assert q.size == 1

    def test_after_push_is_empty_false(self):
        """推入一条后 is_empty 为 False。"""
        q = InsightQueue()
        q.push(make_insight())
        assert q.is_empty is False


# ============================================================================
# 4. TestInsightQueuePush — 入队
# ============================================================================

class TestInsightQueuePush:

    def test_push_returns_true(self):
        """推入成功返回 True。"""
        q = InsightQueue()
        assert q.push(make_insight()) is True

    def test_push_sorts_by_importance(self):
        """推入后队列按重要性降序排列。"""
        q = InsightQueue()
        q.push(make_insight(importance=0.3))
        q.push(make_insight(importance=0.9))
        q.push(make_insight(importance=0.5))
        # 最高优先级在前
        assert q._queue[0].importance == 0.9
        assert q._queue[1].importance == 0.5
        assert q._queue[2].importance == 0.3

    def test_push_high_importance_first(self):
        """高重要性洞察排在队列最前。"""
        q = InsightQueue()
        q.push(make_insight(importance=0.1))
        q.push(make_insight(importance=1.0))
        assert q._queue[0].importance == 1.0

    def test_push_to_full_queue_replaces_lowest(self):
        """满队时新洞察重要性高于最低值则替换最低。"""
        q = InsightQueue(max_size=2)
        q.push(make_insight(importance=0.4))
        q.push(make_insight(importance=0.6))
        result = q.push(make_insight(importance=0.8))
        assert result is True
        assert q.size == 2
        # 最低重要性 0.4 被替换
        assert all(i.importance != 0.4 for i in q._queue)

    def test_push_to_full_queue_drops_lower_importance(self):
        """满队时新洞察重要性不高于最低值则被丢弃。"""
        q = InsightQueue(max_size=2)
        q.push(make_insight(importance=0.5))
        q.push(make_insight(importance=0.6))
        result = q.push(make_insight(importance=0.2))
        assert result is False
        assert q.size == 2


# ============================================================================
# 5. TestInsightQueuePeek — 查看最高优先级
# ============================================================================

class TestInsightQueuePeek:

    def test_peek_empty_returns_none(self):
        """空队列 peek 返回 None。"""
        q = InsightQueue()
        assert q.peek() is None

    def test_peek_returns_highest_importance(self):
        """peek 返回最高重要性洞察的格式化消息。"""
        q = InsightQueue()
        q.push(make_insight(message="低重要", importance=0.2))
        q.push(make_insight(message="高重要", importance=0.9))
        msg = q.peek()
        assert msg is not None
        assert "高重要" in msg

    def test_peek_does_not_remove(self):
        """peek 不改变队列。"""
        q = InsightQueue()
        q.push(make_insight())
        q.peek()
        assert q.size == 1

    def test_peek_formats_with_prefix(self):
        """peek 返回的消息包含前缀。"""
        q = InsightQueue()
        q.push(make_insight(message="hello"))
        msg = q.peek()
        assert msg is not None
        assert "💡 " in msg


# ============================================================================
# 6. TestInsightQueuePop — 弹出
# ============================================================================

class TestInsightQueuePop:

    def test_pop_empty_returns_none(self):
        """空队列 pop 返回 None。"""
        q = InsightQueue()
        q.set_cooldown(0)
        assert q.pop() is None

    def test_pop_returns_formatted_message(self):
        """pop 返回格式化的消息。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight(message="test pop"))
        msg = q.pop()
        assert msg is not None
        assert "test pop" in msg

    def test_pop_removes_item(self):
        """pop 后队列减少一项。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight())
        q.push(make_insight())
        q.pop()
        assert q.size == 1

    def test_pop_cooldown_blocks(self):
        """冷却时间内 pop 返回 None。"""
        q = InsightQueue()
        q.set_cooldown(999)  # 超长冷却
        q.push(make_insight())
        q._last_pop_time = time.time()  # 模拟刚弹出
        assert q.pop() is None

    def test_pop_with_on_notify_callback(self):
        """pop 触发 on_notify 回调。"""
        received = []
        def cb(msg):
            received.append(msg)
        q = InsightQueue(on_notify=cb)
        q.set_cooldown(0)
        q.push(make_insight(message="notify test"))
        q.pop()
        assert len(received) == 1
        assert "notify test" in received[0]


# ============================================================================
# 7. TestInsightQueuePopAll — 批量弹出
# ============================================================================

class TestInsightQueuePopAll:

    def test_pop_all_empty_returns_list(self):
        """空队列 pop_all 返回空列表。"""
        q = InsightQueue()
        q.set_cooldown(0)
        assert q.pop_all() == []

    def test_pop_all_returns_all_messages(self):
        """pop_all 返回所有格式化消息。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight(message="msg1"))
        q.push(make_insight(message="msg2"))
        msgs = q.pop_all()
        assert len(msgs) == 2
        assert "msg1" in msgs[0]
        assert "msg2" in msgs[1]

    def test_pop_all_clears_queue(self):
        """pop_all 清空队列。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight())
        q.push(make_insight())
        q.pop_all()
        assert q.size == 0
        assert q.is_empty is True

    def test_pop_all_cooldown_blocks(self):
        """冷却时间内 pop_all 返回空列表。"""
        q = InsightQueue()
        q.push(make_insight())
        q.set_cooldown(999)
        q._last_pop_time = time.time()
        assert q.pop_all() == []
        # 队列未被清空
        assert q.size == 1


# ============================================================================
# 8. TestInsightQueuePopCombined — 合并弹出
# ============================================================================

class TestInsightQueuePopCombined:

    def test_pop_combined_empty_returns_none(self):
        """空队列 pop_combined 返回 None。"""
        q = InsightQueue()
        q.set_cooldown(0)
        assert q.pop_combined() is None

    def test_pop_combined_merges(self):
        """pop_combined 将所有洞察合并为一条消息。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight(message="A", category="cat1"))
        q.push(make_insight(message="B", category="cat2"))
        result = q.pop_combined()
        assert result is not None
        assert "A" in result
        assert "B" in result
        # 队列已清空
        assert q.size == 0

    def test_pop_combined_groups_by_category(self):
        """pop_combined 按类别分组。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight(message="X", category="same_cat"))
        q.push(make_insight(message="Y", category="same_cat"))
        result = q.pop_combined()
        assert result is not None
        assert "X" in result
        assert "Y" in result

    def test_pop_combined_combines_with_threshold(self):
        """超过合并阈值的同类洞察被合并。"""
        style = FeedbackStyle(combine_threshold=2)
        q = InsightQueue(style=style)
        q.set_cooldown(0)
        # 推入 3 条同类别洞察，超过阈值 2
        for i in range(3):
            q.push(make_insight(message=f"insight_{i}", category="bulk"))
        result = q.pop_combined()
        assert result is not None
        # 合并消息中应包含数量提示
        assert "处调整" in result


# ============================================================================
# 9. TestInsightQueueClear — 清空队列
# ============================================================================

class TestInsightQueueClear:

    def test_clear_returns_count(self):
        """clear 返回清除的洞察数。"""
        q = InsightQueue()
        q.push(make_insight())
        q.push(make_insight())
        count = q.clear()
        assert count == 2

    def test_clear_empties_queue(self):
        """clear 后队列为空。"""
        q = InsightQueue()
        q.push(make_insight())
        q.clear()
        assert q.is_empty is True
        assert q.size == 0

    def test_clear_on_empty_returns_zero(self):
        """空队列 clear 返回 0。"""
        q = InsightQueue()
        count = q.clear()
        assert count == 0


# ============================================================================
# 10. TestInsightQueueSetCooldown — 冷却时间控制
# ============================================================================

class TestInsightQueueSetCooldown:

    def test_set_cooldown_zero_disables(self):
        """冷却时间为 0 时可连续弹出。"""
        q = InsightQueue()
        q.set_cooldown(0)
        q.push(make_insight())
        q.push(make_insight())
        msg1 = q.pop()
        msg2 = q.pop()
        assert msg1 is not None
        assert msg2 is not None

    def test_set_cooldown_high_value(self):
        """高冷却值阻止连续弹出。"""
        q = InsightQueue()
        q.set_cooldown(999)
        q.push(make_insight())
        msg1 = q.pop()
        assert msg1 is not None
        # 第二次 pop 被冷却阻止
        assert q.pop() is None


# ============================================================================
# 11. TestInsightQueueFormatInsight — 格式化
# ============================================================================

class TestInsightQueueFormatInsight:

    def test_format_with_prefix_suffix(self):
        """格式化包含前缀和后缀。"""
        style = FeedbackStyle(prefix=">>", suffix="<<")
        q = InsightQueue(style=style)
        q.push(make_insight(message="hello"))
        msg = q._format_insight(q._queue[0])
        assert msg == ">>hello<<"

    def test_format_truncates_long_message(self):
        """超过 max_length 的消息被截断并附加 '...'。"""
        style = FeedbackStyle(max_length=10)
        q = InsightQueue(style=style)
        q.push(make_insight(message="this is a very long message"))
        msg = q._format_insight(q._queue[0])
        # 截断后总长度不应超过 max_length + prefix 长度
        assert "..." in msg

    def test_format_preserves_short_message(self):
        """短消息不被截断。"""
        q = InsightQueue()
        q.push(make_insight(message="short"))
        msg = q._format_insight(q._queue[0])
        assert "short" in msg
        assert "..." not in msg
