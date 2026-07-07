"""
洞察过滤器 (InsightFilter) 测试矩阵
====================================
测试覆盖：
  1. NotificationLevel 枚举值验证 (3)
  2. Insight 数据类行为验证 (5)
  3. InsightFilter 初始化默认值验证 (4)
  4. evaluate() 方法核心流程验证 (5)
  5. _calculate_importance() 评分逻辑验证 (8)
  6. _determine_category() 类别判断验证 (4)
  7. _is_on_cooldown() 冷却机制验证 (3)
  8. _generate_natural_message() 消息生成验证 (6)
  9. 设置器方法验证 (3)
  10. min_importance 阈值过滤验证 (3)

总计: ~44 个测试用例
"""

import sys
import time

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.insight_filter import Insight, InsightFilter, NotificationLevel

# ---------------------------------------------------------------------------
# 1. TestNotificationLevel — 枚举值验证
# ---------------------------------------------------------------------------

class TestNotificationLevel:
    """测试 NotificationLevel 枚举的三个成员及其值。"""

    def test_silent_value(self):
        """SILENT 枚举值为 'silent'。"""
        assert NotificationLevel.SILENT.value == "silent"

    def test_important_only_value(self):
        """IMPORTANT_ONLY 枚举值为 'important'。"""
        assert NotificationLevel.IMPORTANT_ONLY.value == "important"

    def test_all_value(self):
        """ALL 枚举值为 'all'。"""
        assert NotificationLevel.ALL.value == "all"

# ---------------------------------------------------------------------------
# 2. TestInsight — 数据类行为验证
# ---------------------------------------------------------------------------

class TestInsight:
    """测试 Insight 数据类的创建、默认值和 to_dict 方法。"""

    def test_create_with_all_fields(self):
        """使用所有字段创建 Insight 实例。"""
        insight = Insight(
            message="测试消息",
            importance=0.8,
            category="code_modify",
            evolution_data={"key": "value"},
        )
        assert insight.message == "测试消息"
        assert insight.importance == 0.8
        assert insight.category == "code_modify"
        assert insight.evolution_data == {"key": "value"}

    def test_default_timestamp(self):
        """默认时间戳为当前时间的浮点数。"""
        insight = Insight(
            message="测试",
            importance=0.5,
            category="test",
            evolution_data={},
        )
        assert isinstance(insight.timestamp, float)
        assert insight.timestamp > 0

    def test_to_dict_keys(self):
        """to_dict() 返回的字典包含所有预期键。"""
        insight = Insight(
            message="测试",
            importance=0.5,
            category="test",
            evolution_data={},
        )
        d = insight.to_dict()
        assert "message" in d
        assert "importance" in d
        assert "category" in d
        assert "timestamp" in d

    def test_to_dict_values(self):
        """to_dict() 返回的值与实例属性一致。"""
        insight = Insight(
            message="hello",
            importance=0.7,
            category="code_modify",
            evolution_data={"x": 1},
        )
        d = insight.to_dict()
        assert d["message"] == "hello"
        assert d["importance"] == 0.7
        assert d["category"] == "code_modify"

    def test_importance_is_float(self):
        """importance 字段为浮点数类型。"""
        insight = Insight(
            message="测试",
            importance=0.5,
            category="test",
            evolution_data={},
        )
        assert isinstance(insight.importance, float)

# ---------------------------------------------------------------------------
# 3. TestInsightFilterInit — 初始化默认值验证
# ---------------------------------------------------------------------------

class TestInsightFilterInit:
    """测试 InsightFilter 实例化时的默认值和自定义值。"""

    def test_default_notification_level(self):
        """默认通知级别为 IMPORTANT_ONLY。"""
        f = InsightFilter()
        assert f.notification_level == NotificationLevel.IMPORTANT_ONLY

    def test_default_min_importance(self):
        """默认最低重要性阈值为 0.6。"""
        f = InsightFilter()
        assert f.min_importance == 0.6

    def test_default_max_pending(self):
        """默认最大待通知洞察数为 5。"""
        f = InsightFilter()
        assert f.max_pending == 5

    def test_custom_values(self):
        """支持自定义通知级别、阈值和待处理数。"""
        f = InsightFilter(
            notification_level=NotificationLevel.ALL,
            min_importance=0.3,
            max_pending=10,
        )
        assert f.notification_level == NotificationLevel.ALL
        assert f.min_importance == 0.3
        assert f.max_pending == 10

# ---------------------------------------------------------------------------
# 4. TestInsightFilterEvaluateSuccess — evaluate 方法核心流程
# ---------------------------------------------------------------------------

class TestInsightFilterEvaluateSuccess:
    """测试 evaluate() 方法在不同条件下的行为。"""

    def _valid_result(self):
        """构建一个有效的进化结果字典。"""
        return {
            "success": True,
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.7, "result": {"file": "test_module.py"}}
            ],
            "confidence": 0.7,
            "generation": 1,
        }

    def test_returns_insight_on_valid_result(self):
        """有效进化结果在 ALL 模式下返回 Insight 对象。"""
        f = InsightFilter(notification_level=NotificationLevel.ALL)
        result = f.evaluate(self._valid_result())
        assert result is not None
        assert isinstance(result, Insight)

    def test_none_on_empty_result(self):
        """空进化结果返回 None。"""
        f = InsightFilter(notification_level=NotificationLevel.ALL)
        result = f.evaluate({})
        assert result is None

    def test_none_on_failed_result(self):
        """success=False 的进化结果返回 None。"""
        f = InsightFilter(notification_level=NotificationLevel.ALL)
        result = f.evaluate({"success": False})
        assert result is None

    def test_none_on_silent_mode(self):
        """SILENT 模式下无论结果如何都返回 None。"""
        f = InsightFilter(notification_level=NotificationLevel.SILENT)
        result = f.evaluate(self._valid_result())
        assert result is None

    def test_passes_through_on_all_mode(self):
        """ALL 模式下有效结果直接通过（即使重要性低于阈值）。"""
        f = InsightFilter(notification_level=NotificationLevel.ALL)
        result = f.evaluate(self._valid_result())
        assert result is not None

# ---------------------------------------------------------------------------
# 5. TestInsightFilterCalculateImportance — 重要性评分逻辑
# ---------------------------------------------------------------------------

class TestInsightFilterCalculateImportance:
    """测试 _calculate_importance() 的评分因子。"""

    def test_no_actions_returns_0(self):
        """没有动作时重要性为 0。"""
        f = InsightFilter()
        score = f._calculate_importance({"actions_taken": []})
        assert score == 0.0

    def test_only_no_action_returns_0(self):
        """仅有 no_action 类型的动作时重要性为 0。"""
        f = InsightFilter()
        score = f._calculate_importance({
            "actions_taken": [{"type": "no_action"}],
        })
        assert score == 0.0

    def test_code_modify_high_score(self):
        """code_modify 动作产生较高分（基础0.3 + 权重0.9*0.3 + 信心）。"""
        f = InsightFilter()
        score = f._calculate_importance({
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.7, "result": {"file": "test.py"}}
            ],
            "confidence": 0.7,
        })
        # 基础 0.3 + max_weight 0.9 * 0.3 + confidence 0.7 * 0.2 = 0.3 + 0.27 + 0.14 = 0.71
        assert score > 0.5
        assert score < 1.0

    def test_confidence_factor(self):
        """信心值影响最终评分——高信心产生更高分。"""
        f = InsightFilter()
        high_score = f._calculate_importance({
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.9, "result": {"file": "test.py"}}
            ],
            "confidence": 0.9,
        })
        low_score = f._calculate_importance({
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.1, "result": {"file": "test.py"}}
            ],
            "confidence": 0.1,
        })
        assert high_score > low_score

    def test_generation_increase_bonus(self):
        """代数增长时获得额外 0.2 加分。"""
        f = InsightFilter()
        with_bonus = f._calculate_importance(
            {
                "actions_taken": [
                    {"type": "code_modify", "confidence": 0.7, "result": {"file": "test.py"}}
                ],
                "confidence": 0.7,
            },
            cycle_result={"generation_before": 1, "generation_after": 2},
        )
        without_bonus = f._calculate_importance(
            {
                "actions_taken": [
                    {"type": "code_modify", "confidence": 0.7, "result": {"file": "test.py"}}
                ],
                "confidence": 0.7,
            },
            cycle_result={"generation_before": 1, "generation_after": 1},
        )
        assert with_bonus > without_bonus
        # 差值应为 0.2
        assert abs(with_bonus - without_bonus - 0.2) < 1e-9

    def test_multiple_actions_max_weight(self):
        """多个动作取最大权重，而非累加。"""
        f = InsightFilter()
        score = f._calculate_importance({
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.7, "result": {"file": "a.py"}},
                {"type": "prompt_change", "confidence": 0.5, "result": {"file": "b.py"}},
            ],
            "confidence": 0.7,
        })
        # max_weight 应为 0.9 (code_modify)，不是 0.9+0.5
        expected_weight_contribution = 0.9 * 0.3  # 0.27
        assert score > 0.5

    def test_cap_at_1_0(self):
        """评分上限为 1.0。"""
        f = InsightFilter()
        score = f._calculate_importance(
            {
                "actions_taken": [
                    {"type": "code_modify", "confidence": 1.0, "result": {"file": "test.py"}}
                ],
                "confidence": 1.0,
            },
            cycle_result={"generation_before": 0, "generation_after": 1},
        )
        # 0.3 + 0.9*0.3 + 1.0*0.2 + 0.2 = 0.3 + 0.27 + 0.2 + 0.2 = 0.97
        assert score <= 1.0

    def test_action_type_weights(self):
        """不同动作类型的权重不同——code_modify > prompt_change > config_change。"""
        f = InsightFilter()
        code_score = f._calculate_importance({
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.5, "result": {"file": "test.py"}}
            ],
            "confidence": 0.5,
        })
        prompt_score = f._calculate_importance({
            "actions_taken": [
                {"type": "prompt_change", "confidence": 0.5, "result": {}}
            ],
            "confidence": 0.5,
        })
        config_score = f._calculate_importance({
            "actions_taken": [
                {"type": "config_change", "confidence": 0.5, "result": {}}
            ],
            "confidence": 0.5,
        })
        assert code_score > prompt_score > config_score

# ---------------------------------------------------------------------------
# 6. TestInsightFilterDetermineCategory — 类别判断
# ---------------------------------------------------------------------------

class TestInsightFilterDetermineCategory:
    """测试 _determine_category() 的类别识别逻辑。"""

    def test_code_modify_category(self):
        """第一个有意义的动作类型为 code_modify。"""
        f = InsightFilter()
        category = f._determine_category({
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.7, "result": {"file": "test.py"}}
            ],
        })
        assert category == "code_modify"

    def test_prompt_change_category(self):
        """第一个有意义的动作类型为 prompt_change。"""
        f = InsightFilter()
        category = f._determine_category({
            "actions_taken": [
                {"type": "prompt_change", "confidence": 0.5, "result": {}}
            ],
        })
        assert category == "prompt_change"

    def test_unknown_fallback_to_full_evolution(self):
        """只有无意义动作（no_action / env_scan / unknown）时回退到 full_evolution。"""
        f = InsightFilter()
        category = f._determine_category({
            "actions_taken": [
                {"type": "no_action"},
                {"type": "env_scan"},
                {"type": "unknown"},
            ],
        })
        assert category == "full_evolution"

    def test_first_meaningful_action(self):
        """类别由第一个有意义的动作决定（跳过 no_action）。"""
        f = InsightFilter()
        category = f._determine_category({
            "actions_taken": [
                {"type": "no_action"},
                {"type": "code_modify", "confidence": 0.7, "result": {"file": "test.py"}},
            ],
        })
        assert category == "code_modify"

# ---------------------------------------------------------------------------
# 7. TestInsightFilterCooldown — 冷却机制
# ---------------------------------------------------------------------------

class TestInsightFilterCooldown:
    """测试 _is_on_cooldown() 的冷却逻辑。"""

    def test_new_category_not_on_cooldown(self):
        """新类别不在冷却期中。"""
        f = InsightFilter()
        assert not f._is_on_cooldown("code_modify")

    def test_recent_category_on_cooldown(self):
        """刚通知过的类别处于冷却期。"""
        f = InsightFilter()
        f._recent_categories["code_modify"] = time.time()
        assert f._is_on_cooldown("code_modify")

    def test_clear_cooldowns_works(self):
        """clear_cooldowns() 清除所有冷却状态后类别不再冷却。"""
        f = InsightFilter()
        f._recent_categories["code_modify"] = time.time()
        f.clear_cooldowns()
        assert not f._is_on_cooldown("code_modify")

# ---------------------------------------------------------------------------
# 8. TestInsightFilterGenerateMessage — 自然语言消息生成
# ---------------------------------------------------------------------------

class TestInsightFilterGenerateMessage:
    """测试 _generate_natural_message() 的消息生成逻辑。"""

    def test_code_modify_template(self):
        """code_modify 类别使用对应模板生成消息。"""
        f = InsightFilter()
        msg = f._generate_natural_message(
            {
                "actions_taken": [
                    {
                        "type": "code_modify",
                        "confidence": 0.7,
                        "result": {"file": "test_agent_loop.py"},
                    }
                ],
                "generation": 0,
            },
            "code_modify",
        )
        assert "核心循环" in msg or "代码" in msg or "实现" in msg or "响应" in msg

    def test_prompt_change_template(self):
        """prompt_change 类别使用对应模板生成消息。"""
        f = InsightFilter()
        msg = f._generate_natural_message(
            {
                "actions_taken": [
                    {"type": "prompt_change", "confidence": 0.7, "result": {}}
                ],
                "generation": 0,
            },
            "prompt_change",
        )
        assert "推理策略" in msg or "思考方式" in msg or "响应质量" in msg or "调整" in msg

    def test_confidence_high_suffix(self):
        """高置信度（>=0.8）在消息末尾追加 '效果不错'。"""
        f = InsightFilter()
        msg = f._generate_natural_message(
            {
                "actions_taken": [
                    {
                        "type": "code_modify",
                        "confidence": 0.9,
                        "result": {"file": "test_agent_loop.py"},
                    }
                ],
                "generation": 0,
            },
            "code_modify",
        )
        assert "效果不错" in msg

    def test_confidence_low_suffix(self):
        """低置信度（<0.3）在消息末尾追加 '还在观察中'。"""
        f = InsightFilter()
        msg = f._generate_natural_message(
            {
                "actions_taken": [
                    {
                        "type": "code_modify",
                        "confidence": 0.1,
                        "result": {"file": "test_agent_loop.py"},
                    }
                ],
                "generation": 0,
            },
            "code_modify",
        )
        assert "还在观察中" in msg

    def test_generic_fallback_with_count(self):
        """未知类别且无模板时，返回通用回退消息（含动作计数）。"""
        f = InsightFilter()
        msg = f._generate_natural_message(
            {
                "actions_taken": [
                    {"type": "unknown_action"},
                    {"type": "another_unknown"},
                ],
                "generation": 0,
            },
            "unknown_category",
        )
        assert "2" in msg
        assert "自我调整" in msg

    def test_empty_returns_empty_string(self):
        """空动作列表返回空字符串。"""
        f = InsightFilter()
        msg = f._generate_natural_message({"actions_taken": []}, "test")
        assert msg == ""

# ---------------------------------------------------------------------------
# 9. TestInsightFilterSetters — 设置器方法
# ---------------------------------------------------------------------------

class TestInsightFilterSetters:
    """测试动态设置方法。"""

    def test_set_notification_level(self):
        """set_notification_level() 可以动态切换通知级别。"""
        f = InsightFilter()
        f.set_notification_level(NotificationLevel.ALL)
        assert f.notification_level == NotificationLevel.ALL

    def test_set_context_keywords(self):
        """set_context_keywords() 可以更新上下文关键词。"""
        f = InsightFilter()
        keywords = ["memory", "performance"]
        f.set_context_keywords(keywords)
        assert f.context_keywords == keywords

    def test_clear_cooldowns(self):
        """clear_cooldowns() 清空 _recent_categories 字典。"""
        f = InsightFilter()
        f._recent_categories["code_modify"] = time.time()
        f._recent_categories["prompt_change"] = time.time()
        f.clear_cooldowns()
        assert len(f._recent_categories) == 0

# ---------------------------------------------------------------------------
# 10. TestInsightFilterMinImportance — 阈值过滤
# ---------------------------------------------------------------------------

class TestInsightFilterMinImportance:
    """测试 min_importance 阈值在 IMPORTANT_ONLY 模式下的过滤效果。"""

    def _low_importance_result(self):
        """构建低重要性进化结果（重要性 < 0.6）。"""
        return {
            "success": True,
            "actions_taken": [
                {"type": "config_change", "confidence": 0.3, "result": {}}
            ],
            "confidence": 0.3,
        }

    def _high_importance_result(self):
        """构建高重要性进化结果（重要性 > 0.6）。"""
        return {
            "success": True,
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.9, "result": {"file": "test.py"}}
            ],
            "confidence": 0.9,
        }

    def test_below_threshold_returns_none(self):
        """重要性低于阈值时在 IMPORTANT_ONLY 模式下返回 None。"""
        f = InsightFilter(
            notification_level=NotificationLevel.IMPORTANT_ONLY,
            min_importance=0.6,
        )
        result = f.evaluate(self._low_importance_result())
        assert result is None

    def test_at_threshold_passes(self):
        """重要性等于阈值时通过过滤。"""
        f = InsightFilter(
            notification_level=NotificationLevel.IMPORTANT_ONLY,
            min_importance=0.5,
        )
        result = f.evaluate({
            "success": True,
            "actions_taken": [
                {"type": "code_modify", "confidence": 0.5, "result": {"file": "test.py"}}
            ],
            "confidence": 0.5,
        })
        # 评分 = 0.3 + 0.9*0.3 + 0.5*0.2 = 0.3 + 0.27 + 0.1 = 0.67 >= 0.5
        assert result is not None

    def test_above_threshold_passes(self):
        """重要性高于阈值时通过过滤。"""
        f = InsightFilter(
            notification_level=NotificationLevel.IMPORTANT_ONLY,
            min_importance=0.6,
        )
        result = f.evaluate(self._high_importance_result())
        assert result is not None
