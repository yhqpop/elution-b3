"""工具输出管理模块测试

测试覆盖:
1. BudgetConfig 默认值与 resolve_threshold 各种场景
2. budget_for_context_window 缩放逻辑 (大/小模型)
3. generate_preview 按行截断
4. truncate_result 超过/未超阈值
5. enforce_turn_budget 聚合检查
6. 持久化文件创建与读取
7. 边界情况: 空内容、超大内容、多轮消息
"""

import os
import sys
import tempfile
import shutil

# 确保项目 src 在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from tools.budget_config import (
    PINNED_THRESHOLDS,
    DEFAULT_RESULT_SIZE_CHARS,
    DEFAULT_TURN_BUDGET_CHARS,
    DEFAULT_PREVIEW_SIZE_CHARS,
    DEFAULT_BUDGET,
    _CHARS_PER_TOKEN,
    _PER_RESULT_WINDOW_FRACTION,
    _PER_TURN_WINDOW_FRACTION,
    _MIN_RESULT_SIZE_CHARS,
    _MIN_TURN_BUDGET_CHARS,
    BudgetConfig,
    budget_for_context_window,
)
from tools.output_limits import (
    PERSISTED_OUTPUT_TAG,
    PERSISTED_OUTPUT_CLOSING_TAG,
    _BUDGET_TOOL_NAME,
    generate_preview,
    truncate_result,
    enforce_turn_budget,
)


# ============================
# 1. BudgetConfig 默认值测试
# ============================

class TestBudgetConfigDefaults:
    """测试 BudgetConfig 默认值和常量。"""

    def test_default_result_size_value(self):
        """默认结果大小应为 100,000 字符。"""
        assert DEFAULT_RESULT_SIZE_CHARS == 100_000

    def test_default_turn_budget_value(self):
        """默认轮预算应为 200,000 字符。"""
        assert DEFAULT_TURN_BUDGET_CHARS == 200_000

    def test_default_preview_size_value(self):
        """默认预览大小应为 1,500 字符。"""
        assert DEFAULT_PREVIEW_SIZE_CHARS == 1_500

    def test_default_budget_result_size(self):
        """DEFAULT_BUDGET 的 default_result_size 应为默认值。"""
        assert DEFAULT_BUDGET.default_result_size == DEFAULT_RESULT_SIZE_CHARS

    def test_default_budget_turn_budget(self):
        """DEFAULT_BUDGET 的 turn_budget 应为默认值。"""
        assert DEFAULT_BUDGET.turn_budget == DEFAULT_TURN_BUDGET_CHARS

    def test_default_budget_preview_size(self):
        """DEFAULT_BUDGET 的 preview_size 应为默认值。"""
        assert DEFAULT_BUDGET.preview_size == DEFAULT_PREVIEW_SIZE_CHARS

    def test_default_budget_tool_overrides_empty(self):
        """DEFAULT_BUDGET 的 tool_overrides 应为空字典。"""
        assert DEFAULT_BUDGET.tool_overrides == {}

    def test_budget_config_is_frozen(self):
        """BudgetConfig 应为不可变 (frozen)。"""
        with pytest.raises(Exception):  # FrozenInstanceError
            DEFAULT_BUDGET.default_result_size = 999

    def test_pinned_thresholds_has_read_file(self):
        """PINNED_THRESHOLDS 应包含 read_file。"""
        assert "read_file" in PINNED_THRESHOLDS

    def test_pinned_read_file_is_infinity(self):
        """read_file 的固定阈值应为无穷大。"""
        assert PINNED_THRESHOLDS["read_file"] == float("inf")

    def test_budget_config_custom_values(self):
        """自定义 BudgetConfig 应接受自定义值。"""
        config = BudgetConfig(
            default_result_size=50_000,
            turn_budget=100_000,
            preview_size=500,
            tool_overrides={"search": 25_000},
        )
        assert config.default_result_size == 50_000
        assert config.turn_budget == 100_000
        assert config.preview_size == 500
        assert config.tool_overrides == {"search": 25_000}

    def test_budget_config_default_factory_overrides(self):
        """tool_overrides 默认工厂应返回空字典。"""
        config = BudgetConfig()
        assert config.tool_overrides == {}


# ============================
# 2. resolve_threshold 测试
# ============================

class TestResolveThreshold:
    """测试 resolve_threshold 方法的优先级逻辑。"""

    def test_pinned_tool_returns_infinity(self):
        """固定阈值工具 (read_file) 应返回 inf。"""
        assert DEFAULT_BUDGET.resolve_threshold("read_file") == float("inf")

    def test_unknown_tool_returns_default(self):
        """未知工具应返回默认阈值。"""
        assert DEFAULT_BUDGET.resolve_threshold("unknown_tool") == DEFAULT_RESULT_SIZE_CHARS

    def test_override_takes_precedence_over_default(self):
        """tool_overrides 应覆盖默认值。"""
        config = BudgetConfig(tool_overrides={"search": 50_000})
        assert config.resolve_threshold("search") == 50_000

    def test_pinned_takes_precedence_over_override(self):
        """固定阈值优先级高于 tool_overrides。"""
        config = BudgetConfig(tool_overrides={"read_file": 500})
        assert config.resolve_threshold("read_file") == float("inf")

    def test_custom_default_used_for_unknown(self):
        """自定义 default_result_size 应用于未知工具。"""
        config = BudgetConfig(default_result_size=30_000)
        assert config.resolve_threshold("unknown") == 30_000

    def test_multiple_overrides(self):
        """多个覆盖应各自独立生效。"""
        config = BudgetConfig(tool_overrides={"a": 10_000, "b": 20_000})
        assert config.resolve_threshold("a") == 10_000
        assert config.resolve_threshold("b") == 20_000

    def test_override_with_zero(self):
        """覆盖值可以为 0 (强制截断)。"""
        config = BudgetConfig(tool_overrides={"tiny": 0})
        assert config.resolve_threshold("tiny") == 0

    def test_override_with_large_value(self):
        """覆盖值可以大于默认值。"""
        config = BudgetConfig(tool_overrides={"big": 500_000})
        assert config.resolve_threshold("big") == 500_000

    def test_pinned_not_in_overrides(self):
        """PINNED_THRESHOLDS 中的工具不会受 overrides 影响。"""
        config = BudgetConfig(
            default_result_size=10_000,
            tool_overrides={"read_file": 1},
        )
        # read_file 仍应返回 inf
        assert config.resolve_threshold("read_file") == float("inf")
        # 其他工具应使用自定义 default
        assert config.resolve_threshold("other") == 10_000


# ============================
# 3. budget_for_context_window 测试
# ============================

class TestBudgetForContextWindow:
    """测试根据上下文窗口缩放预算。"""

    def test_none_context_returns_default(self):
        """None 上下文长度应返回默认配置。"""
        config = budget_for_context_window(None)
        assert config.default_result_size == DEFAULT_RESULT_SIZE_CHARS
        assert config.turn_budget == DEFAULT_TURN_BUDGET_CHARS

    def test_zero_context_returns_default(self):
        """0 上下文长度应返回默认配置。"""
        config = budget_for_context_window(0)
        assert config.default_result_size == DEFAULT_RESULT_SIZE_CHARS
        assert config.turn_budget == DEFAULT_TURN_BUDGET_CHARS

    def test_negative_context_returns_default(self):
        """负数上下文长度应返回默认配置。"""
        config = budget_for_context_window(-100)
        assert config.default_result_size == DEFAULT_RESULT_SIZE_CHARS
        assert config.turn_budget == DEFAULT_TURN_BUDGET_CHARS

    def test_large_model_keeps_defaults(self):
        """大模型 (200K+) 应保持默认值。"""
        config = budget_for_context_window(200_000)
        # 200K * 4 * 0.15 = 120K > 100K, 所以钳制到默认
        assert config.default_result_size == DEFAULT_RESULT_SIZE_CHARS
        assert config.turn_budget == DEFAULT_TURN_BUDGET_CHARS

    def test_very_large_model_keeps_defaults(self):
        """极大模型 (1M) 应保持默认值。"""
        config = budget_for_context_window(1_000_000)
        assert config.default_result_size == DEFAULT_RESULT_SIZE_CHARS
        assert config.turn_budget == DEFAULT_TURN_BUDGET_CHARS

    def test_small_model_scales_down(self):
        """小模型 (16K) 应缩放预算。"""
        config = budget_for_context_window(16_000)
        # 16K * 4 = 64K 字符窗口
        # per_result = 64K * 0.15 = 9600, 钳制到 min 8000
        expected_result = max(_MIN_RESULT_SIZE_CHARS, int(64000 * _PER_RESULT_WINDOW_FRACTION))
        expected_turn = max(_MIN_TURN_BUDGET_CHARS, int(64000 * _PER_TURN_WINDOW_FRACTION))
        assert config.default_result_size == expected_result
        assert config.turn_budget == expected_turn

    def test_medium_model_partial_scale(self):
        """中等模型 (65K) 应部分缩放。"""
        config = budget_for_context_window(65_000)
        # 65K * 4 = 260K
        # per_result = 260K * 0.15 = 39000 < 100K (上限), > 8000 (下限)
        expected_result = int(260_000 * _PER_RESULT_WINDOW_FRACTION)
        expected_turn = int(260_000 * _PER_TURN_WINDOW_FRACTION)
        assert config.default_result_size == expected_result
        assert config.turn_budget == expected_turn

    def test_tiny_model_hits_floor(self):
        """极小模型 (4K) 应触低下限。"""
        config = budget_for_context_window(4_000)
        # 4K * 4 = 16K, per_result = 16K * 0.15 = 2400 < 8000 (下限)
        # per_turn = 16K * 0.30 = 4800 < 16000 (下限)
        assert config.default_result_size == _MIN_RESULT_SIZE_CHARS
        assert config.turn_budget == _MIN_TURN_BUDGET_CHARS

    def test_preview_size_unchanged(self):
        """预览大小不应随窗口缩放。"""
        config = budget_for_context_window(16_000)
        assert config.preview_size == DEFAULT_PREVIEW_SIZE_CHARS

    def test_tool_overrides_preserved(self):
        """缩放后的配置应不含 tool_overrides (新建实例)。"""
        config = budget_for_context_window(32_000)
        assert config.tool_overrides == {}

    def test_chars_per_token_constant(self):
        """_CHARS_PER_TOKEN 常量应为 4。"""
        assert _CHARS_PER_TOKEN == 4

    def test_fractions_constant(self):
        """比例常量应正确。"""
        assert _PER_RESULT_WINDOW_FRACTION == 0.15
        assert _PER_TURN_WINDOW_FRACTION == 0.30

    def test_min_constants(self):
        """下限常量应正确。"""
        assert _MIN_RESULT_SIZE_CHARS == 8_000
        assert _MIN_TURN_BUDGET_CHARS == 16_000


# ============================
# 4. generate_preview 测试
# ============================

class TestGeneratePreview:
    """测试 generate_preview 按行截断逻辑。"""

    def test_empty_content(self):
        """空内容应返回空字符串和 has_more=False。"""
        preview, has_more = generate_preview("")
        assert preview == ""
        assert has_more is False

    def test_content_within_limit(self):
        """内容在限制内应完整返回。"""
        content = "hello world"
        preview, has_more = generate_preview(content, max_chars=100)
        assert preview == content
        assert has_more is False

    def test_content_exactly_at_limit(self):
        """内容等于限制应完整返回。"""
        content = "a" * 100
        preview, has_more = generate_preview(content, max_chars=100)
        assert preview == content
        assert has_more is False

    def test_content_over_limit_no_newline(self):
        """超过限制且无换行符时直接截断。"""
        content = "a" * 200
        preview, has_more = generate_preview(content, max_chars=100)
        assert len(preview) == 100
        assert has_more is True
        assert preview == "a" * 100

    def test_content_over_limit_with_newline(self):
        """超过限制且有换行符时截断到行尾。"""
        content = "line1\nline2\nline3\nline4\n" + "x" * 200
        preview, has_more = generate_preview(content, max_chars=20)
        assert has_more is True
        # 应在最后一个换行符处截断
        assert preview.endswith("\n")

    def test_newline_near_start(self):
        """换行符太靠近开头时直接截断到 max_chars。"""
        content = "\n" + "a" * 200
        preview, has_more = generate_preview(content, max_chars=100)
        # last_nl=0, max_chars//2=50, 0 < 50, 所以不截断到行
        assert len(preview) == 100
        assert has_more is True

    def test_newline_at_half_way(self):
        """换行符在 max_chars/2 边界时的行为。"""
        # last_nl > max_chars // 2 才截断到行
        content = "a" * 50 + "\n" + "b" * 100
        preview, has_more = generate_preview(content, max_chars=100)
        # last_nl=50, max_chars//2=50, 50 > 50 为 False
        assert len(preview) == 100
        assert has_more is True

    def test_multiline_truncation(self):
        """多行内容应在行边界截断。"""
        lines = [f"line {i}" for i in range(100)]
        content = "\n".join(lines)
        preview, has_more = generate_preview(content, max_chars=50)
        assert has_more is True
        assert preview.endswith("\n") or len(preview) == 50

    def test_single_line_over_limit(self):
        """单行内容超过限制。"""
        content = "x" * 3000
        preview, has_more = generate_preview(content, max_chars=1500)
        assert len(preview) == 1500
        assert has_more is True

    def test_unicode_content(self):
        """Unicode 内容应正确处理。"""
        content = "你好世界\n第二行\n第三行" * 100
        preview, has_more = generate_preview(content, max_chars=30)
        assert has_more is True
        assert isinstance(preview, str)


# ============================
# 5. truncate_result 测试
# ============================

class TestTruncateResult:
    """测试 truncate_result 截断和持久化逻辑。"""

    def test_small_content_unchanged(self):
        """小内容不应被截断。"""
        content = "short content"
        result = truncate_result(content, "test_tool", DEFAULT_BUDGET)
        assert result == content

    def test_content_at_threshold(self):
        """等于阈值的内容不应被截断。"""
        config = BudgetConfig(default_result_size=10)
        content = "0123456789"  # 正好 10 字符
        result = truncate_result(content, "test_tool", config)
        assert result == content

    def test_content_over_threshold_persists(self):
        """超过阈值的内容应被持久化。"""
        config = BudgetConfig(default_result_size=10, preview_size=5)
        content = "0123456789" + "x" * 100  # 超过 10 字符
        result = truncate_result(content, "test_tool", config)
        assert PERSISTED_OUTPUT_TAG in result
        assert PERSISTED_OUTPUT_CLOSING_TAG in result

    def test_pinned_tool_never_truncated(self):
        """固定阈值工具 (read_file) 永不截断。"""
        content = "x" * 200_000  # 超大内容
        result = truncate_result(content, "read_file", DEFAULT_BUDGET)
        assert result == content

    def test_override_threshold_used(self):
        """自定义阈值覆盖应生效。"""
        config = BudgetConfig(tool_overrides={"my_tool": 50})
        content = "x" * 100
        result = truncate_result(content, "my_tool", config)
        assert PERSISTED_OUTPUT_TAG in result

    def test_explicit_threshold_override(self):
        """显式 threshold 参数应覆盖 config。"""
        content = "x" * 200
        # threshold=1000 表示 200 < 1000, 不截断
        result = truncate_result(content, "any_tool", DEFAULT_BUDGET, threshold=1000)
        assert result == content

    def test_threshold_zero_forces_truncation(self):
        """threshold=0 强制截断 (只要有内容)。"""
        content = "non-empty"
        result = truncate_result(content, "any_tool", DEFAULT_BUDGET, threshold=0)
        assert PERSISTED_OUTPUT_TAG in result

    def test_persisted_message_contains_preview(self):
        """持久化消息应包含预览。"""
        config = BudgetConfig(default_result_size=10, preview_size=20)
        content = "preview_text_here" + "x" * 100
        result = truncate_result(content, "test_tool", config)
        assert "preview_text_here" in result

    def test_persisted_message_contains_file_path(self):
        """持久化消息应包含文件路径。"""
        config = BudgetConfig(default_result_size=10)
        content = "x" * 100
        result = truncate_result(content, "test_tool", config)
        assert "完整输出已保存至:" in result

    def test_persisted_message_contains_size(self):
        """持久化消息应包含原始大小。"""
        config = BudgetConfig(default_result_size=10)
        content = "x" * 200
        result = truncate_result(content, "test_tool", config)
        assert "200" in result

    def test_tool_use_id_in_filename(self):
        """tool_use_id 应出现在文件路径中。"""
        config = BudgetConfig(default_result_size=10)
        content = "x" * 100
        result = truncate_result(content, "test_tool", config, tool_use_id="abc123")
        assert "abc123" in result

    def test_custom_config_preview_size(self):
        """自定义 preview_size 应影响预览大小。"""
        config = BudgetConfig(default_result_size=10, preview_size=100)
        content = "x" * 500
        result = truncate_result(content, "test_tool", config)
        assert PERSISTED_OUTPUT_TAG in result


# ============================
# 6. 持久化文件测试
# ============================

class TestPersistenceFile:
    """测试持久化文件的创建与读取。"""

    def test_persisted_file_exists(self):
        """持久化后文件应存在。"""
        config = BudgetConfig(default_result_size=10)
        content = "x" * 200
        result = truncate_result(content, "test_tool", config, tool_use_id="persist_test")
        # 从消息中提取文件路径
        lines = result.split("\n")
        file_path_line = next((l for l in lines if "完整输出已保存至:" in l), None)
        assert file_path_line is not None
        file_path = file_path_line.replace("完整输出已保存至: ", "").strip()
        assert os.path.exists(file_path)

    def test_persisted_file_content_matches(self):
        """持久化文件内容应与原始内容一致。"""
        config = BudgetConfig(default_result_size=10)
        original = "原始测试内容\n第二行\n第三行" + "x" * 100
        result = truncate_result(original, "test_tool", config, tool_use_id="content_match")
        lines = result.split("\n")
        file_path_line = next((l for l in lines if "完整输出已保存至:" in l), None)
        file_path = file_path_line.replace("完整输出已保存至: ", "").strip()
        with open(file_path, "r", encoding="utf-8") as f:
            saved = f.read()
        assert saved == original

    def test_persisted_file_path_is_absolute(self):
        """文件路径应为绝对路径。"""
        config = BudgetConfig(default_result_size=10)
        result = truncate_result("x" * 100, "test_tool", config, tool_use_id="abs_path")
        lines = result.split("\n")
        file_path_line = next((l for l in lines if "完整输出已保存至:" in l), None)
        file_path = file_path_line.replace("完整输出已保存至: ", "").strip()
        assert os.path.isabs(file_path)

    def test_multiple_persistence_creates_different_files(self):
        """多次持久化应创建不同文件。"""
        config = BudgetConfig(default_result_size=10)
        result1 = truncate_result("x" * 100, "t", config, tool_use_id="file1")
        result2 = truncate_result("y" * 100, "t", config, tool_use_id="file2")
        path1 = self._extract_path(result1)
        path2 = self._extract_path(result2)
        assert path1 != path2
        assert os.path.exists(path1)
        assert os.path.exists(path2)

    def test_unicode_content_persistence(self):
        """Unicode 内容应正确持久化。"""
        config = BudgetConfig(default_result_size=10)
        content = "你好世界🎉\n第二行中文" + "x" * 100
        result = truncate_result(content, "test_tool", config, tool_use_id="unicode")
        file_path = self._extract_path(result)
        with open(file_path, "r", encoding="utf-8") as f:
            saved = f.read()
        assert saved == content

    def _extract_path(self, result: str) -> str:
        """从持久化消息中提取文件路径。"""
        lines = result.split("\n")
        file_path_line = next((l for l in lines if "完整输出已保存至:" in l), None)
        if file_path_line:
            return file_path_line.replace("完整输出已保存至: ", "").strip()
        return ""


# ============================
# 7. enforce_turn_budget 测试
# ============================

class TestEnforceTurnBudget:
    """测试 enforce_turn_budget 聚合预算检查。"""

    def test_empty_messages(self):
        """空消息列表应直接返回。"""
        result = enforce_turn_budget([], DEFAULT_BUDGET)
        assert result == []

    def test_under_budget_unchanged(self):
        """未超预算的消息应保持不变。"""
        messages = [{"content": "short1"}, {"content": "short2"}]
        result = enforce_turn_budget(messages, DEFAULT_BUDGET)
        assert result[0]["content"] == "short1"
        assert result[1]["content"] == "short2"

    def test_over_budget_persists_largest(self):
        """超预算时应持久化最大的消息。"""
        config = BudgetConfig(turn_budget=50)
        messages = [
            {"content": "a" * 30, "tool_call_id": "msg1"},
            {"content": "b" * 40, "tool_call_id": "msg2"},
        ]
        result = enforce_turn_budget(messages, config)
        # 最大的 (40 字符) 应被持久化
        assert PERSISTED_OUTPUT_TAG in result[1]["content"]

    def test_in_place_modification(self):
        """应原地修改列表。"""
        config = BudgetConfig(turn_budget=10)
        messages = [
            {"content": "x" * 50, "tool_call_id": "m1"},
            {"content": "y" * 50, "tool_call_id": "m2"},
        ]
        result = enforce_turn_budget(messages, config)
        assert result is messages

    def test_already_persisted_skipped(self):
        """已持久化的消息应被跳过。"""
        config = BudgetConfig(turn_budget=10)
        messages = [
            {"content": PERSISTED_OUTPUT_TAG + "already persisted" + PERSISTED_OUTPUT_CLOSING_TAG, "tool_call_id": "m1"},
            {"content": "x" * 100, "tool_call_id": "m2"},
        ]
        result = enforce_turn_budget(messages, config)
        # 第二条应被持久化, 第一条不变
        assert result[0]["content"] == messages[0]["content"]
        assert PERSISTED_OUTPUT_TAG in result[1]["content"]

    def test_multiple_persist_until_under_budget(self):
        """应持续持久化直到总大小回到预算内。"""
        config = BudgetConfig(turn_budget=20)
        messages = [
            {"content": "a" * 30, "tool_call_id": "m1"},
            {"content": "b" * 30, "tool_call_id": "m2"},
            {"content": "c" * 30, "tool_call_id": "m3"},
        ]
        result = enforce_turn_budget(messages, config)
        # 至少有一个被持久化
        persisted_count = sum(1 for m in result if PERSISTED_OUTPUT_TAG in m["content"])
        assert persisted_count >= 1

    def test_tool_call_id_preserved(self):
        """tool_call_id 应在消息中保留。"""
        config = BudgetConfig(turn_budget=10)
        messages = [
            {"content": "x" * 100, "tool_call_id": "unique_id"},
        ]
        result = enforce_turn_budget(messages, config)
        assert result[0]["tool_call_id"] == "unique_id"

    def test_no_tool_call_id_uses_fallback(self):
        """无 tool_call_id 时使用 fallback。"""
        config = BudgetConfig(turn_budget=10)
        messages = [
            {"content": "x" * 100},
        ]
        result = enforce_turn_budget(messages, config)
        # 应生成 budget_0 作为 fallback ID
        assert PERSISTED_OUTPUT_TAG in result[0]["content"]

    def test_exactly_at_budget(self):
        """恰好等于预算时应不截断。"""
        config = BudgetConfig(turn_budget=20)
        messages = [
            {"content": "x" * 10, "tool_call_id": "m1"},
            {"content": "y" * 10, "tool_call_id": "m2"},
        ]
        result = enforce_turn_budget(messages, config)
        assert result[0]["content"] == "x" * 10
        assert result[1]["content"] == "y" * 10

    def test_single_message_under_budget(self):
        """单条消息未超预算应不变。"""
        config = BudgetConfig(turn_budget=100)
        messages = [{"content": "short", "tool_call_id": "m1"}]
        result = enforce_turn_budget(messages, config)
        assert result[0]["content"] == "short"

    def test_budget_enforcement_tool_name_not_pinned(self):
        """_BUDGET_TOOL_NAME 不应在 PINNED_THRESHOLDS 中。"""
        assert _BUDGET_TOOL_NAME not in PINNED_THRESHOLDS


# ============================
# 8. 边界情况测试
# ============================

class TestEdgeCases:
    """测试各种边界情况。"""

    def test_empty_content_truncate(self):
        """空内容截断应返回空字符串。"""
        config = BudgetConfig(default_result_size=10)
        result = truncate_result("", "test_tool", config)
        assert result == ""

    def test_empty_content_preview(self):
        """空内容预览应返回空字符串。"""
        preview, has_more = generate_preview("")
        assert preview == ""
        assert has_more is False

    def test_very_large_content(self):
        """超大内容 (1MB) 应正确持久化。"""
        config = BudgetConfig(default_result_size=100, preview_size=500)
        content = "x" * (1_000_000)
        result = truncate_result(content, "test_tool", config)
        assert PERSISTED_OUTPUT_TAG in result
        # 消息本身不应过大
        assert len(result) < 5000

    def test_newlines_only_content(self):
        """只有换行符的内容。"""
        content = "\n" * 1000
        preview, has_more = generate_preview(content, max_chars=100)
        assert has_more is True
        assert preview == "\n" * 100

    def test_single_character(self):
        """单个字符内容。"""
        preview, has_more = generate_preview("a", max_chars=10)
        assert preview == "a"
        assert has_more is False

    def test_special_characters(self):
        """特殊字符内容。"""
        content = "\t\n\r\x00\x01" * 100
        result = truncate_result(content, "test_tool", BudgetConfig(default_result_size=10))
        assert PERSISTED_OUTPUT_TAG in result

    def test_multiline_enforce_turn_budget(self):
        """多条消息的 enforce_turn_budget。"""
        config = BudgetConfig(turn_budget=50)
        messages = [
            {"content": f"msg{i}" + "x" * 20, "tool_call_id": f"id_{i}"}
            for i in range(5)
        ]
        result = enforce_turn_budget(messages, config)
        # 总大小 > 50, 应有持久化
        persisted_count = sum(1 for m in result if PERSISTED_OUTPUT_TAG in m["content"])
        assert persisted_count >= 1

    def test_truncate_result_empty_tool_name(self):
        """空工具名应正常工作。"""
        config = BudgetConfig(default_result_size=10)
        result = truncate_result("x" * 100, "", config)
        assert PERSISTED_OUTPUT_TAG in result

    def test_budget_config_copy_not_shared(self):
        """不同 BudgetConfig 实例的 overrides 不共享。"""
        c1 = BudgetConfig(tool_overrides={"a": 100})
        c2 = BudgetConfig()
        assert "a" not in c2.tool_overrides

    def test_persisted_message_format(self):
        """持久化消息应包含所有必要部分。"""
        config = BudgetConfig(default_result_size=10, preview_size=10)
        content = "preview" + "x" * 200
        result = truncate_result(content, "test", config)
        assert PERSISTED_OUTPUT_TAG in result
        assert PERSISTED_OUTPUT_CLOSING_TAG in result
        assert "完整输出已保存至:" in result
        assert "预览" in result
        assert "read_file" in result  # 使用提示

    def test_enforce_no_content_key(self):
        """消息无 content 键时不应崩溃。"""
        config = BudgetConfig(turn_budget=10)
        messages = [{}]
        result = enforce_turn_budget(messages, config)
        assert result[0] == {}

    def test_enforce_empty_content_messages(self):
        """全空内容的消息不应触发持久化。"""
        config = BudgetConfig(turn_budget=100)
        messages = [
            {"content": "", "tool_call_id": "m1"},
            {"content": "", "tool_call_id": "m2"},
        ]
        result = enforce_turn_budget(messages, config)
        assert all(PERSISTED_OUTPUT_TAG not in m["content"] for m in result)

    def test_truncate_threshold_inf_explicit(self):
        """显式 threshold=inf 不应截断。"""
        content = "x" * 1_000_000
        result = truncate_result(content, "test", threshold=float("inf"))
        assert result == content
