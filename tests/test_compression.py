"""
Elution 对话压缩模块测试套件

覆盖:
- CompressionConfig 默认值与自定义构建
- CompressionStats 字段验证
- estimate_tokens 估算精度
- should_compress 阈值判断
- compress 头尾保护逻辑
- compress 中间消息压缩
- compress 摘要生成
- compress 返回 CompressionStats 正确性
- compress_tool_results 工具结果裁剪
- compress_system_message 系统消息压缩
- deterministic_summarizer 确定性摘要
- 边界情况
"""

import asyncio
import json
import re

import pytest

from src.core.compression import (
    CompressionConfig,
    CompressionStats,
    Compressor,
    compress_system_message,
    compress_tool_results,
    deterministic_summarizer,
)


# ============================================================================
# 1. CompressionConfig 默认值与自定义构建 (8 测试)
# ============================================================================

class TestCompressionConfigDefaults:
    """CompressionConfig 默认值与自定义构建"""

    def test_default_config_enabled(self):
        """测试默认配置 enabled=True"""
        config = CompressionConfig()
        assert config.enabled is True

    def test_default_config_threshold(self):
        """测试默认配置 threshold=0.5"""
        config = CompressionConfig()
        assert config.threshold == 0.5

    def test_default_config_target_ratio(self):
        """测试默认配置 target_ratio=0.2"""
        config = CompressionConfig()
        assert config.target_ratio == 0.2

    def test_default_config_protect_first_n(self):
        """测试默认配置 protect_first_n=3"""
        config = CompressionConfig()
        assert config.protect_first_n == 3

    def test_default_config_protect_last_n(self):
        """测试默认配置 protect_last_n=20"""
        config = CompressionConfig()
        assert config.protect_last_n == 20

    def test_default_config_max_history_tokens(self):
        """测试默认配置 max_history_tokens=131072"""
        config = CompressionConfig()
        assert config.max_history_tokens == 131072

    def test_custom_config_all_fields(self):
        """测试自定义配置所有字段"""
        config = CompressionConfig(
            enabled=False,
            threshold=0.8,
            target_ratio=0.1,
            protect_first_n=5,
            protect_last_n=10,
            max_history_tokens=8192,
        )
        assert config.enabled is False
        assert config.threshold == 0.8
        assert config.target_ratio == 0.1
        assert config.protect_first_n == 5
        assert config.protect_last_n == 10
        assert config.max_history_tokens == 8192

    def test_config_validation_invalid_threshold(self):
        """测试配置校验: threshold 超出范围"""
        with pytest.raises(ValueError, match="threshold 必须在 0-1 之间"):
            CompressionConfig(threshold=1.5)
        with pytest.raises(ValueError, match="threshold 必须在 0-1 之间"):
            CompressionConfig(threshold=-0.1)

    def test_config_validation_invalid_target_ratio(self):
        """测试配置校验: target_ratio 超出范围"""
        with pytest.raises(ValueError, match="target_ratio 必须在 0-1 之间"):
            CompressionConfig(target_ratio=2.0)
        with pytest.raises(ValueError, match="target_ratio 必须在 0-1 之间"):
            CompressionConfig(target_ratio=-0.5)

    def test_config_validation_negative_protect_first_n(self):
        """测试配置校验: protect_first_n 不能为负"""
        with pytest.raises(ValueError, match="protect_first_n 不能为负数"):
            CompressionConfig(protect_first_n=-1)

    def test_config_validation_negative_protect_last_n(self):
        """测试配置校验: protect_last_n 不能为负"""
        with pytest.raises(ValueError, match="protect_last_n 不能为负数"):
            CompressionConfig(protect_last_n=-5)

    def test_config_validation_zero_max_history_tokens(self):
        """测试配置校验: max_history_tokens 必须为正数"""
        with pytest.raises(ValueError, match="max_history_tokens 必须为正数"):
            CompressionConfig(max_history_tokens=0)
        with pytest.raises(ValueError, match="max_history_tokens 必须为正数"):
            CompressionConfig(max_history_tokens=-100)


# ============================================================================
# 2. CompressionStats 字段验证 (4 测试)
# ============================================================================

class TestCompressionStats:
    """CompressionStats 字段验证"""

    def test_default_stats(self):
        """测试默认统计信息全为零"""
        stats = CompressionStats()
        assert stats.original_tokens == 0
        assert stats.compressed_tokens == 0
        assert stats.savings_pct == 0.0
        assert stats.messages_removed == 0
        assert stats.messages_compressed == 0

    def test_stats_auto_calculate_savings(self):
        """测试自动计算节省百分比"""
        stats = CompressionStats(
            original_tokens=1000,
            compressed_tokens=600,
        )
        # (1 - 600/1000) * 100 = 40.0
        assert stats.savings_pct == 40.0

    def test_stats_zero_original_tokens(self):
        """测试原始 token 为零时 savings_pct 保持为零"""
        stats = CompressionStats(
            original_tokens=0,
            compressed_tokens=0,
        )
        assert stats.savings_pct == 0.0

    def test_stats_custom_savings_pct_overwritten(self):
        """测试传入的 savings_pct 会被 __post_init__ 覆盖"""
        stats = CompressionStats(
            original_tokens=1000,
            compressed_tokens=500,
            savings_pct=99.0,  # 传入的值会被覆盖
        )
        assert stats.savings_pct == 50.0


# ============================================================================
# 3. estimate_tokens 估算精度 (6 测试)
# ============================================================================

class TestEstimateTokens:
    """estimate_tokens 估算精度"""

    def test_empty_messages(self):
        """测试空消息列表返回 0"""
        compressor = Compressor()
        assert compressor.estimate_tokens([]) == 0

    def test_single_message_tokens(self):
        """测试单条消息 token 估算: chars // 4"""
        compressor = Compressor()
        # 80 字符 -> 20 tokens
        content = "A" * 80
        msgs = [{"role": "user", "content": content}]
        assert compressor.estimate_tokens(msgs) == 20

    def test_multiple_messages_tokens(self):
        """测试多条消息 token 累加"""
        compressor = Compressor()
        msgs = [
            {"role": "user", "content": "A" * 100},  # 25 tokens
            {"role": "assistant", "content": "B" * 200},  # 50 tokens
        ]
        assert compressor.estimate_tokens(msgs) == 75

    def test_list_content_parts(self):
        """测试列表类型内容的 token 估算"""
        compressor = Compressor()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"text": "A" * 40},  # 10 tokens
                    {"text": "B" * 40},  # 10 tokens
                ],
            }
        ]
        assert compressor.estimate_tokens(msgs) == 20

    def test_list_content_with_content_key(self):
        """测试列表内容中使用 content 键的部分"""
        compressor = Compressor()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"content": "X" * 40},  # 10 tokens
                ],
            }
        ]
        assert compressor.estimate_tokens(msgs) == 10

    def test_non_string_content(self):
        """测试非字符串内容被 str() 转换后估算"""
        compressor = Compressor()
        msgs = [{"role": "user", "content": 123}]
        # str(123) = "123", 3 chars // 4 = 0
        assert compressor.estimate_tokens(msgs) == 0


# ============================================================================
# 4. should_compress 阈值判断 (5 测试)
# ============================================================================

class TestShouldCompress:
    """should_compress 阈值判断"""

    def test_compress_disabled(self):
        """测试压缩禁用时始终返回 False"""
        config = CompressionConfig(enabled=False)
        compressor = Compressor(config)
        assert compressor.should_compress(99999) is False

    def test_above_threshold(self):
        """测试使用率超过阈值时返回 True"""
        config = CompressionConfig(threshold=0.5, max_history_tokens=1000)
        compressor = Compressor(config)
        assert compressor.should_compress(600) is True

    def test_below_threshold(self):
        """测试使用率低于阈值时返回 False"""
        config = CompressionConfig(threshold=0.5, max_history_tokens=1000)
        compressor = Compressor(config)
        assert compressor.should_compress(400) is False

    def test_at_exact_threshold(self):
        """测试使用率等于阈值时返回 True (>=)"""
        config = CompressionConfig(threshold=0.5, max_history_tokens=1000)
        compressor = Compressor(config)
        assert compressor.should_compress(500) is True

    def test_custom_context_length(self):
        """测试传入自定义 context_length 参数"""
        config = CompressionConfig(threshold=0.5)
        compressor = Compressor(config)
        # 传入 context_length=2000, 1200/2000 = 0.6 >= 0.5
        assert compressor.should_compress(1200, context_length=2000) is True


# ============================================================================
# 5. compress 头尾保护逻辑 (6 测试)
# ============================================================================

class TestCompressProtection:
    """compress 头尾保护逻辑"""

    def _make_messages(self, count: int) -> list[dict]:
        """生成测试消息列表"""
        return [{"role": "user", "content": "x" * 800}] * count

    def test_protected_head_preserved(self):
        """测试头部消息被保护不被压缩"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        result, _ = asyncio.run(compressor.compress(msgs))
        # 头部 2 条应该原样保留
        assert result[0]["content"] == msgs[0]["content"]
        assert result[1]["content"] == msgs[1]["content"]

    def test_protected_tail_preserved(self):
        """测试尾部消息被保护不被压缩"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        result, _ = asyncio.run(compressor.compress(msgs))
        # 尾部 2 条应该原样保留
        assert result[-1]["content"] == msgs[-1]["content"]
        assert result[-2]["content"] == msgs[-2]["content"]

    def test_summary_message_has_compressed_flag(self):
        """测试摘要消息带有 _compressed=True 标记"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        result, _ = asyncio.run(compressor.compress(msgs))
        # 第二条应该是摘要消息
        assert result[2].get("_compressed") is True

    def test_summary_message_role_is_user(self):
        """测试摘要消息角色为 user"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        result, _ = asyncio.run(compressor.compress(msgs))
        assert result[2]["role"] == "user"

    def test_compressed_message_count(self):
        """测试压缩后消息数量 = 保护头部 + 1(摘要) + 保护尾部"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=3, protect_last_n=3, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        result, _ = asyncio.run(compressor.compress(msgs))
        # 3 + 1 + 3 = 7
        assert len(result) == 7

    def test_no_compression_when_no_compressible(self):
        """测试当所有消息都被保护时返回原消息"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=5, protect_last_n=5, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(5)
        result, stats = asyncio.run(compressor.compress(msgs))
        # 5 条消息都被保护，无中间可压缩
        assert len(result) == 5
        assert stats.messages_removed == 0


# ============================================================================
# 6. compress 中间消息压缩 (5 测试)
# ============================================================================

class TestCompressMiddleMessages:
    """compress 中间消息压缩"""

    def _make_messages(self, count: int, prefix: str = "msg_") -> list[dict]:
        """生成可区分的测试消息"""
        return [{"role": "user", "content": f"{prefix}{i}: " + "x" * 800} for i in range(count)]

    def test_middle_messages_replaced_by_summary(self):
        """测试中间消息被替换为单条摘要"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(6)
        result, _ = asyncio.run(compressor.compress(msgs))
        # 1 保护头 + 1 摘要 + 1 保护尾 = 3 条
        assert len(result) == 3

    def test_original_middle_content_not_in_result(self):
        """测试原始中间消息内容不在压缩结果中"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(8, prefix="unique_")
        result, _ = asyncio.run(compressor.compress(msgs))
        # 中间消息 (index 2-5) 的内容不应出现在结果中
        middle_contents = [msgs[i]["content"] for i in range(2, 6)]
        for content in middle_contents:
            found = any(msg.get("content") == content for msg in result)
            assert found is False

    def test_compression_skipped_when_below_threshold(self):
        """测试低于阈值时跳过压缩"""
        config = CompressionConfig(
            threshold=0.9, protect_first_n=1, protect_last_n=1, max_history_tokens=100000
        )
        compressor = Compressor(config)
        msgs = self._make_messages(5)
        result, stats = asyncio.run(compressor.compress(msgs))
        assert len(result) == 5
        assert stats.savings_pct == 0.0

    def test_compression_skipped_when_disabled(self):
        """测试压缩禁用时返回原消息"""
        config = CompressionConfig(
            enabled=False, threshold=0.01, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(5)
        result, stats = asyncio.run(compressor.compress(msgs))
        assert len(result) == 5
        assert result == msgs

    def test_custom_summarizer_used(self):
        """测试自定义摘要函数被调用"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)

        async def custom_summarizer(msgs):
            return "自定义摘要结果"

        msgs = self._make_messages(6)
        result, _ = asyncio.run(compressor.compress(msgs, summarizer_fn=custom_summarizer))
        assert result[1]["content"] == "自定义摘要结果"


# ============================================================================
# 7. compress 摘要生成 (3 测试)
# ============================================================================

class TestCompressSummarization:
    """compress 摘要生成"""

    def _make_messages(self, count: int) -> list[dict]:
        return [{"role": "user", "content": "x" * 800}] * count

    def test_default_deterministic_summarizer(self):
        """测试未提供摘要函数时使用确定性摘要"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(6)
        result, _ = asyncio.run(compressor.compress(msgs))
        summary = result[1]["content"]
        assert "[上下文摘要" in summary
        assert "共 4 条消息" in summary  # 6 - 1 - 1 = 4 条中间消息

    def test_summarizer_fallback_on_exception(self):
        """测试摘要函数抛出异常时降级到确定性摘要"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)

        async def failing_summarizer(msgs):
            raise RuntimeError("模拟失败")

        msgs = self._make_messages(6)
        result, _ = asyncio.run(compressor.compress(msgs, summarizer_fn=failing_summarizer))
        assert result[1].get("_compressed") is True

    def test_empty_summarizer_result_default(self):
        """测试摘要函数返回空字符串时使用默认文本"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)

        async def empty_summarizer(msgs):
            return ""

        msgs = self._make_messages(6)
        result, _ = asyncio.run(compressor.compress(msgs, summarizer_fn=empty_summarizer))
        assert result[1]["content"] == "[上下文已压缩]"


# ============================================================================
# 8. compress 返回 CompressionStats 正确性 (3 测试)
# ============================================================================

class TestCompressStats:
    """compress 返回 CompressionStats 正确性"""

    def _make_messages(self, count: int) -> list[dict]:
        return [{"role": "user", "content": "x" * 800}] * count

    def test_stats_messages_removed_count(self):
        """测试 stats 中 messages_removed 等于被压缩的中间消息数"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        _, stats = asyncio.run(compressor.compress(msgs))
        assert stats.messages_removed == 6  # 10 - 2 - 2 = 6

    def test_stats_messages_compressed_count(self):
        """测试 stats 中 messages_compressed 等于被压缩的中间消息数"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=2, protect_last_n=2, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(10)
        _, stats = asyncio.run(compressor.compress(msgs))
        assert stats.messages_compressed == 6

    def test_stats_original_tokens_set(self):
        """测试 stats 中 original_tokens 正确设置"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = self._make_messages(6)
        _, stats = asyncio.run(compressor.compress(msgs))
        expected = compressor.estimate_tokens(msgs)
        assert stats.original_tokens == expected


# ============================================================================
# 9. compress_tool_results 工具结果裁剪 (4 测试)
# ============================================================================

class TestCompressToolResults:
    """compress_tool_results 工具结果裁剪"""

    def test_short_content_not_truncated(self):
        """测试短内容不被截断"""
        msgs = [{"role": "user", "content": "short content"}]
        result = compress_tool_results(msgs, max_result_length=2000)
        assert result[0]["content"] == "short content"
        assert "_tool_result_truncated" not in result[0]

    def test_long_content_truncated(self):
        """测试超长内容被截断"""
        long_content = "x" * 3000
        msgs = [{"role": "user", "content": long_content}]
        result = compress_tool_results(msgs, max_result_length=2000)
        assert len(result[0]["content"]) <= 2000 + 50  # 截断标记本身占空间
        assert result[0]["_tool_result_truncated"] is True
        assert "[工具输出已截断" in result[0]["content"]

    def test_tool_role_content_truncated(self):
        """测试 tool 角色长内容被截断"""
        long_content = "y" * 3000
        msgs = [{"role": "tool", "content": long_content}]
        result = compress_tool_results(msgs, max_result_length=2000)
        assert result[0]["_tool_result_truncated"] is True

    def test_list_content_parts_truncated(self):
        """测试列表类型内容中的长部分被截断"""
        long_part = "z" * 3000
        msgs = [
            {
                "role": "user",
                "content": [
                    {"text": "short"},
                    {"content": long_part},
                ],
            }
        ]
        result = compress_tool_results(msgs, max_result_length=2000)
        assert result[0]["_tool_result_truncated"] is True
        # 第一个 part 不变
        assert result[0]["content"][0]["text"] == "short"

    def test_empty_messages(self):
        """测试空消息列表"""
        assert compress_tool_results([]) == []

    def test_preserves_truncated_char_count(self):
        """测试截断标记中包含正确的省略字符数"""
        long_content = "x" * 3000
        msgs = [{"role": "user", "content": long_content}]
        result = compress_tool_results(msgs, max_result_length=2000)
        # 省略字符数 = 3000 - 2000 + 50 = 1050
        assert "省略 1050 字符" in result[0]["content"]


# ============================================================================
# 10. compress_system_message 系统消息压缩 (3 测试)
# ============================================================================

class TestCompressSystemMessage:
    """compress_system_message 系统消息压缩"""

    def test_non_system_message_unchanged(self):
        """测试非 system 角色消息不变"""
        msgs = [{"role": "user", "content": "hello"}]
        result = compress_system_message(msgs)
        assert result == msgs

    def test_system_message_with_tools_compressed(self):
        """测试包含工具描述的系统消息被压缩"""
        # 构造超过 10000 字符的系统消息
        tools = [{"name": f"tool_{i}", "description": "d" * 500} for i in range(25)]
        json_str = json.dumps(tools, ensure_ascii=False)
        system_content = f"```json\n{json_str}\n```"
        msgs = [{"role": "system", "content": system_content}]
        result = compress_system_message(msgs, max_tool_desc_length=500, max_tools_to_keep=10)
        assert result[0]["_system_compressed"] is True
        assert "共 25 个工具" in result[0]["content"]

    def test_system_message_without_tools_unchanged(self):
        """测试不包含工具描述的系统消息不变"""
        msgs = [{"role": "system", "content": "你是一个有用的助手"}]
        result = compress_system_message(msgs)
        assert result[0]["content"] == "你是一个有用的助手"

    def test_system_message_very_long_truncated(self):
        """测试超长系统消息直接截断"""
        long_content = "x" * 25000 + "\ntype: function"  # 包含工具模式
        msgs = [{"role": "system", "content": long_content}]
        result = compress_system_message(msgs)
        assert result[0]["_system_compressed"] is True
        assert "[系统提示已截断]" in result[0]["content"]

    def test_empty_messages(self):
        """测试空消息列表"""
        assert compress_system_message([]) == []


# ============================================================================
# 11. deterministic_summarizer 确定性摘要 (3 测试)
# ============================================================================

class TestDeterministicSummarizer:
    """deterministic_summarizer 确定性摘要"""

    def test_empty_messages(self):
        """测试空消息返回默认文本"""
        result = deterministic_summarizer([])
        assert result == "[上下文已压缩: 无消息]"

    def test_summarizer_includes_message_count(self):
        """测试摘要包含消息总数"""
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        result = deterministic_summarizer(msgs)
        assert "共 2 条消息" in result

    def test_summarizer_includes_role_distribution(self):
        """测试摘要包含角色分布"""
        msgs = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
        result = deterministic_summarizer(msgs)
        assert "'user': 2" in result
        assert "'assistant': 1" in result

    def test_summarizer_deterministic(self):
        """测试相同输入产生相同输出(确定性)"""
        msgs = [{"role": "user", "content": "test"}] * 10
        result1 = deterministic_summarizer(msgs)
        result2 = deterministic_summarizer(msgs)
        assert result1 == result2

    def test_summarizer_omits_middle_for_many_messages(self):
        """测试大量消息时摘要省略中间部分"""
        msgs = [{"role": "user", "content": f"msg{i}"} for i in range(20)]
        result = deterministic_summarizer(msgs)
        assert "[中间省略" in result

    def test_summarizer_long_content_snippet(self):
        """测试长内容被截断为前 200 字符"""
        long_content = "x" * 500
        msgs = [{"role": "user", "content": long_content}]
        result = deterministic_summarizer(msgs)
        assert "..." in result  # 截断标记


# ============================================================================
# 12. Edge Cases (5 测试)
# ============================================================================

class TestEdgeCases:
    """边界情况测试"""

    def test_compress_empty_messages(self):
        """测试压缩空消息列表"""
        compressor = Compressor()
        result, stats = asyncio.run(compressor.compress([]))
        assert result == []
        assert stats == CompressionStats()

    def test_compress_short_conversation(self):
        """测试短对话(所有消息都被保护)"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=3, protect_last_n=20, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = [{"role": "user", "content": "hi"}]
        result, stats = asyncio.run(compressor.compress(msgs))
        assert len(result) == 1
        assert stats.messages_removed == 0

    def test_compress_already_compressed_message(self):
        """测试已压缩过的消息再次压缩"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)
        # 构造包含 _compressed 标记的消息
        msgs = [
            {"role": "user", "content": "x" * 800},
            {"role": "user", "content": "[上下文已压缩]", "_compressed": True},
            {"role": "user", "content": "x" * 800},
        ]
        result, stats = asyncio.run(compressor.compress(msgs))
        # 应该仍能正常工作
        assert len(result) >= 1

    def test_compress_very_long_message(self):
        """测试包含超大单条消息的对话"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = [
            {"role": "user", "content": "x" * 100000},
            {"role": "assistant", "content": "y" * 100000},
            {"role": "user", "content": "z" * 100000},
        ]
        result, stats = asyncio.run(compressor.compress(msgs))
        assert stats.messages_removed >= 1

    def test_compressor_with_none_config(self):
        """测试 Compressor(None) 使用默认配置"""
        compressor = Compressor(None)
        assert compressor.config.enabled is True
        assert compressor.config.threshold == 0.5

    def test_compress_with_explicit_tokens(self):
        """测试传入显式 current_tokens 参数"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=1, protect_last_n=1, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = [{"role": "user", "content": "x" * 800}] * 6
        # 显式传入 token 数
        result, stats = asyncio.run(compressor.compress(msgs, current_tokens=5000))
        assert stats.original_tokens == 5000

    def test_compress_all_protected_zero_compressible(self):
        """测试所有消息都在保护范围内"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=10, protect_last_n=10, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = [{"role": "user", "content": "x" * 800}] * 5
        result, stats = asyncio.run(compressor.compress(msgs))
        assert len(result) == 5
        assert stats.messages_removed == 0
        assert stats.savings_pct == 0.0

    def test_compress_protect_first_larger_than_messages(self):
        """测试 protect_first_n 大于消息总数"""
        config = CompressionConfig(
            threshold=0.01, protect_first_n=100, protect_last_n=100, max_history_tokens=100
        )
        compressor = Compressor(config)
        msgs = [{"role": "user", "content": "x" * 800}] * 3
        result, stats = asyncio.run(compressor.compress(msgs))
        assert len(result) == 3
        assert stats.messages_removed == 0

    def test_compressor_extract_content_non_dict(self):
        """测试 _extract_content 处理非字典输入"""
        assert Compressor._extract_content("hello") == "hello"
        assert Compressor._extract_content(None) == ""
        assert Compressor._extract_content(123) == "123"

    def test_compress_tool_results_non_dict_message(self):
        """测试 compress_tool_results 处理非字典消息"""
        msgs = ["not a dict", 42]
        result = compress_tool_results(msgs)
        assert result == msgs

    def test_compress_system_message_non_dict_message(self):
        """测试 compress_system_message 处理非字典消息"""
        msgs = ["not a dict"]
        result = compress_system_message(msgs)
        assert result == msgs

    def test_config_boundary_threshold_zero(self):
        """测试 threshold=0.0 时任何 token 数都触发压缩"""
        config = CompressionConfig(threshold=0.0, max_history_tokens=1000)
        compressor = Compressor(config)
        assert compressor.should_compress(0) is True

    def test_config_boundary_threshold_one(self):
        """测试 threshold=1.0 时只有满载才触发"""
        config = CompressionConfig(threshold=1.0, max_history_tokens=1000)
        compressor = Compressor(config)
        assert compressor.should_compress(999) is False
        assert compressor.should_compress(1000) is True
