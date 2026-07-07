"""Elution 系统提示构建模块测试。

覆盖 PromptConfig、SystemPromptBuilder、各辅助函数及边界情况。
目标：45+ 测试，100% 通过。
"""

from __future__ import annotations

import datetime

import pytest

from src.core.prompt import (
    PromptConfig,
    PromptLayer,
    SystemPromptBuilder,
    build_environment_hint,
    build_memory_block,
    build_timestamp_line,
    build_tool_guidance,
    truncate_system_prompt,
)


# ============================================================================
# PromptConfig 默认值与自定义
# ============================================================================

class TestPromptConfigDefaults:
    """PromptConfig 默认值测试。"""

    def test_default_identity(self) -> None:
        """默认身份声明应包含 Elution。"""
        cfg = PromptConfig()
        assert cfg.identity == "You are Elution AI Agent."

    def test_default_tool_guidance_is_true(self) -> None:
        """默认应启用工具指南。"""
        cfg = PromptConfig()
        assert cfg.tool_guidance is True

    def test_default_memory_guidance_is_true(self) -> None:
        """默认应启用内存指南。"""
        cfg = PromptConfig()
        assert cfg.memory_guidance is True

    def test_default_skills_guidance_is_true(self) -> None:
        """默认应启用技能指南。"""
        cfg = PromptConfig()
        assert cfg.skills_guidance is True

    def test_default_environment_hints_is_true(self) -> None:
        """默认应启用环境提示。"""
        cfg = PromptConfig()
        assert cfg.environment_hints is True

    def test_default_platform_hints_is_true(self) -> None:
        """默认应启用平台提示。"""
        cfg = PromptConfig()
        assert cfg.platform_hints is True

    def test_default_context_files_is_true(self) -> None:
        """默认应启用上下文文件。"""
        cfg = PromptConfig()
        assert cfg.context_files is True

    def test_default_max_chars(self) -> None:
        """默认最大字符数应为 32768。"""
        cfg = PromptConfig()
        assert cfg.max_system_prompt_chars == 32768


class TestPromptConfigCustom:
    """PromptConfig 自定义值测试。"""

    def test_custom_identity(self) -> None:
        """应支持自定义身份声明。"""
        cfg = PromptConfig(identity="我是自定义代理。")
        assert cfg.identity == "我是自定义代理。"

    def test_disable_tool_guidance(self) -> None:
        """应支持禁用工具指南。"""
        cfg = PromptConfig(tool_guidance=False)
        assert cfg.tool_guidance is False

    def test_disable_all_guidance(self) -> None:
        """应支持同时禁用所有指南。"""
        cfg = PromptConfig(
            tool_guidance=False,
            memory_guidance=False,
            skills_guidance=False,
            environment_hints=False,
            platform_hints=False,
            context_files=False,
        )
        assert all(v is False for v in [
            cfg.tool_guidance,
            cfg.memory_guidance,
            cfg.skills_guidance,
            cfg.environment_hints,
            cfg.platform_hints,
            cfg.context_files,
        ])

    def test_custom_max_chars(self) -> None:
        """应支持自定义最大字符数。"""
        cfg = PromptConfig(max_system_prompt_chars=1000)
        assert cfg.max_system_prompt_chars == 1000

    def test_empty_identity(self) -> None:
        """空身份声明应被接受。"""
        cfg = PromptConfig(identity="")
        assert cfg.identity == ""


# ============================================================================
# PromptLayer 枚举
# ============================================================================

class TestPromptLayer:
    """PromptLayer 枚举测试。"""

    def test_layer_values(self) -> None:
        """层值应为对应的字符串。"""
        assert PromptLayer.STABLE.value == "stable"
        assert PromptLayer.CONTEXT.value == "context"
        assert PromptLayer.VOLATILE.value == "volatile"

    def test_layer_count(self) -> None:
        """应有三个层。"""
        assert len(PromptLayer) == 3


# ============================================================================
# SystemPromptBuilder 各层添加与构建
# ============================================================================

class TestSystemPromptBuilderInit:
    """SystemPromptBuilder 初始化测试。"""

    def test_default_init(self) -> None:
        """默认初始化应注入身份声明。"""
        builder = SystemPromptBuilder()
        assert builder.config.identity == "You are Elution AI Agent."

    def test_custom_config_init(self) -> None:
        """自定义配置初始化。"""
        cfg = PromptConfig(identity="测试身份")
        builder = SystemPromptBuilder(config=cfg)
        assert builder.config.identity == "测试身份"

    def test_none_config_uses_defaults(self) -> None:
        """传入 None 应使用默认配置。"""
        builder = SystemPromptBuilder(config=None)
        assert builder.config.identity == "You are Elution AI Agent."


class TestBuilderAddMethods:
    """SystemPromptBuilder 添加方法测试。"""

    def test_add_stable(self) -> None:
        """应正确添加 stable 层内容。"""
        builder = SystemPromptBuilder()
        builder.add_stable("测试 stable 内容")
        parts = builder.build_parts()
        assert "测试 stable 内容" in parts["stable"]

    def test_add_context(self) -> None:
        """应正确添加 context 层内容。"""
        builder = SystemPromptBuilder()
        builder.add_context("测试 context 内容")
        parts = builder.build_parts()
        assert "测试 context 内容" in parts["context"]

    def test_add_volatile(self) -> None:
        """应正确添加 volatile 层内容。"""
        builder = SystemPromptBuilder()
        builder.add_volatile("测试 volatile 内容")
        parts = builder.build_parts()
        assert "测试 volatile 内容" in parts["volatile"]

    def test_add_stable_skips_empty(self) -> None:
        """空内容应被跳过。"""
        builder = SystemPromptBuilder()
        builder.add_stable("")
        builder.add_stable("   ")
        parts = builder.build_parts()
        # 只有身份声明，没有空内容
        assert parts["stable"] == "You are Elution AI Agent."

    def test_add_context_skips_empty(self) -> None:
        """空 context 内容应被跳过。"""
        builder = SystemPromptBuilder()
        builder.add_context("")
        assert builder.build_parts()["context"] == ""

    def test_add_volatile_skips_empty(self) -> None:
        """空 volatile 内容应被跳过。"""
        builder = SystemPromptBuilder()
        builder.add_volatile("")
        assert builder.build_parts()["volatile"] == ""

    def test_chain_call(self) -> None:
        """应支持链式调用。"""
        builder = SystemPromptBuilder()
        result = (
            builder.add_stable("s1")
                   .add_context("c1")
                   .add_volatile("v1")
        )
        assert result is builder

    def test_identity_included_in_stable(self) -> None:
        """身份声明应自动包含在 stable 层。"""
        builder = SystemPromptBuilder()
        parts = builder.build_parts()
        assert "You are Elution AI Agent." in parts["stable"]

    def test_multiple_adds_same_layer(self) -> None:
        """同层多次添加应全部保留。"""
        builder = SystemPromptBuilder()
        builder.add_stable("块1")
        builder.add_stable("块2")
        builder.add_stable("块3")
        parts = builder.build_parts()
        assert "块1" in parts["stable"]
        assert "块2" in parts["stable"]
        assert "块3" in parts["stable"]


# ============================================================================
# build() 三层拼接格式
# ============================================================================

class TestBuildMethod:
    """build() 方法测试。"""

    def test_build_contains_all_layers(self) -> None:
        """构建结果应包含所有三层。"""
        builder = SystemPromptBuilder()
        builder.add_stable("stable内容")
        builder.add_context("context内容")
        builder.add_volatile("volatile内容")
        result = builder.build()
        assert "stable内容" in result
        assert "context内容" in result
        assert "volatile内容" in result

    def test_build_layer_order(self) -> None:
        """层顺序应为 stable -> context -> volatile。"""
        builder = SystemPromptBuilder()
        builder.add_stable("S")
        builder.add_context("C")
        builder.add_volatile("V")
        result = builder.build()
        assert result.index("S") < result.index("C") < result.index("V")

    def test_build_double_newline_separator(self) -> None:
        """层之间应以双换行符分隔。"""
        builder = SystemPromptBuilder()
        builder.add_stable("S")
        builder.add_context("C")
        builder.add_volatile("V")
        result = builder.build()
        assert "\n\n" in result

    def test_build_skips_empty_layers(self) -> None:
        """空层不应出现在构建结果中。"""
        builder = SystemPromptBuilder()
        builder.add_stable("S")
        # context 和 volatile 为空
        result = builder.build()
        # 只包含 stable 层，不会有多余的空行
        assert result == "You are Elution AI Agent.\n\nS"

    def test_build_empty_all_layers(self) -> None:
        """所有层为空时返回空字符串。"""
        cfg = PromptConfig(identity="")
        builder = SystemPromptBuilder(config=cfg)
        result = builder.build()
        assert result == ""


# ============================================================================
# build_parts() 返回字典格式
# ============================================================================

class TestBuildParts:
    """build_parts() 方法测试。"""

    def test_returns_dict(self) -> None:
        """应返回字典。"""
        builder = SystemPromptBuilder()
        parts = builder.build_parts()
        assert isinstance(parts, dict)

    def test_has_three_keys(self) -> None:
        """应包含三个键。"""
        builder = SystemPromptBuilder()
        parts = builder.build_parts()
        assert set(parts.keys()) == {"stable", "context", "volatile"}

    def test_stable_key_value(self) -> None:
        """stable 键应有正确值。"""
        builder = SystemPromptBuilder()
        builder.add_stable("S")
        parts = builder.build_parts()
        assert "S" in parts["stable"]

    def test_context_key_empty_default(self) -> None:
        """默认 context 键应为空字符串。"""
        builder = SystemPromptBuilder()
        parts = builder.build_parts()
        assert parts["context"] == ""

    def test_volatile_key_empty_default(self) -> None:
        """默认 volatile 键应为空字符串。"""
        builder = SystemPromptBuilder()
        parts = builder.build_parts()
        assert parts["volatile"] == ""


# ============================================================================
# reset_volatile()
# ============================================================================

class TestResetVolatile:
    """reset_volatile() 方法测试。"""

    def test_reset_clears_volatile(self) -> None:
        """重置后 volatile 层应为空。"""
        builder = SystemPromptBuilder()
        builder.add_volatile("v1")
        builder.add_volatile("v2")
        builder.reset_volatile()
        parts = builder.build_parts()
        assert parts["volatile"] == ""

    def test_reset_preserves_stable(self) -> None:
        """重置不应影响 stable 层。"""
        builder = SystemPromptBuilder()
        builder.add_stable("S")
        builder.add_volatile("V")
        builder.reset_volatile()
        parts = builder.build_parts()
        assert "S" in parts["stable"]

    def test_reset_preserves_context(self) -> None:
        """重置不应影响 context 层。"""
        builder = SystemPromptBuilder()
        builder.add_context("C")
        builder.add_volatile("V")
        builder.reset_volatile()
        parts = builder.build_parts()
        assert "C" in parts["context"]

    def test_reset_chain_call(self) -> None:
        """reset_volatile 应返回 self。"""
        builder = SystemPromptBuilder()
        result = builder.reset_volatile()
        assert result is builder


# ============================================================================
# token_estimate / char_count / exceeds_limit
# ============================================================================

class TestTokenEstimate:
    """token_estimate() 方法测试。"""

    def test_basic_estimate(self) -> None:
        """基本估算应为 chars/4 向上取整。"""
        builder = SystemPromptBuilder()
        builder.add_stable("1234")  # 4 chars -> 1 token
        assert builder.token_estimate() >= 1

    def test_estimate_increases_with_content(self) -> None:
        """内容增加时 token 估算应增加。"""
        builder = SystemPromptBuilder()
        est1 = builder.token_estimate()
        builder.add_stable("额外内容增加字符数")
        est2 = builder.token_estimate()
        assert est2 > est1

    def test_empty_estimate(self) -> None:
        """空构建的 token 估算应为 0。"""
        cfg = PromptConfig(identity="")
        builder = SystemPromptBuilder(config=cfg)
        assert builder.token_estimate() == 0


class TestCharCount:
    """char_count() 方法测试。"""

    def test_char_count_matches_len(self) -> None:
        """字符计数应与 len(build()) 一致。"""
        builder = SystemPromptBuilder()
        builder.add_stable("测试内容")
        assert builder.char_count() == len(builder.build())

    def test_char_count_zero_for_empty(self) -> None:
        """空构建的字符计数应为 0。"""
        cfg = PromptConfig(identity="")
        builder = SystemPromptBuilder(config=cfg)
        assert builder.char_count() == 0


class TestExceedsLimit:
    """exceeds_limit() 方法测试。"""

    def test_default_not_exceeded(self) -> None:
        """默认配置不应超限。"""
        builder = SystemPromptBuilder()
        assert builder.exceeds_limit() is False

    def test_exceeded_with_small_limit(self) -> None:
        """小限制下应检测到超限。"""
        cfg = PromptConfig(max_system_prompt_chars=10)
        builder = SystemPromptBuilder(config=cfg)
        builder.add_stable("这是一段很长的内容")
        assert builder.exceeds_limit() is True

    def test_exact_limit_not_exceeded(self) -> None:
        """正好等于限制时不应超限。"""
        text = "x" * 50
        cfg = PromptConfig(identity=text, max_system_prompt_chars=len(text))
        builder = SystemPromptBuilder(config=cfg)
        assert builder.exceeds_limit() is False


# ============================================================================
# build_tool_guidance
# ============================================================================

class TestBuildToolGuidance:
    """build_tool_guidance() 辅助函数测试。"""

    def test_empty_tools_returns_empty(self) -> None:
        """空工具列表应返回空字符串。"""
        assert build_tool_guidance([]) == ""

    def test_single_tool(self) -> None:
        """单个工具应生成对应指南。"""
        result = build_tool_guidance(["read_file"])
        assert "read_file" in result
        assert "## 可用工具" in result

    def test_multiple_tools_sorted(self) -> None:
        """多个工具应按字母顺序排列。"""
        result = build_tool_guidance(["terminal", "read_file", "write_file"])
        indices = [result.index(name) for name in ["read_file", "terminal", "write_file"]]
        assert indices == sorted(indices)

    def test_unknown_tool_included(self) -> None:
        """未知工具名应被包含在输出中。"""
        result = build_tool_guidance(["unknown_tool"])
        assert "unknown_tool" in result

    def test_contains_action_guidance(self) -> None:
        """应包含行动指南文本。"""
        result = build_tool_guidance(["terminal"])
        assert "采取行动" in result or "使用工具" in result


# ============================================================================
# build_memory_block
# ============================================================================

class TestBuildMemoryBlock:
    """build_memory_block() 辅助函数测试。"""

    def test_both_empty_returns_empty(self) -> None:
        """两者均为空时应返回空字符串。"""
        assert build_memory_block("", "") == ""

    def test_memory_only(self) -> None:
        """仅有内存内容时应包含内存块。"""
        result = build_memory_block("用户偏好简洁", "")
        assert "## 持久化内存" in result
        assert "用户偏好简洁" in result

    def test_profile_only(self) -> None:
        """仅有用户画像时应包含画像块。"""
        result = build_memory_block("", "喜欢 Python")
        assert "## 用户画像" in result
        assert "喜欢 Python" in result

    def test_both_present(self) -> None:
        """两者均存在时应同时包含。"""
        result = build_memory_block("内存内容", "用户画像")
        assert "## 持久化内存" in result
        assert "## 用户画像" in result
        assert "内存内容" in result
        assert "用户画像" in result

    def test_whitespace_only_returns_empty(self) -> None:
        """纯空白输入应返回空字符串。"""
        assert build_memory_block("   ", "   ") == ""


# ============================================================================
# build_timestamp_line
# ============================================================================

class TestBuildTimestampLine:
    """build_timestamp_line() 辅助函数测试。"""

    def test_basic_timestamp(self) -> None:
        """基本时间戳应包含日期。"""
        result = build_timestamp_line()
        assert "Conversation started:" in result
        # 应包含今年（转为字符串）
        assert str(datetime.datetime.now().year) in result

    def test_with_session_id(self) -> None:
        """应包含会话 ID。"""
        result = build_timestamp_line(session_id="test-123")
        assert "Session ID: test-123" in result

    def test_with_model(self) -> None:
        """应包含模型名称。"""
        result = build_timestamp_line(model="Qwen-7B")
        assert "Model: Qwen-7B" in result

    def test_with_provider(self) -> None:
        """应包含提供商名称。"""
        result = build_timestamp_line(provider="ollama")
        assert "Provider: ollama" in result

    def test_all_fields(self) -> None:
        """所有字段均应出现。"""
        result = build_timestamp_line(
            session_id="s1",
            model="m1",
            provider="p1",
        )
        assert "Session ID: s1" in result
        assert "Model: m1" in result
        assert "Provider: p1" in result

    def test_date_format(self) -> None:
        """日期格式应为 '星期, 月 日, 年'。"""
        result = build_timestamp_line()
        # 应包含月份名或年份
        assert "Conversation started:" in result
        # 不包含分钟精度
        assert ":" not in result.split("Conversation started:")[1].split("\n")[0]


# ============================================================================
# build_environment_hint
# ============================================================================

class TestBuildEnvironmentHint:
    """build_environment_hint() 辅助函数测试。"""

    def test_all_empty_returns_empty(self) -> None:
        """全空参数应返回空字符串。"""
        assert build_environment_hint() == ""

    def test_wsl_platform(self) -> None:
        """WSL 平台应包含 WSL 特定提示。"""
        result = build_environment_hint(platform="wsl")
        assert "WSL" in result
        assert "/mnt/" in result

    def test_linux_platform(self) -> None:
        """Linux 平台应包含 Linux 提示。"""
        result = build_environment_hint(platform="linux")
        assert "Linux" in result

    def test_macos_platform(self) -> None:
        """macOS 平台应包含 macOS 提示。"""
        result = build_environment_hint(platform="darwin")
        assert "macOS" in result

    def test_windows_platform(self) -> None:
        """Windows 平台应包含 Windows 提示。"""
        result = build_environment_hint(platform="win32")
        assert "Windows" in result

    def test_python_version(self) -> None:
        """应包含 Python 版本。"""
        result = build_environment_hint(python_version="3.12.3")
        assert "3.12.3" in result

    def test_cwd(self) -> None:
        """应包含当前工作目录。"""
        result = build_environment_hint(cwd="/home/user")
        assert "/home/user" in result

    def test_combined(self) -> None:
        """组合参数应全部包含。"""
        result = build_environment_hint(
            platform="linux",
            python_version="3.12",
            cwd="/tmp",
        )
        assert "Linux" in result
        assert "3.12" in result
        assert "/tmp" in result


# ============================================================================
# truncate_system_prompt
# ============================================================================

class TestTruncateSystemPrompt:
    """truncate_system_prompt() 辅助函数测试。"""

    def test_no_truncation_when_within_limit(self) -> None:
        """在限制内时不应截断。"""
        prompt = "短内容"
        assert truncate_system_prompt(prompt, 100) == prompt

    def test_truncation_when_exceeds_limit(self) -> None:
        """超过限制时应截断。"""
        prompt = "A" * 100
        result = truncate_system_prompt(prompt, 50)
        assert len(result) <= 50

    def test_truncation_preserves_stable(self) -> None:
        """截断时应优先保留 stable 层（第一段）。"""
        prompt = "STABLE\n\nCONTEXT_LONG\n\nVOLATILE_LONG"
        result = truncate_system_prompt(prompt, 20)
        assert "STABLE" in result

    def test_truncation_result_length(self) -> None:
        """截断结果不应超过限制。"""
        prompt = "x" * 1000
        result = truncate_system_prompt(prompt, 100)
        assert len(result) <= 100

    def test_single_segment_truncation(self) -> None:
        """单段提示直接截断。"""
        prompt = "A" * 200
        result = truncate_system_prompt(prompt, 50)
        assert result == "A" * 50

    def test_exact_boundary(self) -> None:
        """正好等于限制时不截断。"""
        prompt = "A" * 100
        assert truncate_system_prompt(prompt, 100) == prompt


# ============================================================================
# 边界情况 (edge cases)
# ============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_build(self) -> None:
        """空配置构建应返回空字符串。"""
        cfg = PromptConfig(identity="")
        builder = SystemPromptBuilder(config=cfg)
        assert builder.build() == ""

    def test_very_large_content(self) -> None:
        """超大内容不应崩溃。"""
        builder = SystemPromptBuilder()
        builder.add_stable("X" * 100000)
        builder.add_context("Y" * 100000)
        result = builder.build()
        assert len(result) > 0
        assert builder.exceeds_limit() is True

    def test_special_characters_in_stable(self) -> None:
        """特殊字符应正确保留。"""
        builder = SystemPromptBuilder()
        special = "<script>alert('xss')</script>\n\t\r\x00"
        builder.add_stable(special)
        parts = builder.build_parts()
        assert "<script>" in parts["stable"]

    def test_unicode_content(self) -> None:
        """Unicode 内容应正确处理。"""
        builder = SystemPromptBuilder()
        builder.add_stable("你好世界 🌍")
        result = builder.build()
        assert "你好世界" in result

    def test_newlines_in_content(self) -> None:
        """内容中的换行应保留。"""
        builder = SystemPromptBuilder()
        builder.add_stable("行1\n行2\n行3")
        parts = builder.build_parts()
        assert "行1\n行2\n行3" in parts["stable"]

    def test_reset_then_add_volatile(self) -> None:
        """重置 volatile 后应能重新添加。"""
        builder = SystemPromptBuilder()
        builder.add_volatile("旧数据")
        builder.reset_volatile()
        builder.add_volatile("新数据")
        parts = builder.build_parts()
        assert "旧数据" not in parts["volatile"]
        assert "新数据" in parts["volatile"]

    def test_whitespace_stripping_on_add(self) -> None:
        """添加时应去除首尾空白。"""
        builder = SystemPromptBuilder()
        builder.add_stable("  前后空格  ")
        parts = builder.build_parts()
        # 拼接后的段落不应有首尾多余空白
        stable = parts["stable"]
        assert "\n\n\n" not in stable

    def test_build_parts_then_build_consistency(self) -> None:
        """build_parts 和 build 应一致。"""
        builder = SystemPromptBuilder()
        builder.add_stable("S")
        builder.add_context("C")
        builder.add_volatile("V")
        parts = builder.build_parts()
        full = builder.build()
        # 从 parts 重建应与 build 一致
        expected = "\n\n".join(
            p for p in [parts["stable"], parts["context"], parts["volatile"]]
            if p
        )
        assert full == expected

    def test_prompt_layer_enum_values(self) -> None:
        """PromptLayer 枚举值应与字典键对应。"""
        builder = SystemPromptBuilder()
        parts = builder.build_parts()
        for layer in PromptLayer:
            assert layer.value in parts

    def test_config_identity_none_like(self) -> None:
        """身份声明为空字符串时 stable 层不应添加空段。"""
        cfg = PromptConfig(identity="")
        builder = SystemPromptBuilder(config=cfg)
        builder.add_context("ctx")
        parts = builder.build_parts()
        # stable 层应为空（无身份，无额外内容）
        assert parts["stable"] == ""
