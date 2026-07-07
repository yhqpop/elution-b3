"""Elution 工具搜索发现模块测试套件。

测试覆盖:
  1. ToolSearchConfig.from_raw 各种输入
  2. estimate_tokens_from_schemas
  3. classify_tools 分类逻辑
  4. should_activate 三种模式
  5. build_catalog / search_catalog BM25 检索
  6. bridge_tool_schemas 格式验证
  7. 边界条件与异常处理
"""

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools.tool_search import (
    BRIDGE_TOOL_NAMES,
    CHARS_PER_TOKEN,
    TOOL_CALL_NAME,
    TOOL_DESCRIBE_NAME,
    TOOL_SEARCH_NAME,
    CatalogEntry,
    ToolSearchConfig,
    _bm25_score,
    _entry_search_text,
    _tokenize,
    bridge_tool_schemas,
    build_catalog,
    classify_tools,
    estimate_tokens_from_schemas,
    search_catalog,
    should_activate,
)


# ═══════════════════════════════════════════════════════════
# 测试辅助: 工具定义工厂
# ═══════════════════════════════════════════════════════════


def make_tool_def(name: str, description: str = "", params: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """创建一个标准的工具定义 dict。"""
    schema: Dict[str, Any] = {
        "name": name,
        "description": description,
    }
    if params:
        schema["parameters"] = {
            "type": "object",
            "properties": params,
        }
    return {"type": "function", "function": schema}


# ═══════════════════════════════════════════════════════════
# 1. ToolSearchConfig.from_raw 测试
# ═══════════════════════════════════════════════════════════


class TestToolSearchConfigFromRaw:
    """ToolSearchConfig.from_raw 各种输入测试。"""

    def test_default(self):
        """无输入时返回默认配置。"""
        cfg = ToolSearchConfig.from_raw(None)
        assert cfg.enabled == "auto"
        assert cfg.threshold_pct == 10.0
        assert cfg.search_default_limit == 5
        assert cfg.max_search_limit == 20

    def test_true_boolean(self):
        """True → enabled="auto"。"""
        cfg = ToolSearchConfig.from_raw(True)
        assert cfg.enabled == "auto"

    def test_false_boolean(self):
        """False → enabled="off"。"""
        cfg = ToolSearchConfig.from_raw(False)
        assert cfg.enabled == "off"

    def test_empty_dict(self):
        """空 dict → 默认配置。"""
        cfg = ToolSearchConfig.from_raw({})
        assert cfg.enabled == "auto"
        assert cfg.threshold_pct == 10.0

    def test_dict_enabled_on(self):
        """dict 指定 enabled="on"。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "on"})
        assert cfg.enabled == "on"

    def test_dict_enabled_off(self):
        """dict 指定 enabled="off"。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "off"})
        assert cfg.enabled == "off"

    def test_dict_enabled_auto(self):
        """dict 指定 enabled="auto"。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "auto"})
        assert cfg.enabled == "auto"

    def test_dict_enabled_true_string(self):
        """enabled="true"(字符串) → on。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "true"})
        assert cfg.enabled == "on"

    def test_dict_enabled_false_string(self):
        """enabled="false"(字符串) → off。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "false"})
        assert cfg.enabled == "off"

    def test_dict_enabled_yes(self):
        """enabled="yes" → on。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "yes"})
        assert cfg.enabled == "on"

    def test_dict_enabled_no(self):
        """enabled="no" → off。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "no"})
        assert cfg.enabled == "off"

    def test_dict_enabled_1(self):
        """enabled="1" → on。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "1"})
        assert cfg.enabled == "on"

    def test_dict_enabled_0(self):
        """enabled="0" → off。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "0"})
        assert cfg.enabled == "off"

    def test_dict_enabled_unknown_fallback(self):
        """未知 enabled 值回退到 auto。"""
        cfg = ToolSearchConfig.from_raw({"enabled": "banana"})
        assert cfg.enabled == "auto"

    def test_custom_threshold(self):
        """自定义 threshold_pct。"""
        cfg = ToolSearchConfig.from_raw({"threshold_pct": 25.0})
        assert cfg.threshold_pct == 25.0

    def test_threshold_clamped_low(self):
        """threshold_pct 低于 0 时被钳位到 0。"""
        cfg = ToolSearchConfig.from_raw({"threshold_pct": -5.0})
        assert cfg.threshold_pct == 0.0

    def test_threshold_clamped_high(self):
        """threshold_pct 超过 100 时被钳位到 100。"""
        cfg = ToolSearchConfig.from_raw({"threshold_pct": 200.0})
        assert cfg.threshold_pct == 100.0

    def test_custom_limits(self):
        """自定义 search_default_limit 和 max_search_limit。"""
        cfg = ToolSearchConfig.from_raw({
            "search_default_limit": 10,
            "max_search_limit": 30,
        })
        assert cfg.search_default_limit == 10
        assert cfg.max_search_limit == 30

    def test_invalid_threshold_fallback(self):
        """threshold_pct 为无效值时回退默认值。"""
        cfg = ToolSearchConfig.from_raw({"threshold_pct": "not_a_number"})
        assert cfg.threshold_pct == 10.0

    def test_invalid_limit_fallback(self):
        """search_default_limit 为无效值时回退默认值。"""
        cfg = ToolSearchConfig.from_raw({"search_default_limit": "bad"})
        assert cfg.search_default_limit == 5

    def test_string_input(self):
        """非 dict 非 bool 的输入 → 默认配置。"""
        cfg = ToolSearchConfig.from_raw("auto")
        assert cfg.enabled == "auto"

    def test_int_input(self):
        """整数输入 → 默认配置。"""
        cfg = ToolSearchConfig.from_raw(42)
        assert cfg.enabled == "auto"

    def test_frozen_dataclass(self):
        """ToolSearchConfig 是不可变的(frozen=True)。"""
        cfg = ToolSearchConfig.from_raw(None)
        with pytest.raises(Exception):
            cfg.enabled = "on"  # type: ignore

    def test_search_limit_capped_by_max(self):
        """search_default_limit 不能超过 max_search_limit。"""
        cfg = ToolSearchConfig.from_raw({
            "search_default_limit": 50,
            "max_search_limit": 10,
        })
        assert cfg.search_default_limit <= cfg.max_search_limit

    def test_max_search_limit_clamped_to_50(self):
        """max_search_limit 上限为 50。"""
        cfg = ToolSearchConfig.from_raw({"max_search_limit": 100})
        assert cfg.max_search_limit == 50


# ═══════════════════════════════════════════════════════════
# 2. estimate_tokens_from_schemas 测试
# ═══════════════════════════════════════════════════════════


class TestEstimateTokensFromSchemas:
    """估算 token 成本测试。"""

    def test_empty_list(self):
        """空列表返回 0 token。"""
        assert estimate_tokens_from_schemas([]) == 0

    def test_single_simple_tool(self):
        """单个简单工具的 token 估算。"""
        tools = [make_tool_def("read_file", "Read a file", {"path": {"type": "string"}})]
        tokens = estimate_tokens_from_schemas(tools)
        assert tokens > 0

    def test_multiple_tools(self):
        """多个工具的 token 估算大于单个。"""
        tools = [make_tool_def(f"tool_{i}", "description") for i in range(5)]
        tokens = estimate_tokens_from_schemas(tools)
        assert tokens > estimate_tokens_from_schemas([tools[0]])

    def test_large_description_increases_tokens(self):
        """长描述增加 token 估算。"""
        short = make_tool_def("t", "short")
        long = make_tool_def("t", "x" * 1000)
        assert estimate_tokens_from_schemas([long]) > estimate_tokens_from_schemas([short])

    def test_chars_per_token_ratio(self):
        """token 估算基于 chars/4 规则。"""
        tools = [make_tool_def("t", "a" * 40)]
        json_str = json.dumps(tools[0], separators=(",", ":"))
        expected = math.ceil(len(json_str) / CHARS_PER_TOKEN)
        assert estimate_tokens_from_schemas(tools) == expected

    def test_unserializable_input(self):
        """不可序列化的输入不抛异常。"""
        # 含 lambda 的 dict 无法序列化,应回退 str()
        bad_tool = {"function": {"name": "x", "handler": lambda: None}}
        tokens = estimate_tokens_from_schemas([bad_tool])
        assert isinstance(tokens, int)

    def test_iterable_input(self):
        """接受任意可迭代输入(不仅是 list)。"""
        tools = (make_tool_def("t1", ""), make_tool_def("t2", ""))
        tokens = estimate_tokens_from_schemas(tools)
        assert tokens > 0


# ═══════════════════════════════════════════════════════════
# 3. classify_tools 测试
# ═══════════════════════════════════════════════════════════


class TestClassifyTools:
    """工具分类逻辑测试。"""

    def test_no_core_all_deferrable(self):
        """无核心工具时,所有工具归入 deferrable。"""
        tools = [make_tool_def("t1"), make_tool_def("t2")]
        visible, deferrable = classify_tools(tools)
        assert len(visible) == 0
        assert len(deferrable) == 2

    def test_core_tools_visible(self):
        """核心工具归入 visible。"""
        tools = [
            make_tool_def("core_tool"),
            make_tool_def("other_tool"),
        ]
        visible, deferrable = classify_tools(tools, core_tool_names=frozenset({"core_tool"}))
        assert len(visible) == 1
        assert visible[0]["function"]["name"] == "core_tool"
        assert len(deferrable) == 1
        assert deferrable[0]["function"]["name"] == "other_tool"

    def test_bridge_names_filtered(self):
        """Bridge tool 名称被过滤,不进入任一组。"""
        tools = [
            make_tool_def("tool_search"),
            make_tool_def("tool_describe"),
            make_tool_def("tool_call"),
            make_tool_def("regular_tool"),
        ]
        visible, deferrable = classify_tools(tools)
        names_visible = {t["function"]["name"] for t in visible}
        names_deferrable = {t["function"]["name"] for t in deferrable}
        assert "tool_search" not in names_visible and "tool_search" not in names_deferrable
        assert "regular_tool" in names_deferrable

    def test_empty_input(self):
        """空输入返回两个空列表。"""
        visible, deferrable = classify_tools([])
        assert visible == []
        assert deferrable == []

    def test_all_core(self):
        """全部为核心工具时,deferrable 为空。"""
        tools = [make_tool_def("a"), make_tool_def("b")]
        visible, deferrable = classify_tools(tools, core_tool_names=frozenset({"a", "b"}))
        assert len(visible) == 2
        assert deferrable == []

    def test_mixed_classification(self):
        """混合核心/非核心工具的正确分类。"""
        tools = [
            make_tool_def("terminal"),
            make_tool_def("file"),
            make_tool_def("github_search"),
            make_tool_def("jira_create"),
        ]
        core = frozenset({"terminal", "file"})
        visible, deferrable = classify_tools(tools, core_tool_names=core)
        vis_names = {t["function"]["name"] for t in visible}
        def_names = {t["function"]["name"] for t in deferrable}
        assert vis_names == {"terminal", "file"}
        assert def_names == {"github_search", "jira_create"}

    def test_none_core_tool_names(self):
        """core_tool_names 为 None 时全部归入 deferrable。"""
        tools = [make_tool_def("x")]
        visible, deferrable = classify_tools(tools, core_tool_names=None)
        assert visible == []
        assert len(deferrable) == 1


# ═══════════════════════════════════════════════════════════
# 4. should_activate 测试
# ═══════════════════════════════════════════════════════════


class TestShouldActivate:
    """激活判定测试。"""

    def test_off_always_false(self):
        """enabled="off" → 始终返回 False。"""
        cfg = ToolSearchConfig(enabled="off")
        assert should_activate(cfg, 100, 10000) is False

    def test_off_zero_tokens(self):
        """enabled="off", 0 tokens → False。"""
        cfg = ToolSearchConfig(enabled="off")
        assert should_activate(cfg, 0, 10000) is False

    def test_on_with_tokens(self):
        """enabled="on", 有 tokens → True。"""
        cfg = ToolSearchConfig(enabled="on")
        assert should_activate(cfg, 1, 10000) is True

    def test_on_zero_tokens(self):
        """enabled="on", 0 tokens → False(无可延迟工具)。"""
        cfg = ToolSearchConfig(enabled="on")
        assert should_activate(cfg, 0, 10000) is False

    def test_auto_below_threshold(self):
        """auto 模式: 低于阈值 → False。"""
        cfg = ToolSearchConfig(enabled="auto", threshold_pct=10.0)
        assert should_activate(cfg, 500, 10000) is False

    def test_auto_at_threshold(self):
        """auto 模式: 等于阈值 → True。"""
        cfg = ToolSearchConfig(enabled="auto", threshold_pct=10.0)
        assert should_activate(cfg, 1000, 10000) is True

    def test_auto_above_threshold(self):
        """auto 模式: 超过阈值 → True。"""
        cfg = ToolSearchConfig(enabled="auto", threshold_pct=10.0)
        assert should_activate(cfg, 2000, 10000) is True

    def test_auto_no_context_length(self):
        """auto 模式: 无 context_length 时使用固定 20000 阈值。"""
        cfg = ToolSearchConfig(enabled="auto")
        assert should_activate(cfg, 19999) is False
        assert should_activate(cfg, 20000) is True

    def test_auto_negative_context_length(self):
        """auto 模式: 负 context_length 视为无上下文。"""
        cfg = ToolSearchConfig(enabled="auto")
        assert should_activate(cfg, 19999, -1) is False
        assert should_activate(cfg, 20000, -1) is True

    def test_auto_custom_threshold(self):
        """auto 模式: 自定义 threshold_pct。"""
        cfg = ToolSearchConfig(enabled="auto", threshold_pct=50.0)
        assert should_activate(cfg, 2499, 10000) is False
        assert should_activate(cfg, 5000, 10000) is True

    def test_negative_deferrable_tokens(self):
        """负 deferrable_tokens → False(所有模式)。"""
        cfg = ToolSearchConfig(enabled="on")
        assert should_activate(cfg, -1, 10000) is False


# ═══════════════════════════════════════════════════════════
# 5. build_catalog 与 search_catalog BM25 测试
# ═══════════════════════════════════════════════════════════


class TestBuildCatalog:
    """目录构建测试。"""

    def test_empty_input(self):
        """空输入返回空目录。"""
        assert build_catalog([]) == []

    def test_single_entry(self):
        """单个工具构建目录条目。"""
        tools = [make_tool_def("read_file", "Read file contents", {"path": {"type": "string"}})]
        catalog = build_catalog(tools)
        assert len(catalog) == 1
        assert catalog[0].name == "read_file"
        assert catalog[0].description == "Read file contents"
        assert catalog[0].source == "other"

    def test_tokens_precomputed(self):
        """_tokens 字段被预计算。"""
        tools = [make_tool_def("my_tool", "a simple tool")]
        catalog = build_catalog(tools)
        assert catalog[0]._tokens
        assert "my" in catalog[0]._tokens
        assert "tool" in catalog[0]._tokens

    def test_multiple_entries(self):
        """多个工具构建多个目录条目。"""
        tools = [make_tool_def(f"tool_{i}", f"desc {i}") for i in range(5)]
        catalog = build_catalog(tools)
        assert len(catalog) == 5

    def test_empty_name_skipped(self):
        """无名称的工具被跳过。"""
        tools = [{"type": "function", "function": {"name": "", "description": "x"}}]
        catalog = build_catalog(tools)
        assert len(catalog) == 0

    def test_schema_preserved(self):
        """原始 schema 被完整保留。"""
        td = make_tool_def("t", "d", {"p": {"type": "string"}})
        catalog = build_catalog([td])
        assert catalog[0].schema == td

    def test_none_description(self):
        """description 为 None 时被处理为空字符串。"""
        td = {"type": "function", "function": {"name": "x", "description": None}}
        catalog = build_catalog([td])
        assert catalog[0].description == ""


class TestSearchCatalog:
    """BM25 检索测试。"""

    @pytest.fixture
    def sample_catalog(self) -> List[CatalogEntry]:
        """创建示例目录。"""
        tools = [
            make_tool_def("read_file", "Read contents of a file from the filesystem"),
            make_tool_def("write_file", "Write contents to a file on the filesystem"),
            make_tool_def("github_search", "Search GitHub issues and pull requests"),
            make_tool_def("github_create_issue", "Create a new issue on GitHub"),
            make_tool_def("jira_create_ticket", "Create a new ticket in Jira"),
        ]
        return build_catalog(tools)

    def test_empty_catalog(self):
        """空目录返回空结果。"""
        assert search_catalog([], "test", 5) == []

    def test_zero_limit(self):
        """limit=0 返回空结果。"""
        catalog = build_catalog([make_tool_def("x", "desc")])
        assert search_catalog(catalog, "test", 0) == []

    def test_empty_query(self):
        """空查询返回空结果。"""
        catalog = build_catalog([make_tool_def("x", "desc")])
        assert search_catalog(catalog, "", 5) == []

    def test_relevant_results(self, sample_catalog):
        """搜索返回相关结果。"""
        results = search_catalog(sample_catalog, "read file", 5)
        assert len(results) > 0
        assert results[0].name == "read_file"

    def test_github_search(self, sample_catalog):
        """搜索 'github' 返回 GitHub 工具。"""
        results = search_catalog(sample_catalog, "github issue", 5)
        names = [r.name for r in results]
        assert "github_search" in names or "github_create_issue" in names

    def test_limit_respected(self, sample_catalog):
        """返回结果数不超过 limit。"""
        results = search_catalog(sample_catalog, "file", 2)
        assert len(results) <= 2

    def test_sorted_by_relevance(self, sample_catalog):
        """结果按 BM25 分数降序排列。"""
        results = search_catalog(sample_catalog, "read file content", 5)
        assert len(results) > 0
        # 最相关的应该排第一
        assert "read_file" in results[0].name

    def test_substring_fallback(self):
        """BM25 无匹配时回退到子串匹配。"""
        catalog = build_catalog([make_tool_def("my_github_tool", "a random description")])
        results = search_catalog(catalog, "github", 5)
        assert len(results) > 0
        assert results[0].name == "my_github_tool"

    def test_no_match(self):
        """无匹配时返回空结果。"""
        catalog = build_catalog([make_tool_def("abc", "xyz")])
        results = search_catalog(catalog, "nonexistent_query", 5)
        assert results == []

    def test_case_insensitive(self, sample_catalog):
        """搜索不区分大小写。"""
        results = search_catalog(sample_catalog, "READ FILE", 5)
        assert len(results) > 0

    def test_limit_larger_than_catalog(self, sample_catalog):
        """limit 大于目录大小时返回全部匹配。"""
        results = search_catalog(sample_catalog, "file", 100)
        assert len(results) <= len(sample_catalog)

    def test_negative_limit(self, sample_catalog):
        """负 limit 返回空结果。"""
        results = search_catalog(sample_catalog, "test", -1)
        assert results == []


class TestTokenize:
    """分词器测试。"""

    def test_basic(self):
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_empty(self):
        assert _tokenize("") == []

    def test_none(self):
        assert _tokenize(None) == []

    def test_numbers(self):
        # "v2.0" 被 [A-Za-z0-9]+ 拆分为 "v2" 和 "0"
        assert _tokenize("v2.0 release") == ["v2", "0", "release"]

    def test_snake_case(self):
        # "_" 不是 [A-Za-z0-9]，所以 "hello_world" 被拆分为 "hello" 和 "world"
        assert _tokenize("hello_world") == ["hello", "world"]

    def test_special_chars(self):
        assert _tokenize("hello! @world?") == ["hello", "world"]


class TestEntrySearchText:
    """搜索文本构建测试。"""

    def test_basic(self):
        td = make_tool_def("my_tool", "a description", {"path": {"type": "str"}})
        text = _entry_search_text(td)
        assert "my tool" in text
        assert "a description" in text
        assert "path" in text

    def test_snake_case_split(self):
        """蛇形命名被拆分为独立单词。"""
        td = make_tool_def("my_cool_tool", "desc")
        text = _entry_search_text(td)
        assert "my cool tool" in text

    def test_empty_description(self):
        td = make_tool_def("x", "")
        text = _entry_search_text(td)
        assert "x" in text


class TestBm25Score:
    """BM25 评分函数直接测试。"""

    def test_no_query_tokens(self):
        """无查询 token 时分数为 0。"""
        score = _bm25_score([], ["a", "b"], [2], 2.0, {"a": 1}, 1)
        assert score == 0.0

    def test_no_doc_tokens(self):
        """空文档分数为 0。"""
        score = _bm25_score(["a"], [], [0], 2.0, {"a": 1}, 1)
        assert score == 0.0

    def test_matching_token(self):
        """匹配 token 产生正分数。"""
        score = _bm25_score(
            ["hello"], ["hello", "world"], [2], 2.0, {"hello": 1, "world": 1}, 1
        )
        assert score > 0

    def test_no_match(self):
        """无匹配 token 时分数为 0。"""
        score = _bm25_score(
            ["xyz"], ["hello", "world"], [2], 2.0, {"hello": 1, "world": 1}, 1
        )
        assert score == 0.0

    def test_term_frequency_boost(self):
        """词频越高分数越高。"""
        # 文档中出现 "hello" 多次应得更高分
        score_once = _bm25_score(
            ["hello"], ["hello"], [1], 3.0, {"hello": 1}, 2,
        )
        score_twice = _bm25_score(
            ["hello"], ["hello", "hello"], [2], 3.0, {"hello": 1}, 2,
        )
        assert score_twice > score_once


# ═══════════════════════════════════════════════════════════
# 6. bridge_tool_schemas 格式验证
# ═══════════════════════════════════════════════════════════


class TestBridgeToolSchemas:
    """Bridge tool schema 生成测试。"""

    def test_returns_three_schemas(self):
        """始终返回三个 schema。"""
        schemas = bridge_tool_schemas(10)
        assert len(schemas) == 3

    def test_tool_names(self):
        """三个 tool 名称正确。"""
        schemas = bridge_tool_schemas(5)
        names = [s["function"]["name"] for s in schemas]
        assert names == [TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME]

    def test_all_type_function(self):
        """所有 schema 的 type 为 "function"。"""
        schemas = bridge_tool_schemas(1)
        for s in schemas:
            assert s["type"] == "function"

    def test_tool_search_has_query_param(self):
        """tool_search 有 query 参数。"""
        schemas = bridge_tool_schemas(5)
        props = schemas[0]["function"]["parameters"]["properties"]
        assert "query" in props
        assert props["query"]["type"] == "string"

    def test_tool_search_has_limit_param(self):
        """tool_search 有 limit 参数。"""
        schemas = bridge_tool_schemas(5)
        props = schemas[0]["function"]["parameters"]["properties"]
        assert "limit" in props
        assert props["limit"]["type"] == "integer"

    def test_tool_search_query_required(self):
        """tool_search 的 query 是必填参数。"""
        schemas = bridge_tool_schemas(5)
        assert "query" in schemas[0]["function"]["parameters"]["required"]

    def test_tool_describe_has_name_param(self):
        """tool_describe 有 name 参数。"""
        schemas = bridge_tool_schemas(5)
        props = schemas[1]["function"]["parameters"]["properties"]
        assert "name" in props
        assert props["name"]["type"] == "string"

    def test_tool_describe_name_required(self):
        """tool_describe 的 name 是必填参数。"""
        schemas = bridge_tool_schemas(5)
        assert "name" in schemas[1]["function"]["parameters"]["required"]

    def test_tool_call_has_name_and_arguments(self):
        """tool_call 有 name 和 arguments 参数。"""
        schemas = bridge_tool_schemas(5)
        props = schemas[2]["function"]["parameters"]["properties"]
        assert "name" in props
        assert "arguments" in props

    def test_tool_call_required_fields(self):
        """tool_call 的 name 和 arguments 都是必填的。"""
        schemas = bridge_tool_schemas(5)
        required = schemas[2]["function"]["parameters"]["required"]
        assert "name" in required
        assert "arguments" in required

    def test_description_contains_count(self):
        """tool_search 描述包含延迟工具数量。"""
        schemas = bridge_tool_schemas(42)
        assert "42" in schemas[0]["function"]["description"]

    def test_description_mentions_bridge_tools(self):
        """描述提及 bridge tool 名称。"""
        schemas = bridge_tool_schemas(10)
        search_desc = schemas[0]["function"]["description"]
        assert TOOL_DESCRIBE_NAME in search_desc
        assert TOOL_CALL_NAME in search_desc

    def test_valid_json_serializable(self):
        """schema 可序列化为 JSON。"""
        schemas = bridge_tool_schemas(5)
        json_str = json.dumps(schemas)
        parsed = json.loads(json_str)
        assert len(parsed) == 3


# ═══════════════════════════════════════════════════════════
# 7. 边界条件与异常处理
# ═══════════════════════════════════════════════════════════


class TestEdgeCases:
    """边界条件测试。"""

    def test_bridge_tool_names_constant(self):
        """BRIDGE_TOOL_NAMES 包含三个名称。"""
        assert len(BRIDGE_TOOL_NAMES) == 3
        assert TOOL_SEARCH_NAME in BRIDGE_TOOL_NAMES
        assert TOOL_DESCRIBE_NAME in BRIDGE_TOOL_NAMES
        assert TOOL_CALL_NAME in BRIDGE_TOOL_NAMES

    def test_chars_per_token_constant(self):
        """CHARS_PER_TOKEN 为 4.0。"""
        assert CHARS_PER_TOKEN == 4.0

    def test_tool_search_name_constant(self):
        """常量名称正确。"""
        assert TOOL_SEARCH_NAME == "tool_search"
        assert TOOL_DESCRIBE_NAME == "tool_describe"
        assert TOOL_CALL_NAME == "tool_call"

    def test_catalog_entry_default_tokens(self):
        """CatalogEntry 的 _tokens 默认值为空列表。"""
        entry = CatalogEntry(name="x", description="", schema={}, source="", source_name="")
        assert entry._tokens == []

    def test_catalog_entry_with_tokens(self):
        """CatalogEntry 可显式设置 _tokens。"""
        entry = CatalogEntry(
            name="x", description="", schema={}, source="", source_name="",
            _tokens=["a", "b"],
        )
        assert entry._tokens == ["a", "b"]

    def test_classify_tools_preserves_order(self):
        """分类保持原始顺序。"""
        tools = [make_tool_def(f"t{i}") for i in range(10)]
        _, deferrable = classify_tools(tools)
        assert [t["function"]["name"] for t in deferrable] == [f"t{i}" for i in range(10)]

    def test_estimate_tokens_deterministic(self):
        """token 估算是确定性结果。"""
        tools = [make_tool_def("t", "d")]
        a = estimate_tokens_from_schemas(tools)
        b = estimate_tokens_from_schemas(tools)
        assert a == b

    def test_search_catalog_returns_catalog_entry_instances(self):
        """search_catalog 返回 CatalogEntry 实例。"""
        catalog = build_catalog([make_tool_def("x", "y")])
        results = search_catalog(catalog, "x", 5)
        for r in results:
            assert isinstance(r, CatalogEntry)

    def test_search_with_special_characters(self):
        """含特殊字符的查询。"""
        catalog = build_catalog([make_tool_def("my.tool", "test")])
        results = search_catalog(catalog, "my.tool", 5)
        assert len(results) > 0

    def test_search_limit_equals_one(self):
        """limit=1 只返回一个结果。"""
        catalog = build_catalog([
            make_tool_def("a", "very long description about file handling"),
            make_tool_def("b", "short desc"),
        ])
        results = search_catalog(catalog, "file", 1)
        assert len(results) == 1
