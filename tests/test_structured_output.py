"""Phase 3-5: 结构化输出模块 (structured_output) 测试套件。

覆盖 StructuredOutput 类的所有公开/内部方法:
- __init__ — schema 类型 (dict/Pydantic), 参数校验
- _build_system_prompt — schema 注入系统提示
- _parse_response — 4 种 JSON 提取策略
- _validate — JSON Schema 验证
- generate / generate_async — 端到端异步生成
- retry_on_failure — 验证失败自动重试
- 错误处理 — ParseError, SchemaValidationError, 空响应

使用 MockLLMClient 返回可控的 JSON 响应。
"""

import json
from dataclasses import dataclass
from typing import List, Optional, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, Field

from src.output.structured import (
    StructuredOutput,
    StructuredOutputError,
    SchemaValidationError,
    ParseError,
)


# ====================================================================
# Fixtures
# ====================================================================

# 简单 JSON Schema — 人物信息
PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "age"],
}


# Pydantic model — 人物信息
class Person(BaseModel):
    name: str
    age: int
    tags: List[str] = Field(default_factory=list)


# 嵌套 JSON Schema — 地址 + 联系方式
ADDRESS_SCHEMA = {
    "type": "object",
    "properties": {
        "street": {"type": "string"},
        "city": {"type": "string"},
        "zip_code": {"type": "string", "pattern": "^\\d{5}$"},
        "contact": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "format": "email"},
                "phone": {"type": "string"},
            },
            "required": ["email"],
        },
    },
    "required": ["street", "city", "contact"],
}


@dataclass
class MockResponse:
    """轻量 mock 响应,兼容 LLMResponse 接口。"""
    content: Optional[str] = None
    tool_calls: Optional[list] = None
    finish_reason: str = "stop"


@dataclass
class MockLLMClient:
    """可配置的 mock LLM 客户端。

    预设响应列表,按调用顺序返回。
    """
    responses: List[Optional[str]]
    call_count: int = 0

    async def chat(
        self,
        system: Optional[str] = None,
        messages: Optional[List[Any]] = None,
        tools: Optional[List[Any]] = None,
    ):
        """返回预设的 MockResponse。"""
        self.call_count += 1
        idx = min(self.call_count - 1, len(self.responses) - 1)
        content = self.responses[idx]
        return MockResponse(content=content)


def make_client(responses: List[Optional[str]]) -> MockLLMClient:
    """工厂函数,创建 MockLLMClient。"""
    return MockLLMClient(responses=responses)


# ====================================================================
# 1. 初始化测试 (4 tests)
# ====================================================================

class TestInit:

    def test_init_with_dict_schema(self):
        """dict schema 正常初始化。"""
        client = make_client([])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        assert output.schema == PERSON_SCHEMA
        assert output.pydantic_model is None

    def test_init_with_pydantic_model(self):
        """Pydantic model 正常初始化并自动转换 schema。"""
        client = make_client([])
        output = StructuredOutput(schema=Person, llm_client=client)
        assert output.pydantic_model is Person
        assert output.schema["type"] == "object"
        assert "name" in output.schema["properties"]
        assert "age" in output.schema["properties"]

    def test_init_invalid_schema_type(self):
        """传入非 dict/Pydantic 类型抛出 TypeError。"""
        with pytest.raises(TypeError, match="schema 必须是"):
            StructuredOutput(schema="not a schema", llm_client=make_client([]))

    def test_init_max_retries_clamped(self):
        """max_retries 小于 0 时被修正为 0。"""
        client = make_client([])
        output = StructuredOutput(
            schema=PERSON_SCHEMA, llm_client=client, max_retries=-5
        )
        assert output._max_retries == 0

    def test_init_default_max_retries(self):
        """默认 max_retries=2。"""
        client = make_client([])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        assert output._max_retries == 2


# ====================================================================
# 2. _build_system_prompt 测试 (3 tests)
# ====================================================================

class TestBuildSystemPrompt:

    def test_prompt_contains_schema(self):
        """系统提示包含 schema 关键字段。"""
        client = make_client([])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        prompt = output._build_system_prompt()
        assert '"type"' in prompt
        assert '"name"' in prompt
        assert '"age"' in prompt
        assert '"required"' in prompt

    def test_prompt_contains_instruction(self):
        """系统提示包含指令文本。"""
        client = make_client([])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        prompt = output._build_system_prompt()
        assert "JSON Schema" in prompt
        assert "required" in prompt

    def test_prompt_with_pydantic_schema(self):
        """Pydantic model 的 schema 正确注入提示。"""
        client = make_client([])
        output = StructuredOutput(schema=Person, llm_client=client)
        prompt = output._build_system_prompt()
        assert "name" in prompt
        assert "age" in prompt


# ====================================================================
# 3. _parse_response 测试 (8 tests)
# ====================================================================

class TestParseResponse:

    def setup_method(self):
        self.client = make_client([])
        self.output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=self.client)

    def test_parse_raw_json(self):
        """策略 1: 直接解析原始 JSON。"""
        raw = '{"name": "张三", "age": 28}'
        data = self.output._parse_response(raw)
        assert data == {"name": "张三", "age": 28}

    def test_parse_json_code_block(self):
        """策略 2: 从 ```json 代码块提取。"""
        raw = '```json\n{"name": "李四", "age": 30}\n```'
        data = self.output._parse_response(raw)
        assert data == {"name": "李四", "age": 30}

    def test_parse_generic_code_block(self):
        """策略 3: 从 ``` 代码块提取 (不限语言标记)。"""
        raw = '```python\n{"name": "王五", "age": 25}\n```'
        data = self.output._parse_response(raw)
        assert data == {"name": "王五", "age": 25}

    def test_parse_braces_only(self):
        """策略 4: 从花括号提取。"""
        raw = 'Here is the result:\n{"name": "赵六", "age": 22}\nDone!'
        data = self.output._parse_response(raw)
        assert data == {"name": "赵六", "age": 22}

    def test_parse_json_block_preferred_over_generic(self):
        """优先级: ```json 优于 ``` 通用代码块。"""
        raw = (
            "```json\n{\"name\": \"correct\", \"age\": 1}\n```\n"
            "```\n{\"name\": \"wrong\", \"age\": 999}\n```"
        )
        data = self.output._parse_response(raw)
        assert data["name"] == "correct"

    def test_parse_raw_preferred_over_code_block(self):
        """优先级: 直接解析优于代码块提取。"""
        raw = '{"name": "raw", "age": 1}'
        data = self.output._parse_response(raw)
        assert data["name"] == "raw"

    def test_parse_non_json_raises(self):
        """纯文本抛出 ParseError。"""
        with pytest.raises(ParseError):
            self.output._parse_response("这是一段普通文本,没有JSON")

    def test_parse_empty_string_raises(self):
        """空字符串抛出 ParseError。"""
        with pytest.raises(ParseError):
            self.output._parse_response("")

    def test_parse_json_array_returns_dict_only(self):
        """JSON 数组不被接受 (只接受 dict)。"""
        with pytest.raises(ParseError):
            self.output._parse_response('[1, 2, 3]')

    def test_parse_nested_json(self):
        """解析嵌套 JSON。"""
        raw = '{"name": "测试", "age": 10, "tags": ["a", "b"]}'
        data = self.output._parse_response(raw)
        assert data["tags"] == ["a", "b"]


# ====================================================================
# 4. _validate 测试 (3 tests)
# ====================================================================

class TestValidate:

    def setup_method(self):
        self.client = make_client([])
        self.output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=self.client)

    def test_validate_valid_data(self):
        """有效数据验证通过。"""
        assert self.output._validate({"name": "张三", "age": 28}) is True

    def test_validate_missing_required_field(self):
        """缺少必填字段抛出 SchemaValidationError。"""
        with pytest.raises(SchemaValidationError) as exc_info:
            self.output._validate({"name": "张三"})
        assert "age" in str(exc_info.value)

    def test_validate_wrong_type(self):
        """字段类型不匹配抛出 SchemaValidationError。"""
        with pytest.raises(SchemaValidationError):
            self.output._validate({"name": "张三", "age": "not_int"})

    def test_validate_error_contains_details(self):
        """错误信息包含详细路径。"""
        with pytest.raises(SchemaValidationError) as exc_info:
            self.output._validate({"name": "张三", "age": "wrong"})
        assert len(exc_info.value.errors) > 0


# ====================================================================
# 5. generate 端到端测试 (4 tests)
# ====================================================================

class TestGenerate:

    @pytest.mark.asyncio
    async def test_generate_valid_json(self):
        """正常生成符合 schema 的 JSON。"""
        client = make_client(['{"name": "张三", "age": 28}'])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        result = await output.generate("提取人物信息")
        assert result == {"name": "张三", "age": 28}

    @pytest.mark.asyncio
    async def test_generate_with_code_block(self):
        """LLM 返回代码块格式也能正确解析。"""
        client = make_client(['```json\n{"name": "李四", "age": 35}\n```'])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        result = await output.generate("提取")
        assert result["name"] == "李四"
        assert result["age"] == 35

    @pytest.mark.asyncio
    async def test_generate_with_pydantic_model(self):
        """Pydantic model 作为 schema 正常生成。"""
        client = make_client(['{"name": "王五", "age": 22, "tags": ["dev"]}'])
        output = StructuredOutput(schema=Person, llm_client=client)
        result = await output.generate("提取")
        assert result["name"] == "王五"
        assert result["tags"] == ["dev"]

    @pytest.mark.asyncio
    async def test_generate_empty_response_raises(self):
        """LLM 返回空响应抛出 StructuredOutputError。"""
        client = make_client([None])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        with pytest.raises(StructuredOutputError, match="空响应"):
            await output.generate("提取")

    @pytest.mark.asyncio
    async def test_generate_async_alias(self):
        """generate_async 是 generate 的别名。"""
        client = make_client(['{"name": "async", "age": 1}'])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        result = await output.generate_async("提取")
        assert result["name"] == "async"


# ====================================================================
# 6. 重试逻辑测试 (4 tests)
# ====================================================================

class TestRetry:

    @pytest.mark.asyncio
    async def test_retry_on_schema_validation_failure(self):
        """验证失败后自动重试,最终成功。"""
        # 第一次返回无效数据,第二次返回有效数据
        client = make_client([
            '{"name": "张三"}',              # 缺少 age
            '{"name": "张三", "age": 28}',  # 正确
        ])
        output = StructuredOutput(
            schema=PERSON_SCHEMA, llm_client=client, max_retries=2
        )
        result = await output.generate("提取")
        assert result["age"] == 28
        assert client.call_count == 2

    @pytest.mark.asyncio
    async def test_retry_on_parse_failure(self):
        """解析失败后自动重试,最终成功。"""
        client = make_client([
            "这是一段纯文本",                # 无法解析
            '{"name": "李四", "age": 30}',  # 正确
        ])
        output = StructuredOutput(
            schema=PERSON_SCHEMA, llm_client=client, max_retries=2
        )
        result = await output.generate("提取")
        assert result["name"] == "李四"
        assert client.call_count == 2

    @pytest.mark.asyncio
    async def test_retry_exhausted_raises(self):
        """重试耗尽后抛出错误。"""
        client = make_client([
            '{"name": "only"}',
            '{"name": "only"}',
            '{"name": "only"}',
        ])
        output = StructuredOutput(
            schema=PERSON_SCHEMA, llm_client=client, max_retries=2
        )
        with pytest.raises(SchemaValidationError):
            await output.generate("提取")
        assert client.call_count == 3  # 1 初始 + 2 重试

    @pytest.mark.asyncio
    async def test_retry_zero_no_retry(self):
        """max_retries=0 不重试。"""
        client = make_client([
            '{"name": "only"}',
            '{"name": "correct", "age": 1}',
        ])
        output = StructuredOutput(
            schema=PERSON_SCHEMA, llm_client=client, max_retries=0
        )
        with pytest.raises(SchemaValidationError):
            await output.generate("提取")
        assert client.call_count == 1  # 只调用一次

    @pytest.mark.asyncio
    async def test_retry_override_parameter(self):
        """generate 的 max_retries 参数覆盖实例默认值。"""
        client = make_client([
            '{"name": "only"}',
            '{"name": "only"}',
            '{"name": "ok", "age": 1}',
        ])
        output = StructuredOutput(
            schema=PERSON_SCHEMA, llm_client=client, max_retries=0
        )
        # 覆盖为 2 次重试
        result = await output.generate("提取", max_retries=2)
        assert result["name"] == "ok"


# ====================================================================
# 7. 嵌套 schema 测试 (2 tests)
# ====================================================================

class TestNestedSchema:

    @pytest.mark.asyncio
    async def test_generate_nested_valid(self):
        """嵌套 schema 正常验证。"""
        valid_data = {
            "street": "长安街1号",
            "city": "北京",
            "contact": {"email": "test@example.com", "phone": "123456"},
        }
        client = make_client([json.dumps(valid_data, ensure_ascii=False)])
        output = StructuredOutput(schema=ADDRESS_SCHEMA, llm_client=client)
        result = await output.generate("提取地址")
        assert result["city"] == "北京"
        assert result["contact"]["email"] == "test@example.com"

    @pytest.mark.asyncio
    async def test_generate_nested_missing_required(self):
        """嵌套 schema 缺少必填字段重试后成功。"""
        bad = {"street": "某路"}  # 缺少 city 和 contact
        good = {
            "street": "某路",
            "city": "上海",
            "contact": {"email": "a@b.com"},
        }
        client = make_client([json.dumps(bad), json.dumps(good)])
        output = StructuredOutput(schema=ADDRESS_SCHEMA, llm_client=client)
        result = await output.generate("提取")
        assert result["city"] == "上海"


# ====================================================================
# 8. 边缘情况测试 (3 tests)
# ====================================================================

class TestEdgeCases:

    @pytest.mark.asyncio
    async def test_generate_with_optional_fields(self):
        """可选字段可以缺失。"""
        client = make_client(['{"name": "张三", "age": 28}'])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        result = await output.generate("提取")
        assert "tags" not in result or result.get("tags") is None

    def test_parse_json_with_trailing_text(self):
        """JSON 后跟尾随文本: 花括号策略提取。"""
        client = make_client([])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        raw = '{"name": "尾随", "age": 5} 这是一段额外说明文字'
        data = output._parse_response(raw)
        assert data["name"] == "尾随"

    def test_parse_with_prefix_text_and_braces(self):
        """前缀文本 + JSON 花括号: 花括号策略提取。"""
        client = make_client([])
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        raw = '好的,以下是结果:\n{"name": "前缀", "age": 7}'
        data = output._parse_response(raw)
        assert data["name"] == "前缀"

    @pytest.mark.asyncio
    async def test_generate_preserves_additional_properties(self):
        """schema 未定义的额外属性保留在结果中。"""
        client = make_client(
            ['{"name": "额外", "age": 1, "extra_field": "保留"}']
        )
        output = StructuredOutput(schema=PERSON_SCHEMA, llm_client=client)
        result = await output.generate("提取")
        assert result.get("extra_field") == "保留"
