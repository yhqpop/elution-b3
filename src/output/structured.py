"""结构化输出器 — JSON Schema 约束的 LLM 输出。

逆向自 OpenAI Structured Outputs + Pydantic JSON Schema。

核心设计:
  - 接受 JSON Schema (dict) 或 Pydantic model 作为 schema
  - 将 schema 注入 system prompt,约束 LLM 输出格式
  - 自动解析 LLM 响应中的 JSON (支持 markdown 代码块)
  - 使用 jsonschema 验证数据符合 schema
  - 验证失败自动重试,可配置 max_retries
  - 同步/异步双接口
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional, Type, Union

import jsonschema
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# 支持的 JSON Schema 版本
SUPPORTED_SCHEMA_VERSION = "https://json-schema.org/draft/2020-12/schema"


class StructuredOutputError(Exception):
    """结构化输出异常基类。"""
    pass


class SchemaValidationError(StructuredOutputError):
    """Schema 验证失败。"""

    def __init__(self, message: str, errors: list):
        self.errors = errors
        super().__init__(message)


class ParseError(StructuredOutputError):
    """JSON 解析失败。"""
    pass


class StructuredOutput:
    """JSON Schema 约束的结构化输出器。

    将 LLM 的自由文本输出约束为符合 JSON Schema 的结构化数据。

    Args:
        schema: JSON Schema (dict) 或 Pydantic model 类
        llm_client: 实现 LLMClient 接口的客户端 (需有 async chat() 方法)
        max_retries: 验证失败后的最大重试次数 (默认 2)

    Example:
        >>> schema = {
        ...     "type": "object",
        ...     "properties": {
        ...         "name": {"type": "string"},
        ...         "age": {"type": "integer"},
        ...     },
        ...     "required": ["name", "age"],
        ... }
        >>> output = StructuredOutput(schema=schema, llm_client=client)
        >>> result = await output.generate("张三, 28岁")
    """

    def __init__(
        self,
        schema: Union[Dict[str, Any], Type[BaseModel]],
        llm_client: Any,
        max_retries: int = 2,
    ):
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            # Pydantic model -> JSON Schema
            self._pydantic_model: Optional[Type[BaseModel]] = schema
            self._schema: Dict[str, Any] = schema.model_json_schema()
        elif isinstance(schema, dict):
            self._pydantic_model = None
            self._schema = schema
        else:
            raise TypeError(
                f"schema 必须是 dict (JSON Schema) 或 Pydantic BaseModel, "
                f"收到 {type(schema).__name__}"
            )

        self._llm_client = llm_client
        self._max_retries = max(max_retries, 0)

    @property
    def schema(self) -> Dict[str, Any]:
        """返回内部 JSON Schema dict。"""
        return self._schema

    @property
    def pydantic_model(self) -> Optional[Type[BaseModel]]:
        """如果 schema 来自 Pydantic model,返回该 model 类。"""
        return self._pydantic_model

    def _build_system_prompt(self) -> str:
        """将 JSON Schema 注入系统提示词。

        生成一个指令性的 system prompt,要求 LLM 严格按 schema 返回 JSON。

        Returns:
            格式化后的系统提示词字符串
        """
        schema_json = json.dumps(self._schema, indent=2, ensure_ascii=False)
        return (
            "你是一个结构化数据输出助手。请严格按照以下 JSON Schema 返回 JSON 数据。\n"
            "要求:\n"
            "1. 只返回有效的 JSON,不要包含任何其他解释性文本\n"
            "2. 必须包含所有 required 字段\n"
            "3. 字段类型必须严格匹配 schema 定义\n"
            "4. 不要使用 markdown 代码块包裹 JSON\n\n"
            f"JSON Schema:\n```\n{schema_json}\n```"
        )

    def _parse_response(self, raw: str) -> Dict[str, Any]:
        """从 LLM 原始输出中提取并解析 JSON。

        处理策略 (优先级从高到低):
        1. 直接解析整个响应
        2. 提取 ```json ... ``` 代码块
        3. 提取 ``` ... ``` 代码块 (不限语言标记)
        4. 提取最外层 {} 包裹的内容

        Args:
            raw: LLM 返回的原始文本

        Returns:
            解析后的 dict

        Raises:
            ParseError: 无法提取有效 JSON
        """
        raw = raw.strip()
        errors: list[str] = []

        # 策略 1: 直接尝试解析整个响应
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as e:
            errors.append(f"直接解析失败: {e}")

        # 策略 2: 提取 ```json ... ``` 代码块
        json_block = re.search(r"```json\s*\n?(.*?)\n?```", raw, re.DOTALL)
        if json_block:
            try:
                data = json.loads(json_block.group(1).strip())
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as e:
                errors.append(f"json 代码块解析失败: {e}")

        # 策略 3: 提取 ``` ... ``` 代码块 (不限语言标记)
        code_block = re.search(r"```\s*\n?(.*?)\n?```", raw, re.DOTALL)
        if code_block:
            try:
                data = json.loads(code_block.group(1).strip())
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as e:
                errors.append(f"代码块解析失败: {e}")

        # 策略 4: 提取最外层 {} 包裹的内容
        brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if brace_match:
            try:
                data = json.loads(brace_match.group())
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as e:
                errors.append(f"花括号提取解析失败: {e}")

        error_msg = f"无法从响应中解析 JSON:\n{raw[:200]}\n尝试策略:\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ParseError(error_msg)

    def _validate(self, data: Dict[str, Any]) -> bool:
        """验证数据是否符合 JSON Schema。

        Args:
            data: 待验证的 dict 数据

        Returns:
            True 表示验证通过

        Raises:
            SchemaValidationError: 验证失败,包含详细错误信息
        """
        # 获取适配当前 schema 的 validator
        validator_cls = jsonschema.validators.validator_for(self._schema)
        validator_cls.check_schema(self._schema)
        validator = validator_cls(self._schema)

        try:
            validator.validate(instance=data)
            return True
        except jsonschema.ValidationError:
            errors = [
                f"路径 '{'.'.join(map(str, err.absolute_path))}': {err.message}"
                for err in validator.iter_errors(data)
            ]
            raise SchemaValidationError(
                f"数据不符合 JSON Schema:\n" + "\n".join(errors),
                errors=errors,
            )

    async def generate(
        self,
        prompt: str,
        max_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """生成结构化输出 (异步)。

        调用 LLM,解析响应,验证 schema。验证失败时自动重试。

        Args:
            prompt: 用户提示词
            max_retries: 覆盖实例的重试次数 (None 使用实例默认值)

        Returns:
            符合 schema 的 dict 数据

        Raises:
            SchemaValidationError: 重试耗尽后仍验证失败
            ParseError: 无法解析 JSON
            RuntimeError: LLM 调用失败
        """
        retries = max_retries if max_retries is not None else self._max_retries
        system_prompt = self._build_system_prompt()

        last_parse_error: Optional[ParseError] = None
        last_validation_error: Optional[SchemaValidationError] = None

        for attempt in range(retries + 1):
            try:
                response = await self._llm_client.chat(
                    system=system_prompt,
                    messages=[{"role": "user", "content": prompt}],
                )

                if not response or not response.content:
                    raise StructuredOutputError("LLM 返回空响应")

                raw = response.content
                data = self._parse_response(raw)

                # Pydantic model 额外验证: 尝试实例化
                if self._pydantic_model:
                    try:
                        model_instance = self._pydantic_model.model_validate(data)
                        data = model_instance.model_dump()
                    except Exception as e:
                        logger.warning(
                            "Pydantic model_validate 失败 (尝试修复): %s", e
                        )
                        # 继续用 jsonschema 验证

                self._validate(data)
                return data

            except ParseError as e:
                last_parse_error = e
                logger.warning(
                    "第 %d/%d 次尝试: JSON 解析失败: %s",
                    attempt + 1,
                    retries + 1,
                    e,
                )
                if attempt < retries:
                    continue
                raise

            except SchemaValidationError as e:
                last_validation_error = e
                logger.warning(
                    "第 %d/%d 次尝试: Schema 验证失败: %s",
                    attempt + 1,
                    retries + 1,
                    e,
                )
                if attempt < retries:
                    continue
                raise

        # 理论上不会到这里 (上面的循环总会 raise 或 return)
        if last_validation_error:
            raise last_validation_error
        if last_parse_error:
            raise last_parse_error
        raise StructuredOutputError("未知错误")

    async def generate_async(
        self,
        prompt: str,
        max_retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """异步生成结构化输出 (别名,等同于 generate)。

        保留此方法以明确标注异步语义。

        Args:
            prompt: 用户提示词
            max_retries: 覆盖实例的重试次数

        Returns:
            符合 schema 的 dict 数据
        """
        return await self.generate(prompt, max_retries=max_retries)
