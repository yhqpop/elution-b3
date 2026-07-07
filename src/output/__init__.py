"""Elution Output — 结构化输出模块。

让 LLM 按 JSON Schema 或 Pydantic model 返回结构化数据。

核心能力:
- JSON Schema draft-07 约束
- Pydantic v2 model 自动转换
- 自动验证 + 失败重试
- 同步/异步双接口

用法:
    from elution.output import StructuredOutput

    output = StructuredOutput(schema=Person, llm_client=client)
    result = await output.generate("提取这段文本中的人物信息")
"""

from .structured import StructuredOutput

__all__ = ["StructuredOutput"]
