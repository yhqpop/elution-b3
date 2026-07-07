---
title: "第23讲 完整 E2E 测试套件"
date: 2026-06-25
tags: [elution, note, lesson-23]
---

# 第23讲 完整 E2E 测试套件

## 学习目标

编写覆盖全链路的端到端集成测试，验证各模块组合后的正确性。

## 核心问题

单元测试只验证单个模块，无法捕获模块交互中的 bug。E2E 测试填补了 L19 (基础集成) 和生产环境之间的空白。

## 测试设计模式

### 1. 真实 API 适配

不是猜测 API，而是通过 `python3 -c` 和 `inspect.signature` 确认真实签名后再写测试：

```python
from src.config import load_yaml_config, ElutionConfig
yaml_dict = load_yaml_config(path)  # 不是 ElutionConfig(path)
cfg = ElutionConfig(yaml_dict)
```

### 2. Mock 与真实混合

- LLM: MockLLMClient (预定义响应序列)
- 工具: 真实 ToolRegistry + 自定义 handler
- 记忆: 临时文件 + 真实 MemoryManager
- 配置: 真实 YAML 文件

### 3. 阈值测试

压缩测试需要精确计算 token 数超过阈值：

```
context_length=16384, threshold=0.50 → 阈值=13925 tokens
→ 40 轮 x 1200 字符 = 21680 tokens > 13925 ✓
```

### 4. 错误注入

部分失败 LLM: 在响应序列中插入 Exception，验证容错。

```python
class PartialFailLLM:
    async def chat(self, messages, ...):
        resp = self.responses[self.idx]
        self.idx += 1
        if isinstance(resp, Exception):
            raise resp
        return resp
```

## 调试经验

| 问题 | 原因 | 修复 |
|------|------|------|
| ElutionConfig(path) 报错 | 构造函数需要 dict, 不是 path | `load_yaml_config(path)` → `ElutionConfig(dict)` |
| MemoryManager.save() 不存在 | 方法叫 `add(target, content)` | 改用 `add()` + `sync()` |
| ToolRegistry.execute() 同步调用 | `execute` 是 async | `await registry.execute([...])` |
| 工具 handler 签名不匹配 | handler 接收 `args` 位置参数, 不是 kwargs | `def handler(args)` |
| 压缩未触发 | 填充数据不够阈值 | 增加到 40 轮 x 1200 字符 |

## 逆向来源

- Hermes: `tests/` 目录结构 (模块级 + 集成)
- 测试分层: unit (单模块) → e2e (全链路) → integration (外部依赖)
