---
title: "第29讲：真实 LLM 端到端联调 — 全链路集成验证"
date: 2026-06-25
tags:
  - elution
  - lesson-29
  - e2e
  - real-llm
  - integration
  - qwen
phase: 8a
---

# 第29讲：真实 LLM 端到端联调

## 核心目标

用真实 LLM (Qwen3.6-27B via Ollama) 验证完整链路：AgentLoop → OpenAIClient → LLM → 技能匹配 → 会话持久化 → 跨会话恢复。

## 逆向分析

### Hermes E2E 测试模式

1. **真实模型联调**: 不在 MockLLM 上止步，用真实模型验证端到端行为
2. **跳过机制**: LLM 不可达时 pytest.skip，不阻塞 CI
3. **模块级 fixture**: LLM 客户端复用，减少连接开销

### Qwen3.6-27B 特殊行为

- reasoning 模型: 大量 token 消耗在 reasoning 字段
- max_tokens 需 ≥ 1024 (256 不够)，否则 content 被截断为空
- 返回结构: content + reasoning + usage + finish_reason

## 测试模块

```
tests/test_e2e_real_llm.py  (478行, 12个测试)
├── TestRealLLMConnectivity       — 3个连通性测试
├── TestAgentLoopRealLLM          — 2个 AgentLoop+LLM 联调
├── TestSkillIntegrationRealLLM   — 2个技能系统+LLM 联动
├── TestSessionPersistenceRealLLM — 2个会话持久化+LLM
├── TestTemplateEngineRealLLM     — 2个模板引擎+LLM
└── TestFullEndToEnd              — 1个完整流水线
```

### 1. 连通性测试 (3个)

```python
test_basic_chat — 基础聊天, 验证 content/reasoning/usage 返回
test_streaming  — 流式输出验证, 逐 chunk 收集
test_summarize  — 摘要功能验证
```

关键发现: reasoning 模型会消耗大量 token 在推理字段，content 可能很简短。

### 2. AgentLoop + 真实 LLM (2个)

```python
test_single_turn — 单轮问答, 验证关键词匹配
test_conversation_memory — 多轮对话记忆, 第二轮引用第一轮内容
```

验证链路: 用户消息 → AgentLoop.run() → OpenAIClient → LLM → 结果返回

### 3. 技能系统 + 真实 LLM (2个)

```python
test_skill_match_inject — 技能匹配和上下文注入
test_skill_with_real_llm — 技能上下文驱动 LLM 回答
```

验证链路: 用户消息 → SkillContextInjector.get_context() → 增强 prompt → LLM → 回答

### 4. 会话持久化 + 真实 LLM (2个)

```python
test_save_and_resume — 保存会话 → 恢复 → 能回忆之前信息
test_session_list_and_metadata — 会话管理 CRUD
```

验证链路: 对话 → save_loop() → 新 AgentLoop → resume_to_loop() → 继续对话

### 5. 模板引擎 + 真实 LLM (2个)

```python
test_template_system_prompt — 模板渲染系统提示 → 驱动 LLM
test_template_with_skill_context — 模板中包含技能上下文
```

验证链路: Jinja2 模板 → 渲染系统提示 → LLM 按提示回答

### 6. 完整端到端 (1个)

```python
test_full_pipeline:
  用户提问 → 技能匹配 → LLM 回答 → 保存 → 恢复继续
```

## 测试架构

```python
@pytest.fixture(scope="module")
def llm_client():
    return OpenAIClient(
        model="qwen3.6-27b",
        api_key="ollama",
        base_url="http://10.80.141.229:9191/v1",
        max_tokens=1024,  # 关键: 256 不够
        temperature=0.1,
    )

@pytest.fixture(scope="module")
async def llm_available(llm_client):
    try:
        resp = await llm_client.chat(messages=[{"role": "user", "content": "说: OK"}])
        return resp.content is not None
    except Exception:
        return False

# 每个测试检查
if not llm_available:
    pytest.skip("本地 LLM 不可达")
```

## 关键发现与踩坑

1. **max_tokens 必须 1024**: Qwen3.6-27B 是 reasoning 模型，大量 token 在 reasoning 字段，content 容易被截断
2. **AgentLoop.run() 返回 str 不是 dict**: 直接返回文本，不是结构化响应
3. **必须用 llm_client= 参数构造 AgentLoop**: 否则使用默认 MockLLM
4. **pytest-asyncio 下不能用 asyncio.get_event_loop().run_until_complete()**: event loop 冲突，直接用 await
5. **模块级 fixture 复用**: scope="module" 避免每个测试都重新连接 LLM

## 完整验证矩阵

| 链路环节 | 测试数 | 状态 |
|----------|--------|------|
| LLM 连通性 | 3 | ✓ |
| AgentLoop + LLM | 2 | ✓ |
| 技能系统 + LLM | 2 | ✓ |
| 会话持久化 + LLM | 2 | ✓ |
| 模板引擎 + LLM | 2 | ✓ |
| 完整端到端 | 1 | ✓ |
| **总计** | **12** | **✓ 全绿** |

## 逆向来源

- Hermes: test_e2e_real_llm.py 测试模式
- Hermes: fixture 复用 + 跳过机制
- Hermes: reasoning 模型 token 管理

[[lesson-28-deployment]] → [[lesson-29-e2e-real-llm]]
