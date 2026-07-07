---
title: "第25讲：会话持久化 — 状态快照与跨会话恢复"
date: 2026-06-25
tags:
  - elution
  - lesson-25
  - session
  - persistence
  - recovery
phase: 6a
---

# 第25讲：会话持久化

## 核心目标

逆向 Hermes 的 session_store.py + conversation_session.py，实现会话状态的磁盘持久化与跨会话恢复。

## 逆向分析

### Hermes 会话管理架构

1. **会话目录**: ~/.hermes/sessions/<session_id>/
2. **三文件结构**:
   - state.json — 当前状态快照 (原子写入 ~ → os.replace)
   - history.jsonl — 追加式轮次日志 (每轮一行 JSON)
   - metadata.json — 会话元数据 (ID, 标题, 标签, 时间)
3. **恢复策略**: 加载最近状态快照 → 回放增量历史 → 重建压缩器状态
4. **REPL 命令**: /session list / /session reload / /session delete

### 关键设计决策

- **原子写入**: 先写 .tmp 后缀临时文件，再用 os.replace() 原子替换，防止断电/崩溃导致数据损坏
- **追加式历史**: JSONL 格式，每轮追加一行，支持增量恢复（不覆盖全量）
- **历史截断**: MAX_HISTORY_MESSAGES = 500，防止状态文件无限增长
- **线程安全**: threading.RLock 保护并发读写

## 实现模块

```
src/core/session.py
├── SessionMetadata     — 会话元数据 (ID, 标题, 标签, 计数, 模型)
├── SessionState        — 会话状态快照 (历史 + 压缩器状态 + 系统提示)
└── SessionManager      — CRUD + 原子写入 + 恢复
```

### SessionMetadata

- session_id: UUID hex 前16位
- title / tags / model_name: 用户标注
- created_at / last_updated: ISO 8601 时间戳
- turn_count / message_count: 自动递增
- to_dict() / from_dict(): JSON 序列化/反序列化

### SessionState

- history: 对话历史消息列表
- compressor_summary: 上一次 LLM 摘要文本
- compressor_count: 已执行压缩次数
- system_prompt: 缓存的系统提示
- truncate_history(max_messages): 防止无限增长

### SessionManager

```python
# 创建
sid = manager.create(title="研究任务", tags=["work"])

# 保存
state = manager.capture_from_loop(sid, agent_loop)
manager.save_state(sid, state)

# 追加轮次
manager.append_turn(sid, user_msg, assistant_reply, tool_calls=...)

# 恢复
manager.resume_to_loop(sid, agent_loop)  # 直接注入 AgentLoop

# 管理
sessions = manager.list_sessions(sort_by="last_updated")
manager.delete_session(sid)
manager.update_title(sid, "新标题")
```

## 磁盘格式

```
~/.elution/sessions/
└── <session_id>/
    ├── state.json      — JSON 状态快照 (原子写入)
    ├── history.jsonl   — JSONL 追加式日志
    └── metadata.json   — 会话元数据
```

## 与 AgentLoop 集成

```python
# 从 AgentLoop 捕获状态
state = SessionState(
    history=list(agent_loop.conversation_history),
    compressor_summary=agent_loop.compressor._previous_summary,
    compressor_count=agent_loop.compressor.compression_count,
    system_prompt=agent_loop.system_prompt,
)

# 恢复到 AgentLoop
agent_loop.conversation_history = state.history
agent_loop.compressor._previous_summary = state.compressor_summary
```

## 测试覆盖

- 41/41 全绿
- 覆盖: 创建、保存、恢复、截断、原子写入、并发、元数据 CRUD

## 关键代码

### 原子写入
```python
@staticmethod
def _atomic_write_json(path: Path, data: Dict[str, Any]):
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(path))
```

### 追加式轮次日志
```python
turn_entry = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "user": user_message,
    "assistant": assistant_reply,
    "tool_calls": tool_calls or [],
}
with open(history_file, "a", encoding="utf-8") as f:
    f.write(json.dumps(turn_entry, ensure_ascii=False) + "\n")
```

## 踩坑记录

1. **状态截断时机**: 在 save_state 时截断而非 append_turn 时，避免截断中间历史
2. **压缩器状态跨进程不共享**: 只能序列化摘要文本，不能序列化压缩器对象本身
3. **空历史恢复**: load_state 返回 None 时，AgentLoop 应保持初始状态而非崩溃

## 逆向来源

- Hermes: session_store.py (会话目录管理 + 原子写入)
- Hermes: conversation_session.py (状态快照 + 恢复逻辑)
- Hermes: REPL session 命令 (list/reload/delete)

[[lesson-24-skill-system]] → [[lesson-25-session-persistence]] → [[lesson-26-skill-agentloop-integration]]
