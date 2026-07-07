# Lesson 29: CLI Display Fixes & Memory Behavior Alignment

**日期**: 2026-07-02
**状态**: ✅ 完成

## 修改的文件

| 文件 | 变更 |
|------|------|
| `src/repl.py` | thinking_callback 改为静默 |
| `src/core/agent_loop.py` | 删除 5 处 `memory.sync()` 自动调用 |

## 测试状态

无新增测试。纯行为调整，不影响现有测试。

## 下一步

无明确下一步，等待 Hermes 官方更新或用户新需求。
