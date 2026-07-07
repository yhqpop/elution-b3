---
title: "第2讲：记忆系统与工具注册中心"
date: 2026-06-24
tags:
  - elution
  - lesson-02
  - memory
  - tool-registry
  - persistence
phase: 1
---

# 第2讲：记忆系统与工具注册中心

## 逆向目标

深度拆解 Hermes 的记忆持久化机制与工具注册架构，理解双态分离、原子写入和注入式注册。

## 记忆系统 (MemoryStore)

### 双态分离架构

Hermes 记忆系统的核心创新是 **双态分离**：

```
会话开始:
  ├── 快照 (frozen) — 冻结当前记忆状态，注入系统提示
  │     └── 全程不变 → 保持 prefix cache 稳定 → token 缓存命中
  └── 活态 (live) — 随工具调用实时更新
        └── 立即持久化到磁盘
```

**关键权衡**：用户本轮写入的记忆要下一轮才"生效"于模型上下文，但换来的是 token 缓存命中，大幅降低后续调用的 token 消耗。

### 字符预算 (非 token 预算)

```python
ENTRY_DELIMITER = "\n§\n"

memory_char_limit = 2200   # 环境/项目笔记
user_char_limit = 1375     # 用户偏好
```

为什么用字符数而非 token 数：
- 与模型无关（切换模型不需要重新计算）
- 计算成本低（O(1) 字符串长度 vs O(n) tokenization）
- 足够精确（字符数与 token 数高度相关）

预算预检逻辑：
```python
new_entries = entries + [content]
new_total = len(ENTRY_DELIMITER.join(new_entries))
if new_total > limit:
    return {"success": False, "error": "Memory at X/Y chars. Adding this would exceed limit."}
```

### 原子写入

```python
def _write_file(path, entries):
    # 写入临时文件
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), ...)
    with os.fdopen(fd, "w") as f:
        f.write(content)
    # 原子替换
    os.replace(tmp_path, str(path))
```

设计理由：
- 写入中断时不会破坏现有数据
- 并发安全（临时文件不干扰读取）
- 跨平台兼容（Windows 也支持 os.replace）

### 子串匹配（LLM 友好）

```python
def replace(self, target, old_text, new_content):
    matches = [(i, e) for i, e in enumerate(entries) if old_text in e]
```

为什么不用 ID：
- 模型不擅长记住随机 UUID
- 子串匹配对 LLM 直观："项目根目录"就能定位条目
- 代价：old_text 必须足够独特，多匹配时拒绝操作

### 批量操作 (apply_batch)

```python
def apply_batch(self, target, operations):
    working = list(self._entries_for(target))
    for op in operations:
        if op["action"] == "add":
            working.append(content)
        elif op["action"] == "replace":
            working[idx] = new_content
        elif op["action"] == "remove":
            working.pop(idx)
    # 最终预算检查（只看结果）
    if final_total > limit:
        return {"success": False, ...}
```

解决的核心问题：
- 旧流程：remove → add，两个独立调用，每次都要发送完整上下文
- 新流程：一个调用完成所有操作，只检查最终结果
- 支持"先加后减"，只要最终不超限

### 安全扫描

```python
# 写入时扫描注入/提示注入模式
# 命中则在快照中替换为 [BLOCKED: ...]
# 活态保留原文，用户仍可见并手动删除
```

### 外部漂移检测

```python
# 写入前检测磁盘文件是否被外部工具修改
# 发现漂移 → 生成 .bak.<timestamp> 快照 → 拒绝写入
# 防止静默数据丢失
```

## 工具注册中心 (ToolRegistry)

### 注入式注册架构

```python
class ToolRegistry:
    def __init__(self):
        self._tools = {}
        self._schemas = {}

    def register(self, name, fn, description, parameters, toolset="default"):
        self._tools[name] = {
            "fn": fn,
            "description": description,
            "parameters": parameters,
            "toolset": toolset,
        }

    def get_schemas(self):
        """返回 OpenAI 兼容的工具 schema 列表"""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": info["description"],
                    "parameters": info["parameters"],
                },
            }
            for name, info in self._tools.items()
        ]

    async def execute(self, tool_calls):
        """执行工具调用，返回结果列表"""
        results = []
        for call in tool_calls:
            fn = self._tools[call["function"]["name"]]["fn"]
            args = json.loads(call["function"]["arguments"])
            result = await fn(**args)
            results.append({
                "tool_call_id": call["id"],
                "content": str(result),
            })
        return results
```

### 自注册模式

```python
def get_register_fn():
    """暴露给 ToolRegistry 的工厂函数"""
    def register(registry):
        registry.register("terminal", terminal_fn, ...)
        registry.register("read_file", read_file_fn, ...)
    return register
```

每个工具模块暴露 `get_register_fn()`，Registry 自动发现并注册：

```python
builtin_modules = [
    ("src.tools.terminal", "get_register_fn"),
    ("src.tools.file", "get_register_fn"),
    ("src.tools.patch", "get_register_fn"),
    ("src.tools.web_search", "get_register_fn"),
]
```

### AST 自动发现

```python
def scan_tools(module_path):
    """使用 AST 扫描模块，自动发现 @tool 装饰器"""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call):
                    if decorator.func.id == "tool":
                        yield node.name, node
```

## MemoryManager 适配层

```python
class MemoryManager:
    """适配层 — 连接 AgentLoop 和 MemoryStore"""

    def prefetch(self, user_message):
        """检索相关记忆"""
        snapshot = self.store.get_snapshot()
        return self._build_context(snapshot)

    def sync(self, user_message, assistant_response):
        """同步记忆"""
        # 将对话结果写入 Obsidian / 日志
        pass
```

## 关键设计决策

1. **双态分离** — 快照稳定 + 活态实时，优化 prefix cache
2. **字符预算** — 模型无关、计算高效
3. **原子写入** — 临时文件 + os.replace，中断安全
4. **子串匹配** — LLM 友好，无需记住随机 ID
5. **批量操作** — 原子性，最终预算检查
6. **注入式注册** — 不依赖全局单例，支持多实例
7. **自注册模式** — 工具模块自主暴露，Registry 自动发现

## 文件清单

| 文件 | 行数 | 用途 |
|------|------|------|
| src/memory/memory_store.py | 434 | 持久化存储 + 双态分离 |
| src/memory/memory_manager.py | — | 适配层 (prefetch/sync) |
| src/tools/registry.py | — | 注入式工具注册表 |

## 下一步

- lesson-03: Prompt 构建器详解
- lesson-04: 上下文压缩器三步策略
