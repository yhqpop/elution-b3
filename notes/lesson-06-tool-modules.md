---
title: "第6讲 工具模块实现 — Terminal / File / Search"
tags: [elution, agent, tools, terminal, file, search, registry]
date: 2026-06-25
status: completed
module: src/tools/terminal.py, src/tools/file.py, src/tools/registry.py
links: [[lesson-02-tool-registry], [lesson-05-agent-loop-compression]]
---

# 第6讲: 工具模块实现

## 逆向目标

Hermes 工具模块 (terminal_tool.py 2746行, file_tools.py) + 注册机制。

## 核心发现

### 1. 注册模式 — 注入式注册

Hermes 使用模块级 `registry.register()` 直接调用全局单例。Elution 改为**注入式**:

```python
# 工具模块
def _register(registry: ToolRegistry):
    registry.register(name="terminal", ...)

def get_register_fn():
    return _register

# Registry 初始化
def _load_builtin_tools(self):
    mod = importlib.import_module("tools.terminal")
    register_fn = mod.get_register_fn()(self)
```

优势: 支持多 registry 实例,测试时不污染全局。

### 2. Registry 补全

原 `registry.py` 缺少 `execute()` 和 `get_schemas()` 方法 (agent_loop 依赖):

- `get_schemas()`: 返回 OpenAI function calling 格式
- `execute(tool_calls)`: 批量执行工具调用,支持同步/异步 handler
- 统一异常处理: `{"error": "..."}` JSON 格式

### 3. Terminal 工具 (448行)

**功能**:
- 前台执行 (默认,等待完成,超时保护)
- 后台执行 (返回 session_id,进程表管理)
- PTY 模式 (交互式 CLI)
- 后台进程管理: list/poll/log/wait/kill/write/submit/close

**关键设计**:
- `BackgroundProcessManager`: 进程表,自动清理已完成进程
- 输出截断: 50KB 上限
- 前台超时上限: 600秒,更长需用后台模式
- stderr 合并到 stdout (简化模型输出)

### 4. File 工具 (504行)

**三个子工具**:
- `read_file`: 带行号/分页读取,相似文件建议
- `write_file`: 全量覆写,自动创建目录
- `search_files`: 内容搜索 (regex) + 文件名搜索 (glob)

**关键设计**:
- 输出格式: `LINE_NUM|CONTENT` (与 Hermes 一致)
- 二进制文件检测: 扩展名 + null 字节检查
- 搜索限制: 50 结果上限,5000 行读取上限
- 上下文行: search_files 支持 context 参数

### 5. 安全考量

- 路径展开: `Path.expanduser().resolve()` 防止路径遍历
- 文件大���检查: 100MB 上限
- 命令超时: 防止永久阻塞
- 输出截断: 50KB 上限防止上下文爆炸

## 工具调用全链路

```
用户请求
  └-> AgentLoop.run()
       └-> LLM.chat(tools=registry.get_schemas())
            └-> LLM 返回 tool_calls
                 └-> registry.execute(tool_calls)
                      ├── 解析 JSON arguments
                      ├── 查找 ToolEntry
                      ├── 执行 handler(args)
                      └── 异常捕获 → JSON 格式
                   └-> 结果添加到 conversation_history
                   └-> 回到 LLM.chat() (下一轮)
```

## 注册工具列表

| 工具 | toolset | 功能 |
|------|---------|------|
| terminal | terminal | Shell 命令执行 + 后台进程管理 |
| read_file | file | 文件读取 (带行号/分页) |
| write_file | file | 文件写入 (全量覆写) |
| search_files | file | 内容/文件名搜索 |

## 代码变更

- `registry.py`: 254行 → 313行 (+59行 execute/get_schemas/_load_builtin_tools)
- `terminal.py`: 新增 448行
- `file.py`: 新增 504行

## 下一步

工具模块已打通 registry → dispatch 全链路。剩余方向:
- 端到端集成测试
- Multi-Agent 协调模块
- Patch 工具 (文件精确编辑)
