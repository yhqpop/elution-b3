# 第三讲: 提示构建器 — 智能体的"信息装配线"

## 核心问题

你已经有:
- 核心循环 (`AgentLoop`) — 知道怎么转
- 记忆系统 (`MemoryStore`) — 知道存什么
- 工具注册 (`ToolRegistry`) — 知道用什么

**缺少的是: 怎么把信息喂给模型。**

提示构建器是智能体的"信息装配线"——它决定哪些模块的信息进入模型视野、按什么顺序、在什么条件下注入。

## Hermes 源码分析

### 1. 三提示分层架构 (system_prompt.py)

Hermes 的系统提示不是平铺的字符串，而是 **三层结构**，按缓存友好性排序:

```
┌─────────────────────────────────────────────────┐
│  STABLE (稳定层)                                 │
│  - 身份 (SOUL.md 或 DEFAULT_IDENTITY)           │
│  - 工具行为指导 (记忆/技能/Kanban/工具执行)      │
│  - 技能索引 (build_skills_system_prompt)         │
│  - 环境提示 (WSL/容器/远程后端)                   │
│  - 模型家族特定指导 (GPT/Gemini 差异化)          │
│  - 平台提示 (Telegram/Discord/CLI 差异化)        │
│  → 整个会话期间不变, 保持 prefix cache 命中      │
├─────────────────────────────────────────────────┤
│  CONTEXT (上下文层)                              │
│  - 项目上下文文件 (AGENTS.md / CLAUDE.md)        │
│  - 调用方提供的 system_message                   │
│  → 跨会话可能变化, 但会话内稳定                  │
├─────────────────────────────────────────────────┤
│  VOLATILE (易变层)                               │
│  - 记忆快照 (memory store format_for_system)    │
│  - 用户画像 (USER.md)                            │
│  - 时间戳/Session ID/模型名                      │
│  → 每会话变化, 永远不被缓存                      │
└─────────────────────────────────────────────────┘
```

**关键设计决策**: 系统提示整个会话只构建一次 (`agent._cached_system_prompt`)。压缩上下文时才会重建。这是利用上游模型提供商的 prefix cache 机制——稳定层在前面的 token 永远不会被重新计费。

### 2. 条件注入机制 (prompt_builder.py)

不是所有指导文本都对所有模型有用。Hermes 采用 **按需注入**:

- **工具感知**: `if "memory" in agent.valid_tool_names: 注入 MEMORY_GUIDANCE`
- **模型家族感知**: GPT 注入 `OPENAI_MODEL_EXECUTION_GUIDANCE`（反幻觉、工具坚持）；Gemini 注入 `GOOGLE_MODEL_OPERATIONAL_GUIDANCE`（绝对路径、简洁性）
- **平台感知**: 20+ 个平台各有专属提示（Telegram 用 Markdown、WhatsApp 不用、CLI 纯文本）
- **配置控制**: 用户可以通过 `config.yaml` 开关某些指导块（`tool_use_enforcement`, `task_completion_guidance`, `parallel_tool_call_guidance`）

### 3. 技能索引构建 (build_skills_system_prompt)

技能索引是提示中最重的部分之一。Hermes 用 **双层缓存** 优化:

**Layer 1**: 进程内 LRU 缓存 (最多8条)
- 键: `(skills_dir, external_dirs, tools, toolsets, platform, disabled, compact_cats)`
- 同一会话中相同参数直接返回缓存

**Layer 2**: 磁盘快照 (`.skills_prompt_snapshot.json`)
- 包含: mtime/size manifest + 解析后的技能元数据
- 校验: manifest 与磁盘实际文件对比，任何文件变动就失效
- 跨进程重启复用，避免每次冷启动都扫描文件系统

**条件过滤**:
- `fallback_for_toolsets`: 当主工具存在时隐藏备用技能
- `requires_tools`: 当依赖工具不存在时隐藏
- `platforms`: 技能声明的适用平台
- `compact_categories`: 专注模式下降权非核心分类（只留名字，去描述）

### 4. 上下文文件加载与安全

**优先级加载** (首个匹配即止):
1. `.hermes.md` / `HERMES.md` (向上走到 git root)
2. `AGENTS.md` / `agents.md` (仅 cwd)
3. `CLAUDE.md` / `claude.md` (仅 cwd)
4. `.cursorrules` + `.cursor/rules/*.mdc` (仅 cwd)

**安全扫描**: 所有上下文文件注入前经过 `_scan_context_content()` → 调用 `threat_patterns.py` 检测 prompt injection / promptware / role-play hijack。命中则整文件替换为 `[BLOCKED]` 占位符。

**截断策略**: 超过 `CONTEXT_FILE_MAX_CHARS` (默认20K, 大模型动态扩展到窗口×6%) 时，保留头部70% + 尾部20%，中间放 `[...truncated...]` 标记。

### 5. 环境探测 (build_environment_hints)

- **本地后端**: 直接读取主机 OS、$HOME、cwd
- **远程后端** (docker/modal/ssh): 主机信息被抑制，改为在容器内执行探测命令
  `printf 'os=%s\nkernel=%s\nhome=%s\ncwd=%s\nuser=%s\n' ...`
- **缓存**: 探测结果缓存到 `_BACKEND_PROBE_CACHE`，进程级别复用

### 6. 关键设计模式总结

| 模式 | 用途 | Hermes 实现 |
|------|------|-------------|
| 三态分离 | 缓存优化 | Stable/Context/Volatile 三层 |
| 条件注入 | Token 节省 | 模型/工具/平台/配置门控 |
| 双层缓存 | 启动速度 | LRU + 磁盘快照带 manifest 校验 |
| 优先级加载 | 兼容生态 | HERMES.md > AGENTS.md > CLAUDE.md |
| 安全扫描 | 防注入 | 统一 threat_patterns 库 |
| 动态截断 | 上下文预算 | 按模型窗口比例缩放 |
| 环境探测 | 多后端兼容 | 本地直读 vs 远程命令探测 |

## 架构洞察

**提示构建器是智能体的"中央调度器"**: 它不执行任何操作，但决定了模型看到什么、按什么优先级、在什么上下文中。它是所有子系统（记忆、工具、技能、环境）的交汇点。

**Prefix cache 意识是贯穿始终的设计原则**: 每一块文本的位置都经过精心设计——稳定的在前、易变的在后——直接关联到 API 调用的 token 成本。这不是功能需求，而是经济需求。
