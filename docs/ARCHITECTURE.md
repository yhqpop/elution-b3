# Elution B3 架构文档

## 核心架构

```
AgentRuntime
  ├── 工具注册表    — 工具生命周期管理
  ├── 系统提示构建  — 三层架构（stable/context/volatile）
  ├── 对话压缩      — 滑动窗口 + LLM 摘要
  ├── 环境感知      — 平台/内存/磁盘自动检测
  └── 记忆管理      — SQLite 持久化 + RAG 检索

EvolutionEngine
  ├── CodeEvolution          — AST 级遗传进化
  ├── EvolutionaryOptimizer  — 参数遗传优化
  ├── FitnessBenchmark       — 代码健康度基准
  ├── TaskBenchmark          — 任务能力基准
  ├── TestGenerator          — 自动测试生成
  ├── MetaMonitor            — 安全网（不可修改）
  ├── BackgroundEvolution    — 后台 LLM 驱动进化
  └── ModelTuner             — 模型能力探测与参数调优

ProactiveEngine
  ├── 进化完成触发(0.9)       — 后台进化有结果时主动汇报
  ├── 健康度变化触发(0.8)     — 健康度下降时告警
  ├── 洞察队列触发(0.7)       — 有积压进化洞察时提醒
  ├── Git 变更触发(0.5)       — 检测到未提交变更时提醒
  ├── 环境状态触发(0.4)       — 磁盘空间不足时提醒
  ├── 空闲提醒(0.2)           — 长时间无输入时自然问候
  └── LLM 选项注册            — 解析回复中的 [1][2] 供序号选择

REPL（交互式命令行）
  ├── 20+ / 命令
  ├── Tab 补全
  ├── 工具调用实时显示
  ├── 主动建议系统
  ├── 自然呼吸延迟
  ├── 主动引擎检查 — 显示 >>> 前检测 ProactiveEngine
  ├── 序号选择拦截 — 输入 1/2/3 映射为命令或 LLM 输入
  └── 静默/唤醒    — /silent 暂停主动，/wake 恢复
```

## 进化子系统

### AST 代码进化 (`code_evolution.py`)

在 Python AST 层面运行遗传算法。

**变异算子**（6 种）：
- `try_wrap` — 为函数添加 try-except
- `add_logging` — 函数入口/出口添加 debug 日志
- `guard_args` — 参数 None 检查
- `loop_transform` — for ↔ while 互转
- `add_annotations` — 添加类型注解
- `refactor_comprehension` — list ↔ for 互转

**交叉策略**（3 种）：
- `function_swap` — 交换函数实现
- `block_swap` — 交换内部逻辑块
- `line_mix` — 交错混合行

### 参数进化 (`evolutionary_optimizer.py`)

9 维基因空间：temperature / max_tokens / reasoning_mode / compression_threshold / context_awareness / tool_call_frequency / error_recovery_level / exploration_rate / verbosity

### 任务能力基准 (`task_benchmark.py`)

30 个标准化任务，5 维度：编程(8) / 推理(6) / 工具使用(6) / 安全(5) / 上下文(5)

### 模型调优 (`model_tuner.py`)

- 已知模型库匹配（qwen/gpt/claude 等上下文窗口和 max_tokens）
- Ollama `/api/show` API 探测
- 自动调整：max_turns / max_tokens / temperature

### 主动建议 (`suggestion.py`)

对话后分析上下文，7 种触发模式：遇错误、问方法、提性能、问概念、完成任务、进化相关、长期无建议

### 主动交互 (`proactive_engine.py`)

6 层触发器 + LLM 选项注册，优先级排序，冷却控制，静默模式。

```
ProactiveEngine.check()
  ├── 静默模式? → 返回 None
  ├── 冷却中?   → 返回 None
  ├── 频率限制? → 返回 None
  ├── 遍历 6 个触发器 → 选最高优先级
  ├── 去重检查  → 重复则不展示
  ├── 存储事件  → 供序号选择
  └── 返回事件  → REPL 显示
```

## 安全体系

```
代码修改 →  AST 语法检查 → SelfCodeModifier 危险模式检测
        → 模块导入检查 → FitnessBenchmark 差分
                                              ↓
                                        适应度 ≥ 原版？ → 保留
                                              ↓ (否)
                                        自动回滚
```

**不可修改的安全网**：meta_monitor / security_override / evolution_engine / self_code_modifier / code_evolution 等 13 个模块

**验证系统**：`_run_verification()` 三层流水线：
1. Layer 1 — 语法和编译检查（py_compile）
2. Layer 2 — 模块导入完整性检查
3. Layer 3 — 适应度基准差分（可用时）

**线程安全**：所有共享状态通过 `threading.Lock` 保护

## 数据持久化

`~/.elution/` 目录存储所有进化数据，跨会话不丢失。

## 进化频率

| 进化方式 | 频率 | 是否调 LLM |
|---|---|---|
| 自动代码进化 | 每 5 分钟 | 否（AST 操作） |
| 后台进化 | 每 30 分钟 | 是（1 轮） |
| 参数遗传优化 | 每 5 轮进化 | 否（本地计算） |
