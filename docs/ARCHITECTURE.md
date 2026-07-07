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
  ├── CodeEvolution      — AST 级遗传进化
  ├── EvolutionaryOptimizer — 参数遗传优化
  ├── FitnessBenchmark   — 代码健康度基准
  ├── TaskBenchmark      — 任务能力基准
  ├── TestGenerator      — 自动测试生成
  ├── MetaMonitor        — 安全网（不可修改）
  ├── BackgroundEvolution — 后台 LLM 驱动进化
  └── ModelTuner          — 模型能力探测与参数调优

REPL（交互式命令行）
  ├── 15+ / 命令
  ├── Tab 补全
  ├── 工具调用实时显示
  ├── 主动建议系统
  └── 自然呼吸延迟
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

## 安全体系

```
变异 → AST 语法检查 → py_compile → pytest → FitnessBenchmark
                                              ↓
                                        适应度 ≥ 原版？ → 加入种群
                                              ↓ (否)
                                        自动回滚
```

**不可修改的安全网**：meta_monitor / security_override / evolution_engine / self_code_modifier / code_evolution 等 13 个模块

## 数据持久化

`~/.elution/` 目录存储所有进化数据，跨会话不丢失。

## 进化频率

| 进化方式 | 频率 | 是否调 LLM |
|---|---|---|
| 自动代码进化 | 每 5 分钟 | 否（AST 操作） |
| 后台进化 | 每 30 分钟 | 是（1 轮） |
| 参数遗传优化 | 每 5 轮进化 | 否（本地计算） |
