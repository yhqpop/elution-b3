# Elution B3 — 自我进化的 AI Agent 框架

> **真正的自我进化**：系统在 AST 层面运行遗传算法，根据实际模型能力自动调优，无人值守持续迭代。
> 与用户交互是第一要务——所有进化在后台静默运行，不干扰对话，实时显示进度。

---

## 快速开始

```bash
# 1. 安装依赖
pip install httpx beautifulsoup4 pyyaml

# 2. 配置模型（首次）
python3 setup_config.py

# 3. 启动
python3 main.py

# 快速测试（无需 LLM）
python3 main.py --mock
```

---

## 概述

Elution B3 是一个**元编程智能体系统**，核心是持续自我改进。

- **代码级进化** — 遗传算法在 Python AST 层面操作源码（6 变异算子 + 3 交叉策略）
- **参数级进化** — 9 维基因空间遗传算法搜索最优推理配置
- **模型自适应** — 自动探测模型上下文窗口、max_tokens 等能力边界并调优参数
- **主动建议** — 对话后根据上下文抛出建议，不再是"你问我答"
- **完全无人值守** — 启动后 `/fullauto` 一键开始全套进化

### 能力矩阵

| 能力 | 说明 |
|---|---|
| 交互式对话 | 流式/普通输出，工具调用实时显示进度，0.3-1s 自然呼吸延迟 |
| AST 级遗传进化 | 6 变异算子（try_wrap/add_logging/guard_args/loop_transform/annotations/comprehension） |
| 参数遗传优化 | 9 维基因空间，锦标赛选择，均匀/单点/平均交叉 |
| 模型自适应 | 自动探测上下文窗口、max_tokens，动态调整 max_turns/temperature |
| 任务能力评测 | 30 个标准化任务，5 维度评分（编程/推理/工具/安全/上下文） |
| 无人值守进化 | 代码进化每 5 分钟、后台进化每 30 分钟自动运行 |
| 主动建议系统 | 7 种触发模式，对话后自动抛出建议和关心 |
| 用户身份记忆 | 自动识别"用户称呼/我叫/身份"并跨会话持久化 |
| 安全网防护 | 元监控器不可修改，频率控制，振荡检测 |

---

## 命令手册

所有命令在 `>>>` 提示符下输入，支持 Tab 补全。

### 基础命令

| 命令 | 说明 |
|---|---|
| `/` 或 `/help` | 显示所有命令 |
| `/exit` | 退出 |
| `/reset` | 重置对话历史 |
| `/stats` | 会话统计 |
| `/memory` | 记忆快照 |

### 无人值守进化（推荐）

| 命令 | 说明 |
|---|---|
| **`/fullauto`** | **一键启动全套自我进化（模型调优 + 代码进化 + 后台进化）** |
| `/fullstop` | 停止全套进化 |

### 进化管理

| 命令 | 说明 |
|---|---|
| `/status` | 进化引擎状态（代数/健康度/线程状态） |
| `/codestatus` | 代码进化种群状态（基因数/变体数/运行状态） |
| `/fitness` | 代码健康度基准（8 维度） |
| `/bench` | Agent 任务能力基准（30 个任务） |
| `/tune` | 探测模型能力并自动调优配置参数 |
| `/evolve` | 触发一次完整进化闭环 |

### 后台进化控制

| 命令 | 说明 |
|---|---|
| `/autocode` | 启动自动代码进化（每 5 分钟） |
| `/autocodestop` | 停止 |
| `/bg` | 启动后台 LLM 驱动进化 |
| `/bgstop` | 停止 |
| `/bgstatus` | 后台状态详情 |
| `/bgchanges [N]` | 最近 N 次修改 |
| `/codeevo` | 手动跑一代代码进化 |

### 其他

| 命令 | 说明 |
|---|---|
| `/auto [N]` | 自主模式 N 秒一轮 |
| `/interactive` | 切回交互模式 |
| `/rollback` | 回滚最近进化修改 |
| `/reflect` | 系统自我反思 |

---

*架构参考：[Hermes Agent](https://github.com/NousResearch/Hermes) (MIT)，基于架构研究清洁实现。详见 [ATTRIBUTION.md](ATTRIBUTION.md)。*

## 自我进化架构

```
/fullauto
  ├── 模型自动调优 ── 探测上下文/输出限制，配置适配
  ├── 自动代码进化 ── 每 5 分钟，AST 变异/交叉/选择
  └── 后台进化     ── 每 30 分钟，LLM 驱动参数调优
```

**自动代码进化**：随机选 5+ 基因 → AST 变异/交叉 → 语法检查 → 适应度基准 → 加入种群

**后台进化**：LLM 生成计划 → 执行（改代码/调参数/改 prompt）→ 验证 → 回滚

**模型自适应**：`/tune` 探测模型名 + API → 匹配已知模型库 → 调整 max_turns/max_tokens/temperature

---

## 数据目录

进化数据存储在 `~/.elution/`：

```
~/.elution/
├── config.yaml              # 用户配置
├── evolution.log            # 进化日志
├── fitness_history.json     # 代码健康度历史
├── task_benchmark_history.json  # 任务能力历史
├── code_population.json     # AST 进化种群
├── strategies.json          # 推理策略数据
├── memory.db                # 持久化记忆
├── backups/                 # 代码修改备份
└── assessment_history.json  # 自主评估历史
```
