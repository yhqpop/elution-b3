# Elution B3 用户手册

## 启动

```bash
# 首次使用请先运行配置助手
python3 setup_config.py

# 然后只需:
python3 main.py

# 快速测试（无需 LLM）
python3 main.py --mock

# 查看帮助
python3 main.py --help
```

---

## 命令大全

所有命令在 `>>>` 提示符下输入，支持 Tab 补全。

### 基础命令

| 命令 | 说明 |
|---|---|
| `/` 或 `/help` | 显示所有可用命令 |
| `/exit` | 退出 |
| `/reset` | 重置对话历史 |
| `/stats` | 会话统计（消息数 / Token / 压缩次数） |
| `/memory` | 记忆快照 |

### 进化状态

| 命令 | 说明 |
|---|---|
| `/status` | 进化引擎状态（模式/代数/健康度/代码进化线程状态） |
| `/codestatus` | 代码进化种群（运行状态🟢/🔴、基因数、变体数、最优适应度） |
| `/fitness` | 代码健康度基准（8 维度评分 + 趋势） |
| `/bench` | Agent 任务能力基准（30 个任务，5 维度，后台运行） |
| `/tune` | 探测模型能力并自动调优配置参数 |

### 无人值守进化（推荐）

| 命令 | 说明 |
|---|---|
| **`/fullauto`** | **一键启动全套自我进化** |
| | 自动执行：模型调优 → 自动代码进化（每 5 分钟）→ 后台进化（每 30 分钟） |
| `/fullstop` | 停止全套进化 |

### 后台进化控制

| 命令 | 说明 |
|---|---|
| `/autocode` | 启动自动代码进化（AST 变异，每 5 分钟） |
| `/autocodestop` | 停止 |
| `/bg` | 启动后台静默进化（LLM 驱动，每 30 分钟） |
| `/bgstop` | 停止 |
| `/bgstatus` | 后台状态（运行周期数、成功/失败次数） |
| `/bgchanges [N]` | 查看最近 N 次后台进化修改的文件（默认 10） |
| `/codeevo` | 手动运行一代代码级进化（后台不阻塞） |

### 模式切换

| 命令 | 说明 |
|---|---|
| `/auto [N]` | 自主模式 N 秒一轮，跑完自动切回 |
| `/interactive` | 切回交互模式 |
| `/rollback` | 回滚最近进化修改 |
| `/reflect` | 系统自我反思 |

### 快捷操作

| 操作 | 作用 |
|---|---|
| Tab | 命令 / 工具名自动补全 |
| ↑ / ↓ | 历史命令 |
| Ctrl+C | 中断当前操作 |

---

## 推荐工作流

### 日常使用

```bash
# 1. 启动
python3 main.py

# 2. 进入 REPL 后
>>> /fullauto    # 一条命令启动全套自我进化

# 3. 正常聊天，系统在后台自己进化
>>> 帮我分析一下这个项目的架构...
🔧 正在使用 read_file(path=main.py)...
✅ read_file 返回: # Elution B3...
🤖 [ASSISTANT]
分析结果...

# 4. 随时查看进度
>>> /status
>>> /codestatus
```

### 效果检查

```bash
# 代码健康度
>>> /fitness
适应度基准结果:
  综合得分: 0.8000
  code_syntax               ████████████████████ 1.00
  ...

# Agent 真实能力
>>> /bench
任务能力基准完成:
  综合得分:   0.7321
  编程:      ████████████████░░░░  0.82
  推理:      █████████████░░░░░░░  0.68
  ...

# 模型调优
>>> /tune
模型调优完成:
  模型:  qwen3.6-27b
  上下文: 131072 tokens
  输出:   8192 tokens
  调整参数:
    max_turns: 5 → 8
```

---

## 交互体验

系统在工具调用时实时显示进度，不再对着"思考中"空等：

```
>>> 帮我读一下 main.py
🔧 正在使用 read_file(path=main.py)...
✅ read_file 返回: # Elution 项目入口点...
                                    ← 0.3-1.0 秒自然呼吸延迟
🤖 [ASSISTANT]
main.py 的内容是...
```

对话后主动抛出建议：

```
💡 需要我帮你调试一下吗？我可以运行测试找出问题所在。
```

---

## 配置文件

```yaml
default_provider: "ollama"
providers:
  ollama:
    api_key: ""
    base_url: "http://10.80.141.229:9191/v1"
    model: "qwen3.6-27b"
agent:
  max_turns: 5
  context_length: 131072
  temperature: 0.7
  max_tokens: 4096
```

配置文件位置：`~/.elution/config.yaml`
