---
title: "第20讲 YAML 配置驱动"
date: 2026-06-25
tags: [elution, note, lesson-20]
---

# 第20讲 YAML 配置驱动

## 学习目标

构建多层配置系统，支持 YAML 文件、环境变量、CLI 参数的优先级链。

## 配置优先级链

```
CLI 参数  >  环境变量  >  YAML 文件  >  默认值
```

## 核心组件

### deep_merge()

递归合并字典，嵌套 dict 也递归：

```python
base = {"db": {"host": "localhost", "port": 5432}}
override = {"db": {"port": 3306}}
# 结果: {"db": {"host": "localhost", "port": 3306}}
```

### expand_env_vars()

展开 `${VAR}` 和 `$VAR` 格式的环境变量引用：

```yaml
providers:
  openai:
    api_key: "${ELUTION_OPENAI_API_KEY}"
```

### ElutionConfig 类

类型安全的配置访问接口：

```python
config = ElutionConfig.load(config_path="config.yaml")
print(config.api_key)     # "sk-xxx"
print(config.model)       # "gpt-4o"
print(config.max_turns)   # 10
```

## 环境变量映射

| 环境变量 | 配置项 |
|----------|--------|
| ELUTION_PROVIDER | default_provider |
| ELUTION_API_KEY | providers[default].api_key |
| ELUTION_BASE_URL | providers[default].base_url |
| ELUTION_MODEL | providers[default].model |
| ELUTION_MAX_TURNS | agent.max_turns |
| ELUTION_TEMPERATURE | agent.temperature |
| ELUTION_CONTEXT_LENGTH | agent.context_length |
| ELUTION_TIMEOUT | agent.timeout |

## 经验教训

1. **环境变量只在真正设置时才生效** — `os.environ.get("VAR", "default")` 会污染默认值，改用 `"VAR" in os.environ`
2. **配置测试用 monkeypatch** — pytest 的 monkeypatch 可以安全设置/清除环境变量
3. **CLI 测试需要 mock MagicMock** — build_config() 需要完整的 args 对象
