---
title: "第16讲 模板引擎集成到 PromptBuilder"
date: 2026-06-25
tags: [elution, note, lesson-16]
---

# 第16讲 模板引擎集成到 PromptBuilder

## 学习目标

将模板引擎集成到 PromptBuilder 中，实现可配置的系统提示模板渲染。

## 核心设计

### 模板引擎 API

```python
from src.skill.template_engine import render_template, render_template_file

# 从字符串渲染
result = render_template("Hello {{name}}", {"name": "Elution"})

# 从文件渲染
result = render_template_file(path, context, partials_dir=partials)
```

支持的模板语法：
- `{{var}}` — 变量替换
- `{{var.nested}}` — 嵌套路径
- `{% if cond %}...{% else %}...{% endif %}` — 条件块
- `{% for item in list %}...{% endfor %}` — 循环块
- `{% include 'name' %}` — 局部模板 (key 是文件名不带扩展名)
- `{# comment #}` — 注释

### PromptBuilder 集成

```python
from src.prompt.prompt_builder import PromptBuilder

pb = PromptBuilder(template_path="src/prompt/default.tpl")

# 方法1: 从模板文件渲染
result = pb.build_from_template("src/prompt/default.tpl", context)

# 方法2: 从模板字符串渲染
result = pb.build_from_string("{{persona}}\n{{volatile}}", context)

# 方法3: 向后兼容 (传统字符串拼接)
result = pb.build()

# 方法4: 三态分离
parts = pb.build_parts()  # {"stable": ..., "context": ..., "volatile": ...}
```

### 模板变量映射

| 模板变量 | 来源 |
|----------|------|
| persona | build_system_prompt() 的 stable 层 |
| project_context | build_system_prompt() 的 context 层 |
| volatile | build_system_prompt() 的 volatile 层 |
| memory_block | 动态注入 |
| tools_list | 动态注入 |
| skill_list | 动态注入 |

### default.tpl 结构

```
{{persona}}

{% if memory_block %}
══════════════════════════════════════════════
MEMORY
══════════════════════════════════════════════
{{memory_block}}
{% endif %}

{% for tool in tools_list %}
工具: {{tool}}
{% endfor %}

{{volatile}}
```

## 关键收获

1. **模板引擎让提示可配置** — 不需要改代码就能调整系统提示结构
2. **向后兼容是必须的** — build() 不传模板仍使用传统方式
3. **三态分离 + 模板 = 最佳实践** — stable 层用模板预渲染，volatile 层动态注入
4. **include 的 key 是文件名 stem** — `header.tpl` → `{% include 'header' %}`

## 与 Hermes 对比

| 特性 | Hermes | Elution |
|------|--------|---------|
| 提示构建 | 字符串拼接 + 条件注入 | 模板引擎 + 三态分离 |
| 可配置性 | 代码级别 | 模板文件级别 |
| 局部模板 | 无 | {% include %} |
| 缓存 | 无 | 进程内缓存 + invalidate |

## 下一步

- Phase 3: 真实 LLM 集成 (OpenAI API / Ollama)
