---
title: "第27讲：技能模板引擎 — Jinja2 渲染与动态变量"
date: 2026-06-25
tags:
  - elution
  - lesson-27
  - template
  - jinja2
  - rendering
phase: 6c
---

# 第27讲：技能模板引擎

## 核心目标

逆向 Hermes prompt_builder.py 模板渲染逻辑，实现支持 Jinja2 + 优雅降级的模板引擎。

## 逆向分析

### Hermes 模板渲染

1. **系统提示模板化**: 身份/记忆/技能块分别渲染，组合成完整系统提示
2. **动态变量**: 平台/时间/模型名称等运行时信息注入
3. **部分模板**: 独立模板片段可被主模板 include
4. **无外部依赖**: Hermes 用纯 Python 实现，但功能受限

### Elution 增强

- Jinja2 作为首选后端（全功能模板语言）
- str.Template 作为优雅降级（无 Jinja2 时的基础变量替换）
- 自动上下文注入（时间/平台/环境）
- 文件级 mtime 缓存 + 自动重载

## 实现模块

```
src/skills/template_engine.py
├── TemplateEngine           — 主引擎 (render/render_file/render_string)
├── build_auto_context()     — 自动上下文 (时间/平台/环境)
├── 内置过滤器              — truncate/word_count/char_count/indent/uppercase_first
├── _render_jinja2()         — Jinja2 后端
├── _render_fallback()       — str.Template 降级后端
├── get_engine()             — 单例引擎
├── render_template()        — 模块级便利函数
└── render_template_file()   — 模块级便利函数
```

### 三层 API

```python
# 1. 命名模板 (相对于 template_dir)
engine.render("system_prompt.tpl", context={"user": "Alice"})

# 2. 文件路径
engine.render_file("/path/to/custom.tpl", context={...})

# 3. 内联字符串
engine.render_string("Hello, {{ name }}!", context={"name": "Bob"})
```

### 自动上下文 (auto_context)

每次渲染自动注入:
- `now`, `now_iso`, `now_date`, `now_time` — 时间相关
- `platform`, `platform_release`, `hostname` — 平台信息
- `home_dir`, `cwd`, `python_version` — 环境信息

### 内置过滤器

- `truncate(length, suffix)` — 截断文本
- `word_count` / `char_count` — 统计
- `indent_text(spaces)` — 缩进
- `uppercase_first` — 首字母大写
- `join_list(sep)` — 连接列表

### 部分模板

partials_dir 下的 *.tpl 自动注入到 `_partials` 上下文:

```
~/.elution/templates/
├── system_prompt.tpl
└── partials/
    ├── identity.tpl
    ├── skills.tpl
    └── memory.tpl
```

### Jinja2 vs 降级后端

**Jinja2 (推荐)**:
- 完整控制流: if/for/extends/include
- 自定义过滤器注册
- 未定义变量安全处理 (Undefined 而非 StrictUndefined)

**str.Template (降级)**:
- 仅支持 `$variable` / `${variable}`
- `{{ var }}` 自动转换为 `$var`
- 嵌套属性 `{{ var.attr }}` 转换为 `${var__attr}`
- 不支持控制流

## Bug 修复

**StrictUndefined 问题**:
- 原代码: `{% if undefined_var %}` 在 StrictUndefined 下抛异常
- 修复: 改用 `jinja2.Undefined`，未定义变量渲染为空字符串

## 模板示例

```jinja2
You are {{ agent_name }}, version {{ version }}.
{% if persona %}
Persona: {{ persona }}
{% endif %}

Environment:
- Platform: {{ platform }}
- Date: {{ now_date }}

{% if extra_instructions %}
Extra: {{ extra_instructions }}
{% endif %}
```

## 缓存策略

- 文件级 mtime 校验: 记录每个模板文件的修改时间
- auto_reload: 文件变化时自动重新加载
- cache_ttl: 缓存过期秒数 (默认 30s)
- clear_cache(): 手动清空缓存

## 模块级便利函数

```python
# 快速渲染字符串
render_template("Hello, {{ name }}!", context={"name": "Alice"})

# 快速渲染文件
render_template_file("/path/to/system_prompt.tpl", context={...})

# 单例引擎
engine = get_engine(template_dir="~/.elution/templates")
```

## 测试覆盖

- 37/37 全绿
- 覆盖: Jinja2 渲染、str.Template 降级、过滤器、部分模板、自动上下文、缓存、单例

## 踩坑记录

1. **StrictUndefined 误报**: `{% if undefined_var %}` 应该安全求值为 False，但 StrictUndefined 抛异常
2. **str.Template 语法差异**: `{{ var }}` 需要转换为 `$var`，嵌套属性需要特殊处理
3. **文件编码**: 模板文件统一 UTF-8，需显式指定 encoding

## 逆向来源

- Hermes: prompt_builder.py 模板渲染逻辑
- Hermes: 系统提示块组合 (身份/记忆/技能)

[[lesson-26-skill-agentloop-integration]] → [[lesson-27-template-engine]] → [[lesson-28-deployment]]
