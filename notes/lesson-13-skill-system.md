---
title: "第13讲：技能系统 — SKILL.md 解析、索引与工具"
date: 2026-06-25
tags:
  - elution
  - lesson-13
  - skill-system
  - parser
  - index
  - template-engine
phase: 2
---

# 第13讲：技能系统

## 核心目标

逆向 Hermes 的技能系统架构，构建 Elution 的技能解析、索引、管理与模板引擎。

## 逆向分析

### Hermes 技能系统架构

1. **SKILL.md 格式**: YAML frontmatter + Markdown body
2. **解析器** (`agent/skill_utils.py`):
   - `parse_frontmatter()`: CSafeLoader 解析 YAML
   - `extract_skill_description()`: frontmatter 优先，body 回退
   - `extract_skill_conditions()`: 提取 trigger_conditions
   - `skill_matches_platform()`: 平台过滤
   - `skill_matches_environment()`: 环境标签过滤
3. **技能索引** (`agent/prompt_builder.py`):
   - `iter_skill_index_files()`: 递归扫描 SKILL.md
   - `build_skills_system_prompt()`: 构建系统提示技能列表
   - 两层缓存: 进程内 LRU + 磁盘 snapshot
   - 分类分组 + 分类描述 (DESCRIPTION.md)
   - 外部技能目录支持 + 本地优先
4. **技能工具**:
   - `skill_view(name, file_path)`: 加载技能内容
   - `skills_list()`: 列出所有技能
   - `skill_manage(action, name, ...)`: CRUD 操作
   - `get_register_fn()`: 注册到工具注册表

### 关键发现

- Hermes 用 CSafeLoader 解析 YAML (安全模式)
- 排除目录: `.git`, `__pycache__`, `node_modules`, `.venv`, `__MACOSX`
- 技能路径 = 分类 (category)
- 支持平台声明 (platforms: [linux, macos, windows])
- 支持环境标签 (environments: [kanban, docker])
- 技能支持支持文件: references/, templates/, scripts/, assets/

## 实现设计

### 1. 解析器 (src/skill/parser.py)

```python
parse_frontmatter(content) -> (dict, str)
SkillFile.load(path, skills_root) -> SkillFile
skill_matches_platform(fm, current) -> bool
skill_matches_environment(fm, active_envs) -> bool
extract_skill_description(fm, body) -> str
extract_trigger_conditions(fm, body) -> list[str]
is_discoverable(path) -> bool
```

### 2. 索引 (src/skill/index.py)

```python
SkillIndex(skills_dirs, disabled_skills)
  .scan_all() -> list[SkillFile]
  .get_by_name(name) -> SkillFile | None
  .list_categories() -> dict[str, list[str]]
  .build_available_skills_prompt() -> str
  .clear_cache()
  .needs_rebuild() -> bool
```

### 3. 工具 (src/skill/tool.py)

```python
SkillTool(skills_dirs, index)
  .skill_view(name, file_path) -> dict
  .skill_manage(action, name, ...) -> dict
  .skills_list() -> list[dict]
  .build_available_skills_prompt() -> str
get_register_fn() -> callable  # 注册到 registry
```

### 4. 模板引擎 (src/skill/template_engine.py)

```python
render_template(template, context, partials) -> str
compile_template(source) -> list[Node]
render_template_file(path, context, partials_dir) -> str
```

支持语法:
- `{{ variable }}` — 变量替换
- `{% if condition %}...{% else %}...{% endif %}` — 条件块
- `{% for item in iterable %}...{% endfor %}` — 循环
- `{% include 'name' %}` — 局部模板
- `{% raw %}...{% endraw %}` — 原始文本
- `{# comment #}` — 注释

### 5. 注册表集成

在 `src/tools/registry.py` 中注册技能工具:

```python
builtin_modules = [
    ...
    ("src.skill.tool", "get_register_fn"),
]
```

## 文件清单

| 文件 | 行数 | 用途 |
|------|------|------|
| src/skill/__init__.py | 28 | 包导出 |
| src/skill/parser.py | 299 | YAML 解析 + 平台过滤 |
| src/skill/index.py | 159 | 索引扫描 + 缓存 |
| src/skill/tool.py | 375 | skill_view/manage 工具 |
| src/skill/template_engine.py | 481 | 模板引擎 (AST + 编译器) |
| tests/test_skill.py | 924 | 测试矩阵 (39 个测试) |

## 测试结果

39/39 全部通过:
- parser: 8 个 (frontmatter, 平台, 环境, 描述, 触发条件, 发现规则, SkillFile, 空 frontmatter)
- index: 6 个 (扫描, 禁用, 按名称, 分类, 缓存)
- tool: 11 个 (view, not_found, linked_file, create, create_with_category, patch, edit, delete, write_file, remove_file, list, prompt)
- template: 12 个 (变量, 嵌套属性, 默认值, if, 比较, in, and/or, for, for_dict, include, raw, comment, complex, string_literal)

## 关键设计决策

1. **解析器**: 纯 Python + yaml.CSafeLoader，无外部依赖
2. **索引**: 扫描所有 SKILL.md + mtime/size 缓存
3. **工具**: 模拟 Hermes 接口 (skill_view, skill_manage, skills_list)
4. **模板引擎**: 轻量 AST 编译器，无 jinja2 依赖
5. **注册表**: 自注册模式，通过 get_register_fn() 暴露

## 下一步

- Phase 2b: Memory 持久化层 (SQLite + RAG)
- Phase 2c: CLI 交互入口 (main.py)
- Phase 2d: Agent Loop 集成 Prompt 模板
