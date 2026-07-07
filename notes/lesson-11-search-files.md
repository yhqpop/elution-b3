---
title: "第 11 讲：search_files 工具 — 文件搜索与内容检索"
date: 2026-06-25
tags:
  - elution
  - lesson
  - search-files
  - regex
  - glob
status: complete
links:
  - "[[第 10 讲：Web Search 工具]]"
  - "[[项目进度总览]]"
---

## 逆向目标

Hermes file_tools.py (search_files 入口) + file_operations.py (_search_files_rg)

## Hermes 架构

### search_files 工具

Hermes 使用 **ripgrep (rg)** 作为底层引擎:
- 双模式: `content` (正则搜索内容) / `files` (glob 搜索文件名)
- output_mode: `content` (行号+内容) / `files_only` / `count`
- context: 上下文行数
- limit/offset: 分页

```python
# Hermes 注册
registry.register(
    name="search_files",
    toolset="file",
    schema=SEARCH_FILES_SCHEMA,
    handler=_handle_search_files,
    emoji="🔎",
    max_result_size_chars=100_000,
)
```

### 核心流程

1. target="content" → `_search_files()` → `_search_files_rg()` (调用 rg)
2. target="files" → 直接 rg --files glob 匹配

### Elution 实现决策

- **Python 原生实现** — 不用 ripgrep，跨平台兼容
- `re.compile(pattern, re.IGNORECASE)` — 大小写不敏感
- `Path.rglob("*")` — 递归文件遍历
- 二进制检测: 扩展名黑名单 + 前 512 字节 null 检测

## 测试修复记录

### Bug 1: _is_binary 接收 str 崩溃
```
AttributeError: 'str' object has no attribute 'suffix'
```
**原因**: `_is_binary` 类型注解 `filepath: Path`，但实际传入 `str`
**修复**: 函数内部 `filepath = Path(filepath)` 统一转换

### Bug 2: limit 计数包含头部摘要
```
Expected <= 3 matches, got 4
```
**原因**: 头部摘要消息 `搜索 'def func_' 在 ...` 也包含了模式文本
**修复**: 测试改用精确匹配 `test.py:` 前缀的行

## 测试结果

12/12 全部通过:
- content 正则搜索
- files glob 搜索
- 空模式/无效正则处理
- file_glob 过滤
- context 上下文行
- 二进制文件跳过
- limit 限制
- 不存在目录/无匹配
- registry 注册
- 大小写不敏感

## 关键 Pitfalls

1. **类型转换** — `Path` 和 `str` 混用会导致 `.suffix` 等属性缺失
2. **二进制检测** — 仅靠扩展名不够，需要 null 字节检查
3. **性能** — Python 原生 rglob 比 ripgrep 慢 10-100x，大项目会卡
4. **正则编译** — `re.IGNORECASE` 是默认行为，与用户预期一致

## 与 ripgrep 对比

| 特性 | ripgrep | Elution Python |
|------|---------|----------------|
| 速度 | 极快 (Rust) | 慢 (Python) |
| 依赖 | 系统安装 rg | 无 |
| PCRE2 | 支持 | re 模块子集 |
| 二进制检测 | 智能 | 扩展名+null |
| 跨平台 | 需安装 | 开箱即用 |

## 下一步

- Agent Loop 集成所有工具 (terminal, file, patch, web_search, search_files)
- 进入 Phase 2: Prompt 模板引擎 + 技能系统
