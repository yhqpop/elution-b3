---
title: "第 9 讲：Patch 工具 — 文件精确编辑与模糊匹配"
date: 2026-06-25
tags:
  - elution
  - lesson
  - patch
  - fuzzy-match
  - file-editing
status: complete
links:
  - "[[第 8 讲：Multi-Agent 协调]]"
  - "[[项目进度总览]]"
---

# 第 9 讲：Patch 工具 — 文件精确编辑与模糊匹配

## 逆向目标

Hermes `tools/patch_parser.py` (622行) + `tools/fuzzy_match.py` (860行) + `tools/file_operations.py` 中的 `patch_replace` (1465行起)。

## 核心架构

Patch 工具采用**双模式设计**：

### 模式 1：REPLACE (精确替换)

```
输入: path + old_string + new_string
流程: 读取文件 → 9策略模糊匹配 → 替换 → 生成 diff → 写回
```

### 模式 2：V4A PATCH (多文件差分)

```
输入: V4A 格式补丁文本
流程: 解析补丁 → 逐操作验证 → 批量应用 → 报告结果
```

## 9 策略模糊匹配链

这是 Hermes Patch 工具的核心创新。LLM 生成的 old_string 经常与文件实际内容有空白/缩进差异，9 策略链依次尝试匹配：

| 序号 | 策略 | 作用 | 场景 |
|------|------|------|------|
| 1 | exact | 精确字符串比较 | 理想情况 |
| 2 | line_trimmed | 每行首尾裁剪 | 行尾空格差异 |
| 3 | whitespace_normalized | 空白归一化 | 多空格 vs 单空格 |
| 4 | indentation_flexible | 忽略缩进 | 2空格 vs 4空格 |
| 5 | escape_normalized | 转义归一化 | `\n` 字面 vs 换行 |
| 6 | trimmed_boundary | 首尾行裁剪 | 边界空白 |
| 7 | unicode_normalized | Unicode 归一化 | 智能引号 → 标准引号 |
| 8 | block_anchor | 首尾锚定 | 长文本部分匹配 |
| 9 | context_aware | 50% 相似度 | 容错兜底 |

## V4A 补丁格式

```
*** Begin Patch
*** Update File: path/to/file.py
@@ context hint @@
 context line
-removed line
+added line
*** Add File: path/to/new.py
+new content
*** Delete File: path/to/old.py
*** Move File: old.py -> new.py
*** End Patch
```

**两阶段应用**:
1. **验证阶段** — 检查所有操作是否合法，失败则不修改任何文件
2. **应用阶段** — 执行实际的文件操作

## Escape Drift 检测

LLM 通过 JSON 传输工具调用时，转义字符可能被错误序列化：

```python
# LLM 发送: "old_string": "it's a test"
# 经过 JSON 传输可能变成: "old_string": "it\\'s a test"
# 检测: new_string 包含 \' 但文件实际区域不包含 → 拒绝
```

## Indentation 自适应

非精确匹配时，自动将 new_string 的缩进调整为文件实际缩进：

```python
# 文件: 4空格缩进
def foo():
    x = 1

# LLM 发送: 2空格缩进
old_string = "def foo():\n  x = 1"
new_string = "def bar():\n  y = 2"

# 自动调整为:
def bar():
    y = 2
```

## Elution 实现

### 文件结构
- `src/tools/fuzzy_match.py` — 9 策略模糊匹配引擎
- `src/tools/patch.py` — Patch 工具入口 + V4A 解析器

### 关键设计决策
1. 工具注册: `get_register_fn()` 注入式注册，自动加载
2. 返回格式: dict (success/error/diff)，由 registry 统一 JSON 序列化
3. 位置映射: 归一化匹配后映射回原始文件位置，保证替换精确性

## 测试结果

10/10 全部通过:
- ✓ Exact match
- ✓ Multiline replace
- ✓ Indentation flexible (line_trimmed)
- ✓ Whitespace normalized
- ✓ Replace all
- ✓ Ambiguous match detection
- ✓ V4A patch parse + apply
- ✓ File not found error
- ✓ Empty old_string error
- ✓ REPLACE e2e

## 逆向要点总结

1. **9 策略链是核心** — 不是简单的 `str.replace()`，而是逐级放宽匹配条件
2. **两阶段验证** — V4A 补丁先验证再应用，保证原子性
3. **Escape drift 检测** — 防御 LLM 转义序列化问题
4. **缩进自适应** — 非精确匹配时自动对齐文件缩进
5. **Unicode 归一化** — 处理智能引号、破折号等不可见差异

## 下一步

- Web/Search 工具
- Agent Loop 集成 Patch 工具
- 工具调用结果格式化
