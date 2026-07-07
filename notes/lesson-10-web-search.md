---
title: "第 10 讲：Web Search 工具 — 网络搜索与网页提取"
date: 2026-06-25
tags:
  - elution
  - lesson
  - web-search
  - duckduckgo
  - markdown
status: complete
links:
  - "[[第 9 讲：Patch 工具]]"
  - "[[项目进度总览]]"
---

## 逆向目标

Hermes web_tools.py (1377行) + plugins/web/ddgs/provider.py + plugins/web/searxng/provider.py

## Hermes 架构

### 多后端设计

Hermes 支持多种搜索后端:
- **Exa** — AI 原生搜索引擎
- **Firecrawl** — 网页抓取 (直接或通过 gateway)
- **Parallel** — AI 驱动搜索
- **Tavily** — AI 搜索
- **DDGS** — DuckDuckGo 免费搜索
- **SearXNG** — 自托管元搜索引擎

通过 `web.backend` 配置切换。

### 核心工具

1. `web_search_tool(query, limit)` — 搜索
2. `web_extract_tool(urls)` — 网页内容提取

### DDGS 实现 (逆向要点)

```python
from ddgs import DDGS
with DDGS() as client:
    for hit in client.text(query, max_results=limit):
        results.append({
            "title": hit.get("title", ""),
            "url": hit.get("href", ""),
            "description": hit.get("body", ""),
        })
```

### SearXNG 实现 (逆向要点)

```python
httpx.get(f"{SEARXNG_URL}/search", params={
    "q": query, "format": "json", "pageno": 1
}, timeout=15)
# 按 score 降序排序,截取 limit
```

## Elution 实现

### 设计决策

1. **DuckDuckGo HTML 搜索** — 无需 API key,通过 `httpx` 抓取 `html.duckduckgo.com` 页面并解析
2. **纯正则 HTML→Markdown** — 不依赖 BeautifulSoup,轻量无外部依赖
3. **httpx 抓取网页** — 支持 JSON/HTML 自动检测

### 文件结构

- `src/tools/web_search.py` (438行) — 搜索 + 提取 + HTML 转换
- `tests/test_web_search.py` (280行) — 16 项测试

### HTML → Markdown 转换器

支持的 HTML 标签:
- `<h1>` - `<h6>` → `#` - `######`
- `<p>` → 段落
- `<strong>/<b>` → `**bold**`
- `<em>/<i>` → `*italic*`
- `<a href="...">` → `[text](url)`
- `<ul>/<li>` → `- item`
- `<pre>/<code>` → 代码块/行内代码
- `<br>`, `<div>`, `<hr>`, `<blockquote>` → 对应 Markdown

安全过滤:
- `<script>` 和 `<style>` 完全移除
- HTML 注释移除
- HTML 实体解码 (`&lt;`, `&amp;`, `&quot;`)

### 工具入口

```python
# 搜索
web_search_tool({"query": "Python", "limit": 5})
→ {"success": True, "query": "Python", "results": [...]}

# 提取
web_extract_tool({"urls": ["https://example.com"], "timeout": 15})
→ {"success": True, "results": [{"url": "...", "title": "...", "content": "..."}]}
```

### 注册

通过 `get_register_fn()` 注册到 registry,toolset="web"。

## 测试结果

16/16 全部通过:
- web_search 基本调用 (真实网络)
- 空查询/空 URL 错误处理
- HTML→Markdown 8 种标签转换
- title 提取 (2 种来源)
- script/style 安全过滤
- HTML 实体解码
- Registry 注册验证
- 字符串 URL 兼容性

## 关键 Pitfalls

1. **正则转义** — `[^"]` 在正则字符串中需要小心引号转义,花了 3 轮 patch 才搞定
2. **DDG HTML 格式变化** — DuckDuckGo 的 HTML 结构可能随时变化,正则解析需要容忍度高
3. **URL 解码** — DDG 返回 `uddg=` 编码的 URL,需要 `urllib.parse.unquote` 双重解码
4. **httpx 依赖** — 需要 `pip install httpx`

## 与 Hermes 差异

| 特性 | Hermes | Elution |
|------|--------|---------|
| 搜索后端 | 6 种 (Exa, Firecrawl, Tavily...) | DDG HTML |
| 网页提取 | OpenRouter + Gemini 3 Flash | 纯正则 HTML→MD |
| 依赖 | ddgs, firecrawl, tavily SDK | httpx |
| API Key | 部分需要 | 无需 |

## 下一步

- Agent Loop 集成 web_search/web_extract
- search_files 工具 (Ripgrep 封装)
- 或进入 Phase 2: Prompt 模板引擎
