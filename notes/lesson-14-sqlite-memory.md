---
title: "第14讲 SQLite 记忆后端"
date: 2026-06-25
tags: [elution, note, lesson-14]
---

# 第14讲 SQLite 记忆后端 + TF-IDF RAG 检索

## 学习目标

实现 SQLite 持久化记忆后端，支持 TF-IDF 语义检索和命令行工具接口。

## 核心设计

### 数据库结构

```sql
CREATE TABLE memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    target      TEXT    NOT NULL DEFAULT 'memory',
    content     TEXT    NOT NULL,
    embedding   BLOB,   -- TF-IDF 向量 (JSON)
    timestamp   TEXT    NOT NULL,
    session_id  TEXT,
    turn_info   TEXT
)
```

### TfIdfVectorizer (纯 Python)

- **分词**: 中文按单字 + 英文按单词
- **停用词**: 81 个英文停用词 + 38 个中文停用词
- **IDF**: `log(N/df) + 1`，全局统计 + 惰性重建
- **TF**: 归一化词频 `count / max_tf`
- **相似度**: 余弦相似度 `dot(a,b) / (|a|*|b|)`

### 语义检索流程

1. prefetch(query) → vectorize(query)
2. 遍历数据库记忆 (最多 200 条)
3. 计算与每条记忆的余弦相似度
4. 返回 Top-5 最相关
5. 无结果时退化为关键词 LIKE 搜索

### 三个工具

1. **elution_memory_search**: 语义搜索 + 关键词后备
2. **elution_memory_add**: 添加记忆，自动计算 TF-IDF
3. **elution_memory_remove**: 按 ID 精确删除 / 按关键词模糊删除

### TF-IDF 索引重建策略

- 写入时设置 `_index_dirty = True`
- 超过 `REINDEX_THRESHOLD` (5 条) 才触发全量重建
- 会话结束时强制重建

## 关键收获

1. **TF-IDF 不需要向量库** — 纯 Python 字典 + math 即可实现语义检索
2. **余弦相似度对稀疏向量友好** — 只计算共同键即可
3. **脏标记 + 阈值 = 惰性重建** — 避免每次写入都重建索引
4. **停用词过滤是中文语义检索的关键** — 单字分词会产生大量噪声

## 与 Hermes 对比

| 特性 | Hermes Memory | SQLite Memory Provider |
|------|---------------|----------------------|
| 存储 | JSON 文件 | SQLite 数据库 |
| 检索 | 全文匹配 | TF-IDF + 余弦相似度 |
| 工具 | memory (add/remove/list) | search/add/remove |
| 向量 | 无 | TF-IDF 稀疏向量 |
| 并发 | 文件锁 | 线程锁 + WAL 模式 |

## 下一步

- Phase 2c: CLI 交互入口 (lesson-15)
- Phase 2d: 模板引擎集成 (lesson-16)
