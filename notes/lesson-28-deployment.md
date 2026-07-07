---
title: "第28讲：生产级部署 — Gunicorn 异步配置"
date: 2026-06-25
tags:
  - elution
  - lesson-28
  - deployment
  - gunicorn
  - production
phase: 7
---

# 第28讲：生产级部署

## 核心目标

为 Elution 构建生产级部署配置，支撑异步 HTTP 服务。

## 逆向分析

### Hermes 部署模式

1. **Gateway (FastAPI)**: Hermes 通过 FastAPI + Uvicorn 提供 HTTP/WebSocket 接口
2. **异步 worker**: LLM 调用是 I/O 密集型，用 async/await 而非多线程
3. **环境变量驱动**: 所有配置通过环境变量注入，不硬编码

### Elution 当前实现

目前仅实现了 Gunicorn 基础配置，完整部署套件待补充。

## 已实现模块

### Gunicorn 配置 (deploy/gunicorn_config.py)

```python
# 异步 worker — 适合 I/O 密集型 LLM API 调用
worker_class = "uvicorn.workers.UvicornWorker"
workers = cpu_count() * 2 + 1  # 经典公式
worker_connections = 1000
timeout = 120  # LLM 响应可能很慢
graceful_timeout = 30

# 环境变量驱动
bind = f"0.0.0.0:{os.getenv('ELUTION_PORT', '8000')}"
loglevel = os.getenv("ELUTION_LOG_LEVEL", "info").lower()

# 安全
max_requests = 1000  # 防内存泄漏 (每 worker 处理 1000 请求后重启)
max_requests_jitter = 50  # 防止所有 worker 同时重启
preload_app = True  # 预加载应用 (worker fork 前初始化)
```

### 关键设计决策

1. **UvicornWorker**: Gunicorn 原生 worker 不支持 async，用 UvicornWorker 桥接
2. **长超时**: timeout=120s 适配 LLM API 响应 (默认 30s 不够)
3. **预加载**: preload_app=True 减少 fork 开销
4. **防泄漏**: max_requests 定期重启 worker，防止内存缓慢增长

### 待补充组件

以下文件在 progress 中记录为已完成，但实际尚未创建：

- `deploy/Dockerfile` — 多阶段构建
- `deploy/docker-compose.yml` — 完整编排
- `deploy/entrypoint.sh` — 容器入口
- `deploy/nginx.conf` — 反向代理
- `deploy/prometheus.yml` — 监控
- `deploy/Makefile` — 快捷命令
- `deploy/.env.example` — 环境变量模板
- `deploy/healthcheck.py` — 健康检查
- `tests/test_deploy.py` — 部署配置验证

**注**: 这些是 Phase 7 的后续任务，Gunicorn 配置是当前唯一落地的部署工件。

## 部署架构 (目标)

```
用户请求
  → Nginx (限流 + gzip + WebSocket)
    → Gunicorn (4 workers, UvicornWorker)
      → Elution Agent (FastAPI / async)
        → LLM API (Qwen3.6-27B via Ollama)
```

## 环境变量清单

| 变量 | 默认值 | 用途 |
|------|--------|------|
| ELUTION_PORT | 8000 | 服务端口 |
| ELUTION_WORKERS | cpu*2+1 | Worker 数量 |
| ELUTION_LOG_LEVEL | info | 日志级别 |
| ELUTION_ACCESS_LOG | - (stdout) | 访问日志 |
| ELUTION_ERROR_LOG | "" (stderr) | 错误日志 |
| ELUTION_KEEPALIVE | 5 | 连接保持时间 |
| ELUTION_MAX_REQUESTS | 1000 | 防泄漏阈值 |

## 踩坑记录

1. **Gunicorn 原生 worker 不支持 async**: 必须用 UvicornWorker 或 gevent worker
2. **LLM 超时默认不够**: Gunicorn 默认 30s，LLM 响应常超过这个值
3. **preload_app + fork**: 预加载后 worker fork 共享内存，但 GIL 仍存在

## 逆向来源

- Hermes: gateway 的 FastAPI/Uvicorn 部署模式
- Hermes: 环境变量驱动配置哲学

[[lesson-27-template-engine]] → [[lesson-28-deployment]] → [[lesson-29-e2e-real-llm]]
