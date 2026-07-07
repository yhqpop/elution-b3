"""Elution 生产级 Gunicorn 配置。

用法:
    gunicorn deploy.wsgi:app -c deploy/gunicorn_config.py
"""

import multiprocessing
import os

# ── 服务器绑定 ──────────────────────────────────────
bind = f"0.0.0.0:{os.getenv('ELUTION_PORT', '8000')}"

# ── 工作进程 ────────────────────────────────────────
# 异步 worker 适合 I/O 密集型 (LLM API 调用)
worker_class = "uvicorn.workers.UvicornWorker"
workers = int(os.getenv("ELUTION_WORKERS", multiprocessing.cpu_count() * 2 + 1))
worker_connections = 1000
timeout = 120  # LLM 响应可能很慢
graceful_timeout = 30

# ── 日志 ────────────────────────────────────────────
accesslog = os.getenv("ELUTION_ACCESS_LOG", "-")  # "-" = stdout
errorlog = os.getenv("ELUTION_ERROR_LOG", "")  # "" = stderr
loglevel = os.getenv("ELUTION_LOG_LEVEL", "info").lower()

# ── 进程命名 ────────────────────────────────────────
proc_name = "elution-agent"

# ── 安全 ────────────────────────────────────────────
keepalive = int(os.getenv("ELUTION_KEEPALIVE", "5"))
max_requests = int(os.getenv("ELUTION_MAX_REQUESTS", "1000"))  # 防止内存泄漏
max_requests_jitter = 50

# ── 预加载 ──────────────────────────────────────────
preload_app = True

# ── 守护进程模式 (docker 内不需要) ──────────────────
daemon = False
