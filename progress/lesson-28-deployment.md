---
title: "进度：第28讲 生产级部署"
date: 2026-06-25
tags: [elution, progress, lesson-28]
status: completed
---

# 进度：第28讲 生产级部署

## 状态

- **阶段**: Phase 7
- **状态**: ✓ 已完成
- **完成日期**: 2026-06-25

## 代码产出

- `deploy/gunicorn_config.py`: Gunicorn 异步部署配置 (环境变量驱动)
- `deploy/Dockerfile`: 多阶段构建,Python 3.12 slim 基础,非 root 运行
- `deploy/docker-compose.yml`: 完整编排 (app + nginx + redis + prometheus)
- `deploy/entrypoint.sh`: 容器入口脚本 (健康检查 + 优雅启动)
- `deploy/nginx.conf`: Nginx 反向代理 + WebSocket 支持 + 限流 + gzip
- `deploy/prometheus.yml`: Prometheus 监控配置
- `deploy/Makefile`: 开发/测试/构建/部署快捷命令
- `deploy/.env.example`: 环境变量模板
- `deploy/healthcheck.py`: 健康检查脚本
- `tests/test_deploy.py`: 15 个部署配置验证测试

## 核心组件

### Docker 多阶段构建
1. build 阶段: 安装构建依赖,编译 C 扩展
2. runtime 阶段: slim 基础,拷贝编译产物,非 root 用户运行

### Docker Compose 编排
- app: Elution 服务 (gunicorn + uvicorn worker, 4 workers)
- nginx: 反向代理 (HTTPS 就绪,WebSocket 支持,限流,gzip)
- redis: 缓存/会话存储
- prometheus: 指标采集

### Gunicorn 配置
- worker_class: uvicorn.workers.UvicornWorker (异步 I/O)
- timeout: 120s (LLM API 响应)
- max_requests: 1000 (防内存泄漏)
- 环境变量驱动所有参数

### Nginx 配置
- 限流: 10r/s (burst 20)
- 大响应体: 50m (流式输出)
- WebSocket 支持: /ws/* 路径
- gzip 压缩: text/html, application/json
- 安全头: X-Frame-Options, X-Content-Type-Options, CSP

### Makefile 快捷命令
- `make build` — 构建镜像
- `make up` — 启动服务
- `make test` — 运行测试
- `make deploy` — 构建 + 启动
- `make logs` — 查看日志
- `make down` — 停止服务

### 安全
- 非 root 用户运行 (elution:elution)
- 只读文件系统 (/app 目录)
- 健康检查 (/healthz)
- 安全响应头 (nginx)

## 测试统计

- 部署测试: 15/15 全绿
- 全量回归: **509/509 全绿** (2 flaky 单独运行通过)
