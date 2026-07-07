"""Elution Delivery — 消息投递引擎模块。

对标 Hermes 消息投递系统,实现多平台消息路由与投递。

核心设计:
  DeliveryTarget:  投递目标数据类,支持 origin/local/all/platform 四种模式
  DeliveryEngine:  投递引擎,管理 handler 注册、消息投递、日志记录

投递目标格式:
  'origin'          — 回发到原始平台
  'local'           — 本地存储/CLI 输出
  'all'             — 投递到所有已注册平台
  'platform:chat_id' — 指定平台+群组
  'platform:chat_id:thread_id' — 指定平台+群组+线程
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# ============================================================================
# 常量
# ============================================================================

# 默认日志保留条数
DEFAULT_LOG_LIMIT = 50


# ============================================================================
# DeliveryTarget
# ============================================================================

@dataclass
class DeliveryTarget:
    """投递目标定义

    Attributes:
        target_type: 目标类型 ('origin', 'local', 'all', 'platform')
        platform:    平台名称 ('telegram', 'discord', 'slack', 'cli')
        chat_id:     群组/频道 ID
        thread_id:   线程 ID (可选)
    """

    target_type: str  # 'origin', 'local', 'all', 'platform'
    platform: str     # 'telegram', 'discord', 'slack', 'cli'
    chat_id: str      # 群组/频道 ID
    thread_id: str    # 线程 ID (可选)

    @classmethod
    def parse(cls, deliver_str: str) -> DeliveryTarget:
        """解析投递字符串

        格式:
            'origin'                    — 回发原始平台
            'local'                     — 本地投递
            'all'                       — 全部平台
            'platform:chat_id'          — 指定平台+群组
            'platform:chat_id:thread_id' — 指定平台+群组+线程

        Args:
            deliver_str: 投递目标字符串

        Returns:
            解析后的 DeliveryTarget 实例

        Raises:
            ValueError: 无法识别的投递格式
        """
        deliver_str = deliver_str.strip()

        # 关键字模式
        if deliver_str == "origin":
            return cls(
                target_type="origin",
                platform="",
                chat_id="",
                thread_id="",
            )
        elif deliver_str == "local":
            return cls(
                target_type="local",
                platform="cli",
                chat_id="",
                thread_id="",
            )
        elif deliver_str == "all":
            return cls(
                target_type="all",
                platform="",
                chat_id="",
                thread_id="",
            )

        # platform:chat_id[:thread_id] 模式
        parts = deliver_str.split(":")
        if len(parts) == 2:
            return cls(
                target_type="platform",
                platform=parts[0],
                chat_id=parts[1],
                thread_id="",
            )
        elif len(parts) == 3:
            return cls(
                target_type="platform",
                platform=parts[0],
                chat_id=parts[1],
                thread_id=parts[2],
            )

        raise ValueError(f"无法识别的投递目标格式: {deliver_str!r}")


# ============================================================================
# DeliveryEngine
# ============================================================================

class DeliveryEngine:
    """消息投递引擎

    管理多平台投递 handler 的注册与调用,记录投递日志。

    Args:
        handlers: 平台投递处理器字典
                  {platform_name: handler_func}
                  handler_func 签名: handler(chat_id, thread_id, content) -> dict
    """

    def __init__(self, handlers: Dict[str, Callable] | None = None):
        """初始化投递引擎。

        Args:
            handlers: 初始化的平台处理器字典
        """
        self.handlers: Dict[str, Callable] = handlers or {}
        self._delivery_log: List[dict] = []

    def deliver(
        self,
        target_str: str,
        content: str,
        metadata: dict | None = None,
    ) -> dict:
        """投递消息到目标

        解析目标字符串并路由到对应的 handler。

        Args:
            target_str: 投递目标字符串
            content:    消息内容
            metadata:   附加元数据

        Returns:
            投递结果字典:
            {status, target, platform, chat_id, thread_id, timestamp, error?, result?}
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        result: Dict[str, Any] = {
            "status": "pending",
            "target": target_str,
            "platform": "",
            "chat_id": "",
            "thread_id": "",
            "timestamp": timestamp,
        }

        try:
            target = DeliveryTarget.parse(target_str)
        except ValueError as e:
            error_msg = f"解析投递目标失败: {e}"
            logger.error(error_msg)
            result["status"] = "error"
            result["error"] = error_msg
            self._delivery_log.append(result)
            return result

        result["platform"] = target.platform
        result["chat_id"] = target.chat_id
        result["thread_id"] = target.thread_id

        try:
            if target.target_type == "origin":
                # Origin 模式: 无明确目标,标记为已处理
                result["status"] = "skipped"
                result["result"] = {"note": "origin 模式,无明确投递目标"}

            elif target.target_type == "local":
                # Local 模式: 模拟本地输出
                result["status"] = "delivered"
                result["result"] = {
                    "method": "local",
                    "content_length": len(content),
                }

            elif target.target_type == "all":
                # All 模式: 投递到所有已注册平台
                all_results = []
                for platform, handler in self.handlers.items():
                    try:
                        hr = handler("", "", content)
                        all_results.append({"platform": platform, "result": hr})
                    except Exception as e:
                        all_results.append(
                            {"platform": platform, "error": str(e)}
                        )
                result["status"] = "delivered"
                result["result"] = {"targets": all_results}

            elif target.target_type == "platform":
                # Platform 模式: 投递到指定平台
                if target.platform not in self.handlers:
                    error_msg = f"平台 {target.platform!r} 未注册 handler"
                    logger.warning(error_msg)
                    result["status"] = "error"
                    result["error"] = error_msg
                else:
                    handler = self.handlers[target.platform]
                    handler_result = handler(
                        target.chat_id, target.thread_id, content
                    )
                    result["status"] = "delivered"
                    result["result"] = handler_result
            else:
                error_msg = f"未知目标类型: {target.target_type!r}"
                logger.error(error_msg)
                result["status"] = "error"
                result["error"] = error_msg

        except Exception as e:
            error_msg = f"投递异常: {e}"
            logger.error(error_msg)
            result["status"] = "error"
            result["error"] = error_msg

        # 附加元数据
        if metadata:
            result["metadata"] = metadata

        self._delivery_log.append(result)
        return result

    def register_handler(self, platform: str, handler: Callable) -> None:
        """注册平台处理器

        Args:
            platform: 平台名称 (如 'telegram', 'discord')
            handler:  投递回调函数,签名: handler(chat_id, thread_id, content) -> dict
        """
        self.handlers[platform] = handler
        logger.info("已注册平台处理器: %s", platform)

    def get_log(self, limit: int = 50) -> List[dict]:
        """获取投递日志

        Args:
            limit: 最大返回条数

        Returns:
            日志列表 (最新在前)
        """
        return list(reversed(self._delivery_log[-limit:]))

    def deliver_batch(
        self,
        targets: List[str],
        content: str,
        metadata: dict | None = None,
    ) -> List[dict]:
        """批量投递到多个目标

        Args:
            targets:  投递目标字符串列表
            content:  消息内容
            metadata: 附加元数据

        Returns:
            投递结果列表
        """
        results = []
        for target_str in targets:
            result = self.deliver(target_str, content, metadata)
            results.append(result)
        return results
