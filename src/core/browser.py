"""Elution 浏览器自动化引擎 — Browser Automation Engine.

对标 Hermes agent-browser CLI (CDP / Chrome DevTools Protocol).

核心设计:
1. Session 隔离: 每个 navigate 调用创建独立 BrowserSession,通过 session_id 管理
2. Accessibility tree snapshot: 文本化页面表示 (ariaSnapshot),元素通过 @eN 选择
3. 模拟模式: 内置 _simulate() 方法,测试/演示时无需真实浏览器
4. 工具接口: BrowserTool 提供 execute(params) 统一入口

操作集 (SUPPORTED_ACTIONS):
- navigate(url) — 打开 URL
- snapshot(task_id) — 获取 accessibility tree 快照
- click(task_id, selector) — 点击元素 (@e1, @e2)
- type_text(task_id, selector, text) — 输入文本
- screenshot(task_id) — 截图 (data URL)
- get_console(task_id) — 控制台日志
- close(task_id) — 关闭会话
- close_all() — 关闭全部会话

示例:
    engine = BrowserEngine(headless=True, timeout=30)
    session = engine.navigate("https://example.com")
    snap = engine.snapshot(session.session_id)
    engine.click(session.session_id, "@e5")
    engine.type_text(session.session_id, "@e10", "hello")
    engine.close(session.session_id)
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ============================================================================
# 常量
# ============================================================================

DEFAULT_TIMEOUT: int = 30
"""默认超时秒数."""

SUPPORTED_ACTIONS: List[str] = [
    "navigate",
    "snapshot",
    "click",
    "type_text",
    "screenshot",
    "get_console",
    "close",
    "close_all",
]
"""浏览器引擎支持的操作列表."""

# ============================================================================
# 数据类
# ============================================================================


@dataclass
class BrowserSession:
    """浏览器会话数据类.

    每个浏览器标签页对应一个 BrowserSession 实例,
    通过 session_id 唯一标识.

    Attributes:
        session_id: 会话唯一标识符
        url: 当前页面 URL
        title: 页面标题
        snapshot: 当前 accessibility tree 快照 (dict)
        console_logs: 控制台日志列表
        history: 导航历史 URL 列表
        created_at: 创建时间
        closed: 会话是否已关闭
    """

    session_id: str
    url: str = ""
    title: str = ""
    snapshot: Dict[str, Any] = field(default_factory=dict)
    console_logs: List[Dict[str, str]] = field(default_factory=list)
    history: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    closed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """将会话转换为字典表示.

        Returns:
            包含会话所有字段的字典
        """
        return {
            "session_id": self.session_id,
            "url": self.url,
            "title": self.title,
            "snapshot": self.snapshot,
            "console_logs": self.console_logs,
            "history": list(self.history),
            "created_at": self.created_at.isoformat(),
            "closed": self.closed,
        }


# ============================================================================
# 浏览器引擎
# ============================================================================


class BrowserEngine:
    """浏览器自动化引擎.

    管理浏览器会话生命周期,提供 navigate/click/type 等操作.
    默认使用模拟模式 (_simulate),支持接入真实 CDP.

    Args:
        headless: 是否无头模式 (默认 True)
        timeout: 操作超时秒数 (默认 30)

    示例:
        engine = BrowserEngine(headless=True, timeout=30)
        session = engine.navigate("https://example.com")
        snap = engine.snapshot(session.session_id)
        engine.click(session.session_id, "@e5")
        engine.close(session.session_id)
    """

    def __init__(self, headless: bool = True, timeout: int = DEFAULT_TIMEOUT) -> None:
        """初始化浏览器引擎.

        Args:
            headless: 是否无头模式
            timeout: 操作超时秒数
        """
        self.headless = headless
        self.timeout = max(1, timeout)
        self._sessions: Dict[str, BrowserSession] = {}
        self._session_counter = 0

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------

    def navigate(self, url: str) -> BrowserSession:
        """导航到指定 URL,创建新会话.

        Args:
            url: 目标 URL

        Returns:
            新创建的 BrowserSession 实例

        Raises:
            ValueError: URL 无效
        """
        if not url or not isinstance(url, str):
            raise ValueError("URL 不能为空")

        url = url.strip()

        # 基本 URL 校验: 需要协议或域名
        parsed = urlparse(url)
        if not parsed.netloc:
            raise ValueError(f"无效 URL: '{url}'")

        self._session_counter += 1
        session_id = f"bs_{self._session_counter:04d}"

        session = self._simulate_navigate(session_id, url)
        self._sessions[session_id] = session
        logger.info("导航: %s → %s (session=%s)", url, session.url, session_id)
        return session

    def snapshot(self, task_id: str) -> Dict[str, Any]:
        """获取指定会话的 accessibility tree 快照.

        Args:
            task_id: 会话 ID

        Returns:
            accessibility tree 快照字典

        Raises:
            KeyError: 会话不存在
            RuntimeError: 会话已关闭
        """
        session = self._get_session(task_id)
        session.snapshot = self._simulate_snapshot(session)
        return session.snapshot

    def click(self, task_id: str, selector: str) -> Dict[str, Any]:
        """点击指定元素.

        Args:
            task_id: 会话 ID
            selector: 元素选择器 (如 @e1, @e5)

        Returns:
            点击结果 {"success": True, "selector": "@e5", ...}

        Raises:
            KeyError: 会话不存在
            ValueError: 选择器无效
            RuntimeError: 会话已关闭
        """
        session = self._get_session(task_id)
        if not selector or not isinstance(selector, str):
            raise ValueError("selector 不能为空")
        return self._simulate_click(session, selector.strip())

    def type_text(self, task_id: str, selector: str, text: str) -> Dict[str, Any]:
        """在元素中输入文本.

        Args:
            task_id: 会话 ID
            selector: 元素选择器
            text: 要输入的文本

        Returns:
            输入结果 {"success": True, "selector": "@e1", "text": "hello"}

        Raises:
            KeyError: 会话不存在
            ValueError: 参数无效
            RuntimeError: 会话已关闭
        """
        session = self._get_session(task_id)
        if not selector or not isinstance(selector, str):
            raise ValueError("selector 不能为空")
        if not isinstance(text, str):
            raise ValueError("text 必须是字符串")
        return self._simulate_type_text(session, selector.strip(), text)

    def screenshot(self, task_id: str) -> Dict[str, Any]:
        """截取当前页面截图.

        Args:
            task_id: 会话 ID

        Returns:
            截图结果 {"data_url": "data:image/png;base64,...", ...}

        Raises:
            KeyError: 会话不存在
            RuntimeError: 会话已关闭
        """
        session = self._get_session(task_id)
        return self._simulate_screenshot(session)

    def get_console(self, task_id: str) -> List[Dict[str, str]]:
        """获取控制台日志.

        Args:
            task_id: 会话 ID

        Returns:
            控制台日志列表

        Raises:
            KeyError: 会话不存在
            RuntimeError: 会话已关闭
        """
        session = self._get_session(task_id)
        return list(session.console_logs)

    def close(self, task_id: str) -> Dict[str, Any]:
        """关闭指定会话.

        Args:
            task_id: 会话 ID

        Returns:
            关闭结果 {"success": True, "session_id": task_id}

        Raises:
            KeyError: 会话不存在
        """
        if task_id not in self._sessions:
            raise KeyError(f"会话不存在: {task_id}")
        session = self._sessions[task_id]
        session.closed = True
        logger.info("关闭会话: %s", task_id)
        return {"success": True, "session_id": task_id, "url": session.url}

    def close_all(self) -> Dict[str, Any]:
        """关闭所有会话.

        Returns:
            关闭结果 {"closed_count": N, "session_ids": [...]}
        """
        ids = list(self._sessions.keys())
        for sid in ids:
            self._sessions[sid].closed = True
        count = len(ids)
        self._sessions.clear()
        logger.info("关闭全部 %d 个会话", count)
        return {"closed_count": count, "session_ids": ids}

    # ------------------------------------------------------------------
    # 会话管理
    # ------------------------------------------------------------------

    def _get_session(self, task_id: str) -> BrowserSession:
        """获取会话,校验状态.

        Args:
            task_id: 会话 ID

        Returns:
            BrowserSession 实例

        Raises:
            KeyError: 会话不存在
            RuntimeError: 会话已关闭
        """
        if task_id not in self._sessions:
            raise KeyError(f"会话不存在: {task_id}")
        session = self._sessions[task_id]
        if session.closed:
            raise RuntimeError(f"会话已关闭: {task_id}")
        return session

    @property
    def active_sessions(self) -> int:
        """当前活跃会话数 (未关闭).

        Returns:
            活跃会话数量
        """
        return sum(1 for s in self._sessions.values() if not s.closed)

    @property
    def all_session_ids(self) -> List[str]:
        """所有会话 ID 列表.

        Returns:
            会话 ID 字符串列表
        """
        return list(self._sessions.keys())

    # ------------------------------------------------------------------
    # 模拟模式 — 无需真实浏览器
    # ------------------------------------------------------------------

    def _simulate_navigate(self, session_id: str, url: str) -> BrowserSession:
        """模拟导航操作,生成合理的模拟响应.

        Args:
            session_id: 会话 ID
            url: 目标 URL

        Returns:
            模拟的 BrowserSession
        """
        parsed = urlparse(url)
        domain = parsed.netloc or "unknown"
        title = f"{domain} - Page"

        # 根据 URL 生成模拟 snapshot
        snapshot = self._generate_mock_snapshot(url)

        return BrowserSession(
            session_id=session_id,
            url=url,
            title=title,
            snapshot=snapshot,
            console_logs=[],
            history=[url],
        )

    def _simulate_snapshot(self, session: BrowserSession) -> Dict[str, Any]:
        """生成模拟 accessibility tree 快照.

        Args:
            session: 当前会话

        Returns:
            ariaSnapshot 风格字典
        """
        return self._generate_mock_snapshot(session.url)

    def _simulate_click(self, session: BrowserSession, selector: str) -> Dict[str, Any]:
        """模拟点击操作.

        Args:
            session: 当前会话
            selector: 元素选择器

        Returns:
            点击结果
        """
        # 记录点击到 console_logs
        log_entry = {
            "type": "info",
            "text": f"Click triggered on {selector}",
            "timestamp": datetime.now().isoformat(),
        }
        session.console_logs.append(log_entry)

        return {
            "success": True,
            "selector": selector,
            "session_id": session.session_id,
        }

    def _simulate_type_text(
        self, session: BrowserSession, selector: str, text: str
    ) -> Dict[str, Any]:
        """模拟输入文本.

        Args:
            session: 当前会话
            selector: 元素选择器
            text: 输入的文本

        Returns:
            输入结果
        """
        log_entry = {
            "type": "info",
            "text": f"Typed '{text}' into {selector}",
            "timestamp": datetime.now().isoformat(),
        }
        session.console_logs.append(log_entry)

        return {
            "success": True,
            "selector": selector,
            "text": text,
            "session_id": session.session_id,
        }

    def _simulate_screenshot(self, session: BrowserSession) -> Dict[str, Any]:
        """模拟截图操作.

        Args:
            session: 当前会话

        Returns:
            截图结果 (data URL)
        """
        # 最小 1x1 透明 PNG base64

        minimal_png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde"
            b"\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05"
            b"\x18\xd8N"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        b64 = base64.b64encode(minimal_png).decode()
        data_url = f"data:image/png;base64,{b64}"

        return {
            "success": True,
            "data_url": data_url,
            "width": 1,
            "height": 1,
            "session_id": session.session_id,
        }

    @staticmethod
    def _generate_mock_snapshot(url: str) -> Dict[str, Any]:
        """生成模拟 accessibility tree snapshot.

        格式对标 ariaSnapshot,元素通过 @eN 编号引用.

        Args:
            url: 页面 URL

        Returns:
            模拟 accessibility tree 字典
        """
        parsed = urlparse(url)
        domain = parsed.netloc or "unknown"
        path = parsed.path or "/"

        return {
            "url": url,
            "title": f"{domain} - Page",
            "nodes": [
                {"ref": "@e1", "role": "document", "name": ""},
                {"ref": "@e2", "role": "heading", "name": f"Welcome to {domain}", "level": 1},
                {"ref": "@e3", "role": "link", "name": "Home", "href": url},
                {"ref": "@e4", "role": "link", "name": "About", "href": f"{url}/about"},
                {"ref": "@e5", "role": "link", "name": "Contact", "href": f"{url}/contact"},
                {"ref": "@e6", "role": "paragraph", "name": f"Welcome to our page at {path}."},
                {"ref": "@e7", "role": "textbox", "name": "Search", "placeholder": "Search..."},
                {"ref": "@e8", "role": "button", "name": "Submit"},
                {"ref": "@e9", "role": "list", "name": "Navigation"},
                {"ref": "@e10", "role": "listitem", "name": "Item 1"},
            ],
            "node_count": 10,
            "generated_at": datetime.now().isoformat(),
        }
