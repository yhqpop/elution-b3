"""
Elution Memory Provider - 可插拔记忆提供者接口

逆向分析来源: Hermes memory_provider.py (MemoryProvider ABC, ~315行)

核心设计:
Hermes 的记忆系统分为两层:
1. MemoryStore: 内置的文件记忆(MEMORY.md / USER.md),固定存在
2. MemoryProvider: 外部记忆后端插件(Honcho, Hindsight, Mem0等)

MemoryProvider 是一个 ABC(抽象基类),定义了一套标准接口:
- 生命周期钩子: initialize, shutdown
- 每轮钩子: prefetch(轮询前), sync_turn(轮询后)
- 系统提示: system_prompt_block(注入静态文本)
- 工具: get_tool_schemas, handle_tool_call
- 事件: on_session_switch, on_session_end, on_pre_compress

关键设计决策:
- 只允许一个外部 provider 同时运行(防止 schema 膨胀)
- 每个 provider 是独立的,互不干扰
- sync_turn 在后台线程执行,不会阻塞用户看到回复
- prefetch 结果注入系统提示,模型可据此"回忆"
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class MemoryProvider(ABC):
    """
    可插拔记忆提供者抽象基类。

    实现此类可创建自定义记忆后端。支持:
    - 向量数据库(语义记忆检索)
    - 图数据库(关系记忆)
    - 外部 API(云端记忆)
    - 纯上下文提供者(只 prefetch,不持久化)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """提供者短名称(如 'vector', 'graph', 'builtin')。"""

    # ------------------------------------------------------------------
    # 核心生命周期(必须实现)
    # ------------------------------------------------------------------

    @abstractmethod
    def is_available(self) -> bool:
        """检查是否配置完成且可用。
        不发起网络调用,只检查配置和依赖。"""

    @abstractmethod
    def initialize(self, session_id: str, **kwargs) -> None:
        """初始化会话。
        创建资源、建立连接、启动后台线程等。
        kwargs 包含: hermes_home, platform, agent_context 等。"""

    @abstractmethod
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """返回此 provider 暴露的工具 schema 列表。
        格式: [{"name": "...", "description": "...", "parameters": {...}}]
        纯上下文 provider 返回 []。"""

    # ------------------------------------------------------------------
    # 核心行为(默认空实现,可选覆盖)
    # ------------------------------------------------------------------

    def system_prompt_block(self) -> str:
        """返回注入系统提示的静态文本。
        用于提供者的使用说明、状态信息等。
        返回空字符串表示跳过。"""
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """为下一轮检索相关上下文。
        在每次 API 调用前执行。返回格式化文本注入上下文,
        或空字符串表示无相关内容。
        要求快速执行——实际检索应在后台线程。"""
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """在后台排队一次检索请求。
        在每轮结束后调用,结果将在下一轮 prefetch() 中取用。
        默认无操作。"""
        pass

    def sync_turn(self, user_content: str, assistant_content: str,
                  *, session_id: str = "",
                  messages: Optional[List[Dict[str, Any]]] = None) -> None:
        """持久化完成的轮次到后端。
        应在后台异步执行,不阻塞主流程。"""
        pass

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        """处理此 provider 的工具调用。返回 JSON 字符串。"""
        raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

    def shutdown(self) -> None:
        """清理关闭——刷新队列、关闭连接。"""
        pass

    # ------------------------------------------------------------------
    # 可选事件钩子(覆盖以启用)
    # ------------------------------------------------------------------

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        """每轮开始时调用。用于计数、范围管理、定期维护。"""
        pass

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """会话结束时调用。用于摘要提取、事实整理等。
        仅在真正的会话边界触发,非每轮。"""
        pass

    def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "",
                          reset: bool = False, rewound: bool = False, **kwargs) -> None:
        """会话 ID 切换时调用。
        触发场景: /resume, /branch, /reset, /new, 上下文压缩。
        provider 应刷新缓存的 per-session 状态。"""
        pass

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        """上下文压缩前调用。
        从即将被丢弃的消息中提取洞察。
        返回文本将包含在压缩摘要提示中。"""
        return ""

    def on_memory_write(self, action: str, target: str, content: str,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
        """内置记忆工具写入时镜像通知。
        action: 'add', 'replace', 'remove'
        target: 'memory', 'user'"""
        pass

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "",
                      **kwargs) -> None:
        """子智能体完成时,通知父智能体的 provider。"""
        pass
