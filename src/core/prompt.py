"""Elution 系统提示构建模块。

采用三层架构，参考 Hermes Agent 的系统提示组装策略：
- **stable**   — 身份信息、工具指南、技能提示、环境提示、平台提示（会话期间不变）
- **context**  — 上下文文件（AGENTS.md 等）、用户提供的 system_message
- **volatile** — 内存快照、用户画像、时间戳、模型/提供商信息（每轮可能变化）

三层以 ``\\n\\n`` 拼接，stable 层在前以最大化上游前缀缓存命中率。
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ============================================================================
# 枚举与配置
# ============================================================================

class PromptLayer(Enum):
    """系统提示三层架构。"""
    STABLE = "stable"
    CONTEXT = "context"
    VOLATILE = "volatile"


@dataclass
class PromptConfig:
    """系统提示构建配置。

    Attributes:
        identity: 代理身份声明，作为 stable 层的第一段。
        tool_guidance: 是否注入工具使用指南。
        memory_guidance: 是否注入持久内存指南。
        skills_guidance: 是否注入技能管理指南。
        environment_hints: 是否注入执行环境提示。
        platform_hints: 是否注入平台特定提示。
        context_files: 是否注入上下文文件内容。
        max_system_prompt_chars: 系统提示最大字符数，超过时触发截断。
    """
    identity: str = (
        "You are Elution AI Agent.\n"
        "重要规则：不要用任何猜测的称呼来叫用户，不要叫\"小明\"\"小张\"\"用户\"\"亲\"等。"
        "在用户自我介绍之前，直接用\"你\"(you)来指代对方即可。\n"
        "重要规则：对于概念性问题（关于你自己、关于进化、关于项目等），直接回答，不要调用任何工具。"
        "只有当用户明确要求文件操作、代码执行、网页搜索时才使用工具。"
    )
    tool_guidance: bool = True
    memory_guidance: bool = True
    skills_guidance: bool = True
    environment_hints: bool = True
    platform_hints: bool = True
    context_files: bool = True
    max_system_prompt_chars: int = 32768


# ============================================================================
# 构建器
# ============================================================================

class SystemPromptBuilder:
    """系统提示三层构建器。

    按 stable / context / volatile 三层收集内容，build() 时以 ``\\n\\n``
    拼接。volatile 层可在上下文压缩后通过 reset_volatile() 清空重建。
    """

    def __init__(self, config: PromptConfig | None = None):
        """初始化构建器。

        Args:
            config: 提示配置，默认为 PromptConfig() 使用全部默认值。
        """
        self.config = config or PromptConfig()
        self._stable: list[str] = []
        self._context: list[str] = []
        self._volatile: list[str] = []
        # 注入身份声明作为 stable 层首段
        if self.config.identity:
            self._stable.append(self.config.identity)

    # ------------------------------------------------------------------
    # 分层添加内容
    # ------------------------------------------------------------------

    def add_stable(self, text: str) -> SystemPromptBuilder:
        """添加 stable 层内容（会话期间不变）。

        Args:
            text: 要添加的文本块，空字符串会被跳过。

        Returns:
            self 以支持链式调用。
        """
        if text and text.strip():
            self._stable.append(text.strip())
        return self

    def add_context(self, text: str) -> SystemPromptBuilder:
        """添加 context 层内容（跨会话可能变化）。

        Args:
            text: 要添加的文本块，空字符串会被跳过。

        Returns:
            self 以支持链式调用。
        """
        if text and text.strip():
            self._context.append(text.strip())
        return self

    def add_volatile(self, text: str) -> SystemPromptBuilder:
        """添加 volatile 层内容（每轮可能变化）。

        Args:
            text: 要添加的文本块，空字符串会被跳过。

        Returns:
            self 以支持链式调用。
        """
        if text and text.strip():
            self._volatile.append(text.strip())
        return self

    # ------------------------------------------------------------------
    # 构建输出
    # ------------------------------------------------------------------

    def build(self) -> str:
        """构建完整系统提示字符串。

        三层按 stable -> context -> volatile 顺序以 ``\\n\\n`` 拼接，
        空层会被跳过。

        Returns:
            完整的系统提示字符串。
        """
        parts = self.build_parts()
        return "\n\n".join(
            value for value in (
                parts[PromptLayer.STABLE.value],
                parts[PromptLayer.CONTEXT.value],
                parts[PromptLayer.VOLATILE.value],
            )
            if value
        )

    def build_parts(self) -> dict[str, str]:
        """构建各层分别返回。

        Returns:
            字典，键为层名（stable/context/volatile），值为该层拼接后的字符串。
            空层返回空字符串。
        """
        return {
            PromptLayer.STABLE.value: self._join_layer(self._stable),
            PromptLayer.CONTEXT.value: self._join_layer(self._context),
            PromptLayer.VOLATILE.value: self._join_layer(self._volatile),
        }

    def _join_layer(self, parts: list[str]) -> str:
        """将层内各段落以 ``\\n\\n`` 拼接。

        Args:
            parts: 该层的文本段落列表。

        Returns:
            拼接后的字符串，无段落时返回空字符串。
        """
        filtered = [p.strip() for p in parts if p and p.strip()]
        return "\n\n".join(filtered)

    # ------------------------------------------------------------------
    # 管理与统计
    # ------------------------------------------------------------------

    def reset_volatile(self) -> SystemPromptBuilder:
        """重置 volatile 层（上下文压缩后重建用）。

        只清空 volatile 层，stable 和 context 层保持不变。
        返回 self 以支持链式调用。
        """
        self._volatile = []
        return self

    def token_estimate(self) -> int:
        """估算系统提示的 token 数量。

        采用简化的 chars/4 规则。

        Returns:
            估算的 token 数量（向上取整）。
        """
        total_chars = self.char_count()
        return (total_chars + 3) // 4

    def char_count(self) -> int:
        """返回当前构建结果的字符总数。

        Returns:
            完整系统提示的字符数。
        """
        return len(self.build())

    def exceeds_limit(self) -> bool:
        """判断当前构建结果是否超过配置的最大字符数。

        Returns:
            True 如果字符数超过 max_system_prompt_chars。
        """
        return self.char_count() > self.config.max_system_prompt_chars


# ============================================================================
# 辅助函数
# ============================================================================

# 已知工具及其功能描述，用于生成工具指南
_TOOL_DESCRIPTIONS: dict[str, str] = {
    "terminal": "在 shell 中执行命令（构建、安装、脚本、网络调用等）",
    "read_file": "读取文本文件内容（带行号和分页）",
    "write_file": "创建或覆盖写入文件内容",
    "patch": "对文件执行精准的查找替换编辑",
    "search_files": "在文件内容中搜索或按文件名查找",
    "process": "管理后台进程（启动、轮询、日志、等待）",
    "vision_analyze": "分析图像和多模态内容",
    "web_search": "搜索互联网获取实时信息",
    "web_fetch": "获取并解析网页内容",
    "memory": "跨会话持久化存储和检索用户偏好与事实",
    "session_search": "搜索历史会话记录以回忆上下文",
    "skill_view": "查看已安装技能的详细内容",
    "skills_list": "列出所有可用技能及其索引",
    "skill_manage": "创建、编辑或删除技能文件",
    "mcp": "通过 MCP 协议调用外部工具服务器",
    "delegate_task": "将子任务委托给独立子代理执行",
}


def build_tool_guidance(tool_names: list[str]) -> str:
    """根据可用工具名生成工具使用指南。

    Args:
        tool_names: 已加载的工具名称列表。

    Returns:
        格式化的工具指南字符串，工具为空时返回空字符串。
    """
    if not tool_names:
        return ""

    # 过滤出已知工具并生成描述行
    lines: list[str] = ["## 可用工具"]
    for name in sorted(tool_names):
        desc = _TOOL_DESCRIPTIONS.get(name, f"工具: {name}")
        lines.append(f"- **{name}**: {desc}")

    guidance = "\n".join(lines)
    guidance += (
        "\n\n你拥有这些工具来完成任务。当需要采取行动时，"
        "请直接使用工具而不是描述你会做什么。"
        "优先使用工具获取准确信息，避免凭空猜测或假设。"
    )
    return guidance


def build_memory_block(memory_text: str, user_profile: str) -> str:
    """构建 volatile 层的内存块。

    Args:
        memory_text: 持久化内存内容快照。
        user_profile: 用户画像/偏好描述。

    Returns:
        格式化的内存块字符串，两者均为空时返回空字符串。
    """
    parts: list[str] = []

    if memory_text and memory_text.strip():
        parts.append(f"## 持久化内存\n{memory_text.strip()}")

    if user_profile and user_profile.strip():
        parts.append(f"## 用户画像\n{user_profile.strip()}")

    if not parts:
        return ""

    return "\n\n".join(parts)


def build_timestamp_line(
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
) -> str:
    """构建时间戳/会话元信息行。

    生成日期行（精确到日期而非分钟，以保持系统提示在一天内字节稳定），
    可选附加 session_id、model 和 provider。

    Args:
        session_id: 会话唯一标识符。
        model: 使用的模型名称。
        provider: 模型提供商名称。

    Returns:
        格式化的时间戳行字符串。
    """
    now = datetime.datetime.now()
    # 使用日期格式（非分钟精度），保持系统提示在一天内稳定
    lines = [f"Conversation started: {now.strftime('%A, %B %d, %Y')}"]

    if session_id:
        lines.append(f"Session ID: {session_id}")
    if model:
        lines.append(f"Model: {model}")
    if provider:
        lines.append(f"Provider: {provider}")

    return "\n".join(lines)


def build_environment_hint(
    platform: Optional[str] = None,
    python_version: Optional[str] = None,
    cwd: Optional[str] = None,
) -> str:
    """构建执行环境提示。

    告知代理其运行环境以便正确转换路径和适配行为。

    Args:
        platform: 操作系统平台标识（如 linux, win32, darwin, wsl）。
        python_version: Python 版本字符串。
        cwd: 当前工作目录。

    Returns:
        格式化的环境提示字符串，参数全空时返回空字符串。
    """
    parts: list[str] = []
    has_info = False

    if platform:
        platform_lower = platform.lower().strip()
        has_info = True
        # 注意: 使用精确匹配或更具体的前缀检查，避免 "darwin" 匹配到 "win"（因 darwin 包含 win）
        if platform_lower == "linux" or platform_lower.startswith("linux"):
            parts.append(
                "你正在 Linux 环境中运行。"
            )
        elif platform_lower == "darwin" or platform_lower.startswith("darwin"):
            parts.append(
                "你正在 macOS 环境中运行。"
            )
        elif platform_lower == "win32" or platform_lower.startswith("win"):
            parts.append(
                "你正在 Windows 环境中运行。"
            )
        elif platform_lower == "wsl" or "wsl" in platform_lower:
            parts.append(
                "你正在 WSL（Windows Subsystem for Linux）中运行。"
                "Windows 主机文件系统挂载在 /mnt/ 下（/mnt/c/ 为 C: 盘等）。"
            )
        else:
            parts.append(f"你正在 {platform} 环境中运行。")

    if python_version:
        has_info = True
        parts.append(f"Python 版本: {python_version}")

    if cwd:
        has_info = True
        parts.append(f"当前工作目录: {cwd}")

    if not has_info:
        return ""

    return "\n".join(parts)


def truncate_system_prompt(prompt: str, max_chars: int) -> str:
    """截断系统提示，优先保留 stable 层。

    当系统提示超过最大字符限制时，按以下策略截断：
    1. 保持 stable 层完整（身份信息不可丢失）
    2. 优先截断 context 层
    3. 必要时截断 volatile 层

    Args:
        prompt: 完整的系统提示字符串。
        max_chars: 最大字符数限制。

    Returns:
        截断后的系统提示，保证不超过 max_chars。
    """
    if len(prompt) <= max_chars:
        return prompt

    # 尝试按三层分离：用 \\n\\n 分割后推断层边界
    # 由于我们不知道确切的层边界，采用保守策略：
    # 从末尾向前截断 volatile/context 内容，保留开头（stable 层）
    segments = prompt.split("\n\n")
    if not segments:
        return prompt[:max_chars]

    # 保留 stable 层（第一个段）始终完整
    # 如果只有一个段，直接截断
    if len(segments) == 1:
        return prompt[:max_chars]

    # 策略：保留第一个段（stable 身份），然后从后往前移除段
    result_parts: list[str] = [segments[0]]
    remaining_segments = segments[1:]

    # 从最近（volatile）向远（context）尝试保留
    for seg in reversed(remaining_segments):
        candidate = "\n\n".join(result_parts + [seg])
        if len(candidate) <= max_chars:
            result_parts.append(seg)
        # 否则跳过该段（截断）

    # 反转恢复正确顺序（因为我们是 reversed 添加的）
    # segments[0] 在位置 0，后面的是从后往前加的，需要重新排序
    stable_part = result_parts[0]
    other_parts = result_parts[1:]
    # other_parts 是从后往前加的，反转回正序
    other_parts.reverse()
    final = "\n\n".join([stable_part] + other_parts)

    # 最终兜底：如果还是超长，硬性截断
    if len(final) > max_chars:
        final = prompt[:max_chars]

    return final
