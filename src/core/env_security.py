"""环境变量安全模块 — 凭证剥离与环境隔离。

设计哲学
--------
借鉴 Hermes environments/local.py + env_passthrough.py 的双层清洗机制：

1. **Tier-1 始终剥离** — gateway tokens、GitHub auth、bot tokens 等
2. **Tier-2 条件剥离** — LLM provider keys（inherit_credentials=True 时保留）
3. **安全前缀白名单** — PATH, HOME, LANG, TERM, TMPDIR 等系统必需变量
4. **Fail-closed** — 导入失败时拒绝所有 passthrough

安全原则
--------
- 子进程不应继承不必要的凭证
- 用户可声明所需环境变量（passthrough），但 Hermes 管理凭证永远不可传递
- 变量名后缀匹配（_TOKEN, _SECRET, _API_KEY, _PASSWORD, _AUTH）
"""

from __future__ import annotations

import re
from typing import Final


# ──────────────────────────────────────────────────────────────────────
# Tier-1: 始终剥离的凭证变量名
# ──────────────────────────────────────────────────────────────────────

_TIER1_EXACT: Final[frozenset[str]] = frozenset({
    # GitHub
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GITHUB_APP_ID",
    "GITHUB_APP_PRIVATE_KEY",
    "GITHUB_APP_PRIVATE_KEY_FILE",
    # Gateway / Messaging
    "TELEGRAM_BOT_TOKEN",
    "DISCORD_BOT_TOKEN",
    "SLACK_BOT_TOKEN",
    "SIGNAL_BOT_TOKEN",
    "WHATSAPP_BOT_TOKEN",
    "GATEWAY_ALLOWED_USERS",
    # Remote compute
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "DAYTONA_API_KEY",
    # Email
    "EMAIL_PASSWORD",
    "EMAIL_AUTH_TOKEN",
    # Home Assistant
    "HASS_TOKEN",
    # Dashboard
    "DASHBOARD_SESSION_TOKEN",
    # SSH
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
})

# Tier-1 后缀模式
_TIER1_SUFFIXES: Final[frozenset[str]] = frozenset({
    "_BOT_TOKEN",
    "_WEBHOOK_URL",
    "_WEBHOOK_SECRET",
})


# ──────────────────────────────────────────────────────────────────────
# Tier-2: 条件剥离的 LLM provider 凭证
# ──────────────────────────────────────────────────────────────────────

_TIER2_EXACT: Final[frozenset[str]] = frozenset({
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_AI_STUDIO_API_KEY",
    "DEEPSEEK_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "TOGETHER_API_KEY",
    "PERPLEXITY_API_KEY",
    "COHERE_API_KEY",
    "MISTRAL_API_KEY",
    "NVIDIA_API_KEY",
    "FIREWORKS_API_KEY",
    "ANYSCALE_API_KEY",
    "REPLICATE_API_KEY",
    "VOYAGE_API_KEY",
    "GROQ_API_KEY",
    "HUGGINGFACE_TOKEN",
    "HUGGINGFACE_API_KEY",
    "HF_TOKEN",
    "HF_API_KEY",
    "OLLAMA_HOST",
    # OpenRouter
    "OPENROUTER_API_KEY",
})

# Tier-2 后缀模式
_TIER2_SUFFIXES: Final[frozenset[str]] = frozenset({
    "_API_KEY",
    "_API_SECRET",
    "_SECRET_KEY",
    "_ACCESS_KEY",
})


# ──────────────────────────────────────────────────────────────────────
# 安全前缀白名单 — 系统必需变量，始终放行
# ──────────────────────────────────────────────────────────────────────

_SAFE_PREFIXES: Final[frozenset[str]] = frozenset({
    "PATH",
    "HOME",
    "LANG",
    "LANGUAGE",
    "LC_",
    "TERM",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SHELL",
    "USER",
    "LOGNAME",
    "PWD",
    "OLDPWD",
    "HOSTNAME",
    "HOSTTYPE",
    "OSTYPE",
    "MACHTYPE",
    "DISPLAY",
    "XDG_",
    "WAYLAND_",
    "COLORTERM",
    "EDITOR",
    "VISUAL",
    "PAGER",
    "LESS",
    "MANPATH",
    "INFOPATH",
    "LOCPATH",
    "INPUTRC",
    "COLUMNS",
    "LINES",
    # Python
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    "PYTHONFAULTHANDLER",
    "PYTHONHASHSEED",
    # Virtual env (needed for proper execution)
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    # Windows (WSL)
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "windir",
    "WSL_",
    # Hermes operational
    "HERMES_HOME",
    "HERMES_PROFILE",
    "HERMES_CONFIG",
    "HERMES_ENV",
    "HERMES_",
})


# ──────────────────────────────────────────────────────────────────────
# 检测函数
# ──────────────────────────────────────────────────────────────────────

def _is_tier1_variable(name: str) -> bool:
    """检查是否为 Tier-1 凭证变量（始终剥离）。

    Args:
        name: 环境变量名

    Returns:
        True 如果应始终剥离
    """
    if name in _TIER1_EXACT:
        return True
    for suffix in _TIER1_SUFFIXES:
        if name.endswith(suffix):
            return True
    return False


def _is_tier2_variable(name: str) -> bool:
    """检查是否为 Tier-2 凭证变量（条件剥离）。

    Args:
        name: 环境变量名

    Returns:
        True 如果应条件剥离
    """
    if name in _TIER2_EXACT:
        return True
    for suffix in _TIER2_SUFFIXES:
        if name.endswith(suffix):
            return True
    # 通用敏感后缀
    if re.search(r'(?:SECRET|TOKEN|PASSWORD|CREDENTIAL|AUTH|DSN|PRIVATE_KEY)\b', name, re.IGNORECASE):
        return True
    return False


def _is_safe_variable(name: str) -> bool:
    """检查是否为安全前缀白名单中的变量。

    Args:
        name: 环境变量名

    Returns:
        True 如果属于安全白名单
    """
    for prefix in _SAFE_PREFIXES:
        if name.startswith(prefix):
            return True
    return False


def is_safe_variable(name: str) -> bool:
    """检查是否为安全前缀白名单中的变量。

    Args:
        name: 环境变量名

    Returns:
        True 如果属于安全白名单
    """
    return _is_safe_variable(name)


def is_sensitive_env_var(name: str) -> bool:
    """检查环境变量是否为敏感凭证。

    Args:
        name: 环境变量名

    Returns:
        True 如果变量包含敏感凭证
    """
    return _is_tier1_variable(name) or _is_tier2_variable(name)


# ──────────────────────────────────────────────────────────────────────
# 环境变量清洗
# ──────────────────────────────────────────────────────────────────────

def scrub_env(
    env: dict[str, str] | None = None,
    *,
    inherit_credentials: bool = False,
    passthrough: set[str] | None = None,
) -> dict[str, str]:
    """清洗环境变量，剥离凭证变量。

    清洗规则优先级:
    1. Passthrough 白名单 → 放行（但 Hermes 管理凭证除外）
    2. Tier-1 凭证 → 始终剥离
    3. Tier-2 凭证 → inherit_credentials=False 时剥离
    4. 安全前缀 → 放行
    5. 其余 → 阻止

    Args:
        env: 原始环境变量字典（None 则使用 os.environ）
        inherit_credentials: 是否保留凭证变量（仅影响 Tier-2）
        passthrough: 用户声明的放行变量名集合

    Returns:
        清洗后的环境变量字典
    """
    import os
    if env is None:
        env = dict(os.environ)

    if passthrough is None:
        passthrough = set()

    cleaned: dict[str, str] = {}
    stripped_count = 0

    for name, value in env.items():
        # Tier-1 始终剥离（passthrough 也无法绕过）
        if _is_tier1_variable(name):
            stripped_count += 1
            continue

        # Tier-2 条件剥离
        if _is_tier2_variable(name) and not inherit_credentials:
            # Passthrough 可以放行 Tier-2（非 Hermes 管理凭证）
            if name in passthrough:
                cleaned[name] = value
            else:
                stripped_count += 1
                continue
        elif _is_tier2_variable(name):
            # inherit_credentials=True: 保留 Tier-2 凭证
            cleaned[name] = value
            continue

        # 安全前缀白名单
        if _is_safe_variable(name):
            cleaned[name] = value
            continue

        # Passthrough 白名单放行
        if name in passthrough:
            cleaned[name] = value
            continue

        # 其余阻止
        stripped_count += 1

    return cleaned


# ──────────────────────────────────────────────────────────────────────
# 便捷函数
# ──────────────────────────────────────────────────────────────────────

def get_sensitive_var_names(env: dict[str, str] | None = None) -> list[str]:
    """获取环境中的所有敏感变量名列表。

    Args:
        env: 环境变量字典（None 则使用 os.environ）

    Returns:
        敏感变量名列表
    """
    import os
    if env is None:
        env = dict(os.environ)

    return [name for name in env if is_sensitive_env_var(name)]


def get_stripped_vars(env: dict[str, str] | None = None) -> list[str]:
    """获取会被默认清洗策略剥离的变量名列表。

    Args:
        env: 环境变量字典（None 则使用 os.environ）

    Returns:
        会被剥离的变量名列表
    """
    import os
    if env is None:
        env = dict(os.environ)

    stripped = []
    for name in env:
        if _is_tier1_variable(name):
            stripped.append(name)
        elif _is_tier2_variable(name) and not _is_safe_variable(name):
            stripped.append(name)
    return stripped
