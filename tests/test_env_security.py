"""Elution 环境变量安全模块测试。

测试矩阵:
  1. Tier-1 变量检测 — GH_TOKEN, *_BOT_TOKEN, *_WEBHOOK_URL 等
  2. Tier-2 变量检测 — *_API_KEY, *_SECRET_KEY, PASSWORD 后缀等
  3. 安全前缀检测 — PATH, HOME, LANG, TERM, HERMES_ 等
  4. 敏感变量检测综合 — is_sensitive_env_var 入口
  5. scrub_env 清洗 — 剥离/保留/继承/passthrough 行为
  6. 便捷函数 — get_sensitive_var_names / get_stripped_vars
"""

import sys

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.env_security import (
    _is_tier1_variable,
    _is_tier2_variable,
    _is_safe_variable,
    is_safe_variable,
    is_sensitive_env_var,
    scrub_env,
    get_sensitive_var_names,
    get_stripped_vars,
)

# ──────────────────────────────────────────────────────────────────────
# 1. Tier-1 变量检测
# ──────────────────────────────────────────────────────────────────────

def test_gh_token_tier1():
    assert _is_tier1_variable("GH_TOKEN") is True

def test_github_token_tier1():
    assert _is_tier1_variable("GITHUB_TOKEN") is True

def test_telegram_bot_token_tier1():
    assert _is_tier1_variable("TELEGRAM_BOT_TOKEN") is True

def test_discord_bot_token_tier1():
    assert _is_tier1_variable("DISCORD_BOT_TOKEN") is True

def test_slack_bot_token_tier1():
    assert _is_tier1_variable("SLACK_BOT_TOKEN") is True

def test_custom_bot_token_tier1():
    """自定义 *_BOT_TOKEN 后缀也应被 Tier-1 捕获"""
    assert _is_tier1_variable("MY_CUSTOM_BOT_TOKEN") is True
    assert _is_tier1_variable("SIGNAL_BOT_TOKEN") is True

def test_webhook_url_tier1():
    """*_WEBHOOK_URL 后缀被 Tier-1 捕获"""
    assert _is_tier1_variable("DISCORD_WEBHOOK_URL") is True
    assert _is_tier1_variable("CUSTOM_WEBHOOK_URL") is True

def test_webhook_secret_tier1():
    """*_WEBHOOK_SECRET 后缀被 Tier-1 捕获"""
    assert _is_tier1_variable("SLACK_WEBHOOK_SECRET") is True
    assert _is_tier1_variable("ANY_WEBHOOK_SECRET") is True


# ──────────────────────────────────────────────────────────────────────
# 2. Tier-2 变量检测
# ──────────────────────────────────────────────────────────────────────

def test_openai_api_key_tier2():
    assert _is_tier2_variable("OPENAI_API_KEY") is True

def test_anthropic_api_key_tier2():
    assert _is_tier2_variable("ANTHROPIC_API_KEY") is True

def test_custom_api_key_tier2():
    """自定义 *_API_KEY 后缀被 Tier-2 捕获"""
    assert _is_tier2_variable("MY_SERVICE_API_KEY") is True
    assert _is_tier2_variable("CUSTOM_API_KEY") is True

def test_secret_key_tier2():
    """*_SECRET_KEY 后缀被 Tier-2 捕获"""
    assert _is_tier2_variable("DJANGO_SECRET_KEY") is True
    assert _is_tier2_variable("MY_ACCESS_KEY") is True

def test_password_suffix_tier2():
    """PASSWORD 后缀被 Tier-2 的通用正则捕获"""
    assert _is_tier2_variable("DB_PASSWORD") is True
    assert _is_tier2_variable("MYSQL_PASSWORD") is True

def test_auth_suffix_tier2():
    """AUTH 后缀被 Tier-2 的通用正则捕获"""
    assert _is_tier2_variable("SMTP_AUTH") is True
    assert _is_tier2_variable("MY_AUTH") is True

def test_dsn_suffix_tier2():
    """DSN 后缀被 Tier-2 的通用正则捕获"""
    assert _is_tier2_variable("DATABASE_DSN") is True
    assert _is_tier2_variable("REDIS_DSN") is True

def test_private_key_suffix_tier2():
    """PRIVATE_KEY 后缀被 Tier-2 的通用正则捕获"""
    assert _is_tier2_variable("SSH_PRIVATE_KEY") is True
    assert _is_tier2_variable("RSA_PRIVATE_KEY") is True


# ──────────────────────────────────────────────────────────────────────
# 3. 安全前缀检测
# ──────────────────────────────────────────────────────────────────────

def test_path_safe():
    assert is_safe_variable("PATH") is True
    assert _is_safe_variable("PATH") is True

def test_home_safe():
    assert is_safe_variable("HOME") is True

def test_lang_safe():
    assert is_safe_variable("LANG") is True
    assert is_safe_variable("LANGUAGE") is True
    assert is_safe_variable("LC_ALL") is True

def test_term_safe():
    assert is_safe_variable("TERM") is True
    assert is_safe_variable("TMPDIR") is True
    assert is_safe_variable("SHELL") is True

def test_hermes_prefix_safe():
    assert is_safe_variable("HERMES_HOME") is True
    assert is_safe_variable("HERMES_PROFILE") is True
    assert is_safe_variable("HERMES_SOME_RANDOM_VAR") is True
    assert is_safe_variable("WSL_DISTRO_NAME") is True


# ──────────────────────────────────────────────────────────────────────
# 4. 敏感变量检测综合
# ──────────────────────────────────────────────────────────────────────

def test_sensitive_returns_true_tier1():
    assert is_sensitive_env_var("GH_TOKEN") is True
    assert is_sensitive_env_var("MY_BOT_TOKEN") is True
    assert is_sensitive_env_var("ANY_WEBHOOK_URL") is True

def test_sensitive_returns_true_tier2():
    assert is_sensitive_env_var("OPENAI_API_KEY") is True
    assert is_sensitive_env_var("CUSTOM_API_KEY") is True
    assert is_sensitive_env_var("DB_PASSWORD") is True

def test_sensitive_returns_false_safe():
    assert is_sensitive_env_var("PATH") is False
    assert is_sensitive_env_var("HOME") is False
    assert is_sensitive_env_var("LANG") is False
    assert is_sensitive_env_var("HERMES_PROFILE") is False


# ──────────────────────────────────────────────────────────────────────
# 5. scrub_env 清洗
# ──────────────────────────────────────────────────────────────────────

def test_strips_tier1_always():
    """Tier-1 变量始终被剥离"""
    env = {"GH_TOKEN": "gh_xxx", "PATH": "/usr/bin"}
    result = scrub_env(env)
    assert "GH_TOKEN" not in result
    assert "PATH" in result

def test_strips_tier2_default():
    """默认情况下 Tier-2 变量被剥离"""
    env = {"OPENAI_API_KEY": "sk-xxx", "HOME": "/root"}
    result = scrub_env(env)
    assert "OPENAI_API_KEY" not in result
    assert "HOME" in result

def test_keeps_tier2_inherit():
    """inherit_credentials=True 时保留 Tier-2 变量"""
    env = {"OPENAI_API_KEY": "sk-xxx", "PATH": "/usr/bin"}
    result = scrub_env(env, inherit_credentials=True)
    assert result["OPENAI_API_KEY"] == "sk-xxx"
    assert result["PATH"] == "/usr/bin"

def test_passthrough_tier2():
    """passthrough 可以放行 Tier-2 变量"""
    env = {"MY_SERVICE_API_KEY": "abc", "HOME": "/root"}
    result = scrub_env(env, passthrough={"MY_SERVICE_API_KEY"})
    assert result["MY_SERVICE_API_KEY"] == "abc"

def test_passthrough_does_not_bypass_tier1():
    """passthrough 无法绕过 Tier-1 剥离"""
    env = {"GH_TOKEN": "gh_xxx", "HOME": "/root"}
    result = scrub_env(env, passthrough={"GH_TOKEN"})
    assert "GH_TOKEN" not in result

def test_keeps_safe_prefixes():
    """安全前缀变量始终保留"""
    env = {
        "PATH": "/usr/bin",
        "HOME": "/root",
        "LANG": "en_US.UTF-8",
        "TERM": "xterm",
        "HERMES_HOME": "/home/user/.hermes",
    }
    result = scrub_env(env)
    assert result == env

def test_blocks_unknown_vars():
    """非安全、非 passthrough、非 Tier-1/Tier-2 的未知变量被阻止"""
    env = {"SOME_RANDOM_VAR": "value", "PATH": "/usr/bin"}
    result = scrub_env(env)
    assert "SOME_RANDOM_VAR" not in result
    assert "PATH" in result

def test_empty_env():
    """空环境返回空字典"""
    result = scrub_env({})
    assert result == {}

def test_none_env():
    """None 环境不会抛出异常（会 fallback 到 os.environ）"""
    result = scrub_env(None)
    assert isinstance(result, dict)
    # PATH 应保留
    assert "PATH" in result

def test_stripped_count_reasonable():
    """剥离数量合理 — 用一个大环境验证"""
    env = {
        "PATH": "/usr/bin",
        "HOME": "/root",
        "GH_TOKEN": "gh_xxx",
        "OPENAI_API_KEY": "sk-xxx",
        "TELEGRAM_BOT_TOKEN": "bot_xxx",
        "LANG": "en_US",
        "MY_API_KEY": "key_xxx",
        "DB_PASSWORD": "pass_xxx",
        "DISCORD_WEBHOOK_URL": "https://...",
        "UNKNOWN_VAR": "val",
    }
    result = scrub_env(env)
    # 应保留: PATH, HOME, LANG (3个安全前缀)
    assert len(result) == 3
    assert set(result.keys()) == {"PATH", "HOME", "LANG"}


# ──────────────────────────────────────────────────────────────────────
# 6. get_sensitive_var_names / get_stripped_vars
# ──────────────────────────────────────────────────────────────────────

def test_sensitive_names_returns_list():
    env = {"GH_TOKEN": "x", "OPENAI_API_KEY": "y", "PATH": "/usr/bin"}
    result = get_sensitive_var_names(env)
    assert isinstance(result, list)
    assert "GH_TOKEN" in result
    assert "OPENAI_API_KEY" in result
    assert "PATH" not in result

def test_stripped_vars_returns_list():
    env = {"GH_TOKEN": "x", "OPENAI_API_KEY": "y", "PATH": "/usr/bin", "LANG": "en"}
    result = get_stripped_vars(env)
    assert isinstance(result, list)
    assert "GH_TOKEN" in result
    assert "OPENAI_API_KEY" in result
    assert "PATH" not in result
    assert "LANG" not in result

def test_empty_returns_empty():
    assert get_sensitive_var_names({}) == []
    assert get_stripped_vars({}) == []
