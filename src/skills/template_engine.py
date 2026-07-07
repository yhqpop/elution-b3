"""Elution 技能模板引擎 — Jinja2 模板渲染 + 动态变量替换。

将技能指令模板化,支持:
1. 变量替换: {{ variable_name }} → 运行时值
2. 条件渲染: {% if condition %}...{% endif %}
3. 循环: {% for item in items %}...{% endfor %}
4. 模板继承: {% extends "base.tpl" %} + {% block content %}
5. 部分模板: {% include "partials/header.tpl" %}
6. 过滤器: {{ text | upper }}, {{ items | join(", ") }}
7. 模板缓存: 文件级 mtime 校验,自动重新加载

逆向自 Hermes prompt_builder.py 模板渲染逻辑。

用法:
    engine = TemplateEngine(template_dir="~/.elution/templates")

    # 渲染单个模板
    result = engine.render("system_prompt.tpl", context={"user": "Alice"})

    # 从文件渲染
    result = engine.render_file("/path/to/custom.tpl", context={...})

    # 内联模板字符串
    result = engine.render_string("Hello, {{ name }}!", context={"name": "Bob"})

模板目录结构:
    ~/.elution/templates/
    ├── system_prompt.tpl       — 完整系统提示模板
    ├── partials/
    │   ├── identity.tpl        — 身份块
    │   ├── skills.tpl          — 技能索引块
    │   └── memory.tpl          — 记忆块
    └── agents/
        └── coder.tpl           — 特定角色的系统提示
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# 模板缓存过期时间 (秒)
TEMPLATE_CACHE_TTL = 30

# 是否可用 Jinja2 — 优雅降级到 str.Template
try:
    from jinja2 import Environment, FileSystemLoader, BaseLoader, Template
    from jinja2.exceptions import TemplateSyntaxError, UndefinedError

    HAS_JINJA2 = True
except ImportError:
    from string import Template as StringTemplate  # type: ignore

    HAS_JINJA2 = False


# ====================================================================
# 内置模板变量 (auto_context)
# ====================================================================

def build_auto_context() -> Dict[str, Any]:
    """构建自动模板上下文 — 每次渲染时注入的基础变量。"""
    import os as _os
    import platform as _platform

    now = datetime.now(timezone.utc)

    return {
        "now": now,
        "now_iso": now.isoformat(),
        "now_date": now.strftime("%A, %B %d, %Y"),
        "now_time": now.strftime("%H:%M UTC"),
        "hostname": _platform.node(),
        "platform": _platform.system(),
        "platform_release": _platform.release(),
        "home_dir": str(Path.home()),
        "cwd": _os.getcwd(),
        "python_version": f"{_platform.python_version()}",
    }


# ====================================================================
# Jinja2 过滤器注册
# ====================================================================

def _truncate_filter(text: str, length: int = 200, suffix: str = "...") -> str:
    """截断文本到指定长度。"""
    if len(text) <= length:
        return text
    return text[: length - len(suffix)] + suffix


def _word_count_filter(text: str) -> int:
    """计算词数 (按空白分割) 。"""
    return len(text.split())


def _char_count_filter(text: str) -> int:
    """计算字符数。"""
    return len(text)


def _indent_filter(text: str, spaces: int = 4) -> str:
    """缩进每行文本。"""
    prefix = " " * spaces
    return "\n".join(prefix + line if line.strip() else line for line in text.splitlines())


def _uppercase_first(text: str) -> str:
    """首字母大写。"""
    if not text:
        return text
    return text[0].upper() + text[1:]


# ====================================================================
# 模板引擎类
# ====================================================================

class TemplateEngine:
    """技能模板引擎。

    支持 Jinja2 (推荐) 或 str.Template (优雅降级)。

    Args:
        template_dir: 模板根目录
        auto_reload: 文件变化时是否自动重新加载模板
        cache_ttl: 缓存过期秒数 (0 = 不缓存)
        default_encoding: 默认编码
    """

    def __init__(
        self,
        template_dir: Optional[str] = None,
        auto_reload: bool = True,
        cache_ttl: int = TEMPLATE_CACHE_TTL,
        default_encoding: str = "utf-8",
    ):
        self.template_dir = Path(template_dir or str(Path.home() / ".elution" / "templates"))
        self.auto_reload = auto_reload
        self.cache_ttl = cache_ttl
        self.default_encoding = default_encoding

        # 内部状态
        self._jinja_env: Optional["Environment"] = None
        self._fallback_env: Optional[Object] = None
        self._file_mtimes: Dict[str, float] = {}
        self._last_cache_check: float = 0
        self._render_count: int = 0

    @property
    def is_jinja2(self) -> bool:
        """是否使用 Jinja2 后端。"""
        return HAS_JINJA2

    @property
    def is_ready(self) -> bool:
        """模板目录是否就绪。"""
        return self.template_dir.exists() and self.template_dir.is_dir()

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------

    def render(
        self,
        template_name: str,
        context: Optional[Dict[str, Any]] = None,
        partials_dir: Optional[Path] = None,
    ) -> str:
        """渲染命名模板。

        Args:
            template_name: 模板文件名 (相对于 template_dir)
            context: 模板变量字典
            partials_dir: 可选的部分模板目录

        Returns:
            渲染后的字符串

        Raises:
            FileNotFoundError: 模板不存在
            TemplateError: 渲染失败
        """
        template_path = self.template_dir / template_name
        return self.render_file(str(template_path), context=context, partials_dir=partials_dir)

    def render_file(
        self,
        file_path: str,
        context: Optional[Dict[str, Any]] = None,
        partials_dir: Optional[Path] = None,
    ) -> str:
        """从文件路径渲染模板。

        Args:
            file_path: 模板文件绝对路径
            context: 模板变量字典
            partials_dir: 可选的部分模板目录

        Returns:
            渲染后的字符串
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"模板文件不存在: {file_path}")

        content = path.read_text(encoding=self.default_encoding)

        # 更新 mtime 缓存
        self._update_mtime(str(path))

        return self.render_string(content, context=context, partials_dir=partials_dir)

    def render_string(
        self,
        template_str: str,
        context: Optional[Dict[str, Any]] = None,
        partials_dir: Optional[Path] = None,
    ) -> str:
        """渲染模板字符串。

        Args:
            template_str: 模板内容
            context: 模板变量字典
            partials_dir: 可选的部分模板目录

        Returns:
            渲染后的字符串
        """
        merged_context = self._build_context(context or {})

        # 注入部分模板
        if partials_dir and partials_dir.exists():
            merged_context = self._inject_partials(partials_dir, merged_context)

        self._render_count += 1

        if HAS_JINJA2:
            return self._render_jinja2(template_str, merged_context)
        else:
            return self._render_fallback(template_str, merged_context)

    # ------------------------------------------------------------------
    # Jinja2 后端
    # ------------------------------------------------------------------

    def _get_jinja_env(
        self,
        searchpath: Optional[Path] = None,
    ) -> "Environment":
        """获取或创建 Jinja2 Environment (带缓存)  。"""
        if self._jinja_env is not None:
            return self._jinja_env

        loader: BaseLoader
        if searchpath:
            loader = FileSystemLoader(
                [str(searchpath)],
                encoding=self.default_encoding,
            )
        elif self.is_ready:
            loader = FileSystemLoader(
                [str(self.template_dir)],
                encoding=self.default_encoding,
            )
        else:
            loader = BaseLoader()

        env = Environment(
            loader=loader,
            auto_reload=self.auto_reload,
            autoescape=False,  # 模板是纯文本,不需要 HTML 转义
            trim_blocks=True,
            lstrip_blocks=True,
            undefined=__import__("jinja2").Undefined,  # 允许 {% if undefined_var %} 安全求值
        )

        # 注册自定义过滤器
        env.filters["truncate"] = _truncate_filter
        env.filters["word_count"] = _word_count_filter
        env.filters["char_count"] = _char_count_filter
        env.filters["indent_text"] = _indent_filter
        env.filters["uppercase_first"] = _uppercase_first
        # 内置 join 已经存在,但显式注册以便文档化
        env.filters["join_list"] = lambda items, sep=", ": sep.join(str(i) for i in items)

        self._jinja_env = env
        return env

    def _render_jinja2(
        self,
        template_str: str,
        context: Dict[str, Any],
    ) -> str:
        """使用 Jinja2 渲染模板。"""
        env = self._get_jinja_env()
        try:
            template = env.from_string(template_str)
            return template.render(**context)
        except TemplateSyntaxError as e:
            logger.error("Jinja2 syntax error: %s", e)
            raise TemplateError(f"模板语法错误: {e}") from e
        except UndefinedError as e:
            logger.error("Undefined variable in template: %s", e)
            raise TemplateError(f"未定义变量: {e}") from e

    # ------------------------------------------------------------------
    # 回退后端 (str.Template)
    # ------------------------------------------------------------------

    def _render_fallback(
        self,
        template_str: str,
        context: Dict[str, Any],
    ) -> str:
        """使用 str.Template 渲染模板 (优雅降级)。

        注意: str.Template 只支持 $variable 和 ${variable} 语法,
        不支持 if/for 等控制结构。
        """
        try:
            template = StringTemplate(template_str)
            # str.Template 使用 $var 语法,需要将 {{ var }} 转换为 $var
            import re

            # 将 {{ var }} 替换为 $var
            converted = re.sub(r"\{\{\s*(\w+)\s*\}\}", r"$\1", template_str)
            # 将 {{ var.attr }} 替换为 ${var_attr}
            converted = re.sub(r"\{\{\s*(\w+)\.(\w+)\s*\}\}", r"${\1__\2}", converted)

            # 处理嵌套属性
            flat_context = {}
            for key, value in context.items():
                flat_context[key] = value
                if hasattr(value, "__dict__") and not isinstance(value, str):
                    for attr_name in dir(value):
                        if not attr_name.startswith("_"):
                            try:
                                attr_val = getattr(value, attr_name)
                                if not callable(attr_val):
                                    flat_context[f"{key}__{attr_name}"] = attr_val
                            except Exception:
                                pass
                elif isinstance(value, dict):
                    for sub_key, sub_val in value.items():
                        flat_context[f"{key}__{sub_key}"] = sub_val

            template_converted = StringTemplate(converted)
            return template_converted.safe_substitute(**flat_context)
        except Exception as e:
            logger.error("Fallback template error: %s", e)
            raise TemplateError(f"模板渲染失败: {e}") from e

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _build_context(
        self,
        user_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """合并自动上下文和用户上下文。"""
        merged = build_auto_context()
        merged.update(user_context)
        return merged

    def _inject_partials(
        self,
        partials_dir: Path,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """将部分模板内容注入到上下文中。"""
        partials: Dict[str, str] = {}

        for tpl_file in partials_dir.glob("*.tpl"):
            partial_name = tpl_file.stem
            try:
                partials[partial_name] = tpl_file.read_text(
                    encoding=self.default_encoding,
                )
                self._update_mtime(str(tpl_file))
            except OSError as e:
                logger.warning("Failed to load partial %s: %s", tpl_file, e)

        context["_partials"] = partials
        return context

    def _update_mtime(self, file_path: str) -> None:
        """更新文件修改时间缓存。"""
        try:
            stat = Path(file_path).stat()
            self._file_mtimes[file_path] = stat.st_mtime
        except OSError:
            pass

    def clear_cache(self) -> None:
        """清空模板缓存。"""
        self._jinja_env = None
        self._fallback_env = None
        self._file_mtimes.clear()
        self._last_cache_check = 0
        logger.debug("Template cache cleared")

    def get_stats(self) -> Dict[str, Any]:
        """获取引擎统计信息。"""
        return {
            "backend": "jinja2" if HAS_JINJA2 else "string.Template",
            "template_dir": str(self.template_dir),
            "is_ready": self.is_ready,
            "auto_reload": self.auto_reload,
            "cache_ttl": self.cache_ttl,
            "render_count": self._render_count,
            "cached_files": len(self._file_mtimes),
        }

    def list_templates(self) -> list[str]:
        """列出模板目录中的所有模板文件。"""
        if not self.is_ready:
            return []
        return [
            str(p.relative_to(self.template_dir))
            for p in sorted(self.template_dir.rglob("*.tpl"))
        ]


class TemplateError(Exception):
    """模板渲染错误。"""
    pass


# ====================================================================
# 模块级便利函数
# ====================================================================

_default_engine: Optional[TemplateEngine] = None


def get_engine(
    template_dir: Optional[str] = None,
) -> TemplateEngine:
    """获取默认模板引擎实例 (单例模式)。"""
    global _default_engine
    if _default_engine is None:
        _default_engine = TemplateEngine(template_dir=template_dir)
    return _default_engine


def render_template(
    template_str: str,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """渲染模板字符串 (模块级便利函数)。

    Args:
        template_str: 模板内容
        context: 模板变量字典

    Returns:
        渲染后的字符串
    """
    return get_engine().render_string(template_str, context)


def render_template_file(
    file_path: str,
    context: Optional[Dict[str, Any]] = None,
    partials_dir: Optional[Path] = None,
) -> str:
    """从文件渲染模板 (模块级便利函数)。

    Args:
        file_path: 模板文件路径
        context: 模板变量字典
        partials_dir: 可选的部分模板目录

    Returns:
        渲染后的字符串
    """
    return get_engine().render_file(file_path, context, partials_dir)
