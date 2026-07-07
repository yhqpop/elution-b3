"""提示模板引擎 — 变量替换 + 条件块 + 部分注入 + 缓存。

核心设计：
1. 轻量实现 (无 jinja2 依赖)
2. {{variable}} 变量替换
3. {% if condition %}...{% endif %} 条件块
4. {% include 'partial_name' %} 局部模板
5. 编译缓存 (避免重复解析)
"""

import hashlib
import re
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── 语法正则 ────────────────────────────────────────────────────────────

# {{ variable }} — 变量替换 (支持属性访问和默认值)
VAR_RE = re.compile(
    r"\{\{(.+?)\}\}",  # {{ expr }}
    re.DOTALL,
)

# {% if condition %} ... {% else %} ... {% endif %}
# group(2) captures everything after tag name up to %}, stripping trailing whitespace
BLOCK_RE = re.compile(
    r"\{%\s*(if|else|endif|for|endfor|include|raw|endraw)\s*(.*?)\s*%\}",
    re.DOTALL,
)

# 注释 {# comment #}
COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)


class TemplateError(Exception):
    """模板错误"""
    pass


# ── AST 节点 ────────────────────────────────────────────────────────────


class Node:
    """AST 节点基类"""

    def render(self, ctx: Dict[str, Any]) -> str:
        raise NotImplementedError


class TextNode(Node):
    """纯文本"""

    def __init__(self, text: str):
        self.text = text

    def render(self, ctx: Dict[str, Any]) -> str:
        return self.text


class VarNode(Node):
    """变量 {{ expr }}"""

    def __init__(self, expr: str):
        self.expr = expr.strip()

    def render(self, ctx: Dict[str, Any]) -> str:
        return str(resolve_variable(self.expr, ctx))


class IfNode(Node):
    """条件块 {% if %}...{% else %}...{% endif %}"""

    def __init__(self, condition: str, true_branch: List[Node], false_branch: List[Node]):
        self.condition = condition.strip()
        self.true_branch = true_branch
        self.false_branch = false_branch

    def render(self, ctx: Dict[str, Any]) -> str:
        result = evaluate_condition(self.condition, ctx)
        branch = self.true_branch if result else self.false_branch
        return "".join(node.render(ctx) for node in branch)


class ForNode(Node):
    """循环 {% for item in iterable %}...{% endfor %}"""

    def __init__(self, var_name: str, expr: str, body: List[Node]):
        self.var_name = var_name.strip()
        self.expr = expr.strip()
        self.body = body

    def render(self, ctx: Dict[str, Any]) -> str:
        iterable = resolve_variable(self.expr, ctx)
        if not hasattr(iterable, "__iter__"):
            return ""

        parts = []
        for item in iterable:
            child_ctx = dict(ctx)
            child_ctx[self.var_name] = item
            parts.append("".join(node.render(child_ctx) for node in self.body))
        return "".join(parts)


class IncludeNode(Node):
    """包含 {% include 'name' %}"""

    def __init__(self, name_expr: str):
        # 已经 strip 引号，直接使用字面量
        self.name = name_expr.strip().strip("'\"")

    def render(self, ctx: Dict[str, Any]) -> str:
        partial = ctx.get("_partials", {})
        if self.name not in partial:
            logger.warning("局部模板 '%s' 未找到", self.name)
            return ""

        template = partial[self.name]
        if isinstance(template, list):
            # Already compiled
            return "".join(node.render(ctx) for node in template)
        # String template - compile and render
        compiled = compile_template(template)
        return "".join(node.render(ctx) for node in compiled)


# ── 变量解析 ────────────────────────────────────────────────────────────


def resolve_variable(expr: str, ctx: Dict[str, Any]) -> Any:
    """解析变量表达式。

    支持：
    - 简单变量: {{ name }}
    - 属性访问: {{ user.name }}
    - 字典键: {{ config.model }}
    - 默认值: {{ name | default('unknown') }}
    - 函数调用: {{ len(items) }}
    """
    expr = expr.strip()

    # 默认值过滤器: {{ expr | default('fallback') }}
    if "|" in expr:
        parts = expr.split("|", 1)
        expr = parts[0].strip()
        filter_name = parts[1].strip()
        result = _resolve_raw(expr, ctx)
        if filter_name.startswith("default"):
            default_val = _extract_default(filter_name)
            if result is None or result == "":
                return default_val
        return result

    return _resolve_raw(expr, ctx)


def _resolve_raw(expr: str, ctx: Dict[str, Any]) -> Any:
    """解析原始表达式"""
    # 字符串常量
    if (expr.startswith('"') and expr.endswith('"')) or (
        expr.startswith("'") and expr.endswith("'")
    ):
        return expr[1:-1]

    # 数字常量
    try:
        if "." in expr:
            return float(expr)
        return int(expr)
    except ValueError:
        pass

    # 布尔常量
    if expr == "true":
        return True
    if expr == "false":
        return False
    if expr == "none" or expr == "null":
        return None

    # 属性/键链: user.name 或 config.model.name
    parts = expr.split(".")
    value = ctx
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
        elif hasattr(value, part):
            value = getattr(value, part)
        else:
            return ""

    # 可调用对象
    if callable(value) and not isinstance(value, (str, dict, list, tuple)):
        return value()

    return value if value is not None else ""


def _extract_default(filter_expr: str) -> str:
    """从过滤器表达式提取默认值"""
    match = re.search(r"default\((.+?)\)", filter_expr)
    if match:
        val = match.group(1).strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            return val[1:-1]
        return val
    return ""


def evaluate_condition(condition: str, ctx: Dict[str, Any]) -> bool:
    """评估条件表达式。

    支持：
    - 简单布尔: {% if enabled %}
    - 相等: {% if mode == 'prod' %}
    - 不等: {% if status != 'error' %}
    - in: {% if 'tool' in toolsets %}
    - not: {% if not disabled %}
    - and/or: {% if a and b %} / {% if a or b %}
    """
    condition = condition.strip()

    # not
    if condition.startswith("not "):
        return not evaluate_condition(condition[4:], ctx)

    # and/or (简单分割)
    if " or " in condition:
        parts = condition.split(" or ", 1)
        return evaluate_condition(parts[0], ctx) or evaluate_condition(parts[1], ctx)
    if " and " in condition:
        parts = condition.split(" and ", 1)
        return evaluate_condition(parts[0], ctx) and evaluate_condition(parts[1], ctx)

    # in
    if " in " in condition:
        parts = condition.split(" in ", 1)
        left = resolve_variable(parts[0], ctx)
        right = resolve_variable(parts[1], ctx)
        return left in right if hasattr(right, "__contains__") else False

    # 比较
    for op, fn in [
        ("==", lambda a, b: a == b),
        ("!=", lambda a, b: a != b),
        (">=", lambda a, b: a >= b),
        ("<=", lambda a, b: a <= b),
        (">", lambda a, b: a > b),
        ("<", lambda a, b: a < b),
    ]:
        if op in condition:
            parts = condition.split(op, 1)
            left = resolve_variable(parts[0], ctx)
            right = resolve_variable(parts[1], ctx)
            try:
                return fn(left, right)
            except TypeError:
                return False

    # 简单真值检查
    value = resolve_variable(condition, ctx)
    return bool(value)


# ── 编译器 ──────────────────────────────────────────────────────────────

_template_cache: Dict[str, List[Node]] = {}


def compile_template(source: str) -> List[Node]:
    """编译模板字符串为 AST。

    Args:
        source: 模板字符串

    Returns:
        AST 节点列表
    """
    cache_key = hashlib.md5(source.encode()).hexdigest()
    if cache_key in _template_cache:
        return _template_cache[cache_key]

    # 移除注释
    source = COMMENT_RE.sub("", source)

    nodes = _parse(source)
    _template_cache[cache_key] = nodes
    return nodes


def _parse(source: str) -> List[Node]:
    """解析模板字符串为 AST 节点列表"""
    nodes: List[Node] = []
    pos = 0

    while pos < len(source):
        # 寻找下一个标签
        var_match = VAR_RE.search(source, pos)
        block_match = BLOCK_RE.search(source, pos)

        # 确定下一个标签的位置
        next_tag = None
        if var_match and block_match:
            if var_match.start() < block_match.start():
                next_tag = var_match
                next_tag_type = "var"
            else:
                next_tag = block_match
                next_tag_type = "block"
        elif var_match:
            next_tag = var_match
            next_tag_type = "var"
        elif block_match:
            next_tag = block_match
            next_tag_type = "block"
        else:
            # 无更多标签
            if pos < len(source):
                nodes.append(TextNode(source[pos:]))
            break

        # 添加标签前的文本
        if next_tag.start() > pos:
            text = source[pos : next_tag.start()]
            if text:
                nodes.append(TextNode(text))

        if next_tag_type == "var":
            nodes.append(VarNode(next_tag.group(1)))
            pos = next_tag.end()
        else:
            tag_type = next_tag.group(1)
            tag_arg = next_tag.group(2)

            if tag_type == "if":
                branch_nodes, end_pos = _parse_if(source, next_tag.end(), tag_arg)
                nodes.append(branch_nodes)
                pos = end_pos
            elif tag_type == "for":
                for_nodes, end_pos = _parse_for(source, next_tag.end(), tag_arg)
                nodes.append(for_nodes)
                pos = end_pos
            elif tag_type == "include":
                nodes.append(IncludeNode(tag_arg))
                pos = next_tag.end()
            elif tag_type == "raw":
                end_raw = source.find("{% endraw %}", next_tag.end())
                if end_raw != -1:
                    raw_text = source[next_tag.end() : end_raw]
                    nodes.append(TextNode(raw_text))
                    pos = end_raw + len("{% endraw %}")
                else:
                    pos = next_tag.end()
            else:
                # 跳过 else/endif/endfor
                pos = next_tag.end()

    return nodes


def _parse_if(source: str, start: int, condition: str) -> Tuple[Node, int]:
    """解析 if 块

    逻辑: 从 start 开始扫描，找到第一个 else 或 endif。
    - 如果先遇到 else: true_branch = [start:else], false_branch = [else:endif]
    - 如果先遇到 endif: true_branch = [start:endif], false_branch = []
    """
    true_branch: List[Node] = []
    false_branch: List[Node] = []

    # 寻找最近的 else 或 endif (不考虑嵌套)
    else_match = None
    endif_match = None
    temp_pos = start
    while temp_pos < len(source):
        m = BLOCK_RE.search(source, temp_pos)
        if not m:
            break
        tag = m.group(1)
        if tag == "else" and else_match is None:
            else_match = m
        elif tag == "endif":
            endif_match = m
            break
        temp_pos = m.end()

    if not endif_match:
        return TextNode("<!-- unclosed if -->"), start

    # 分割 true/false 分支
    if else_match and else_match.start() < endif_match.start():
        true_text = source[start:else_match.start()]
        false_text = source[else_match.end():endif_match.start()]
    else:
        true_text = source[start:endif_match.start()]
        false_text = ""

    true_branch = _parse(true_text)
    false_branch = _parse(false_text) if false_text else []

    return IfNode(condition, true_branch, false_branch), endif_match.end()


def _parse_for(source: str, start: int, for_arg: str) -> Tuple[Node, int]:
    """解析 for 块"""
    # 解析 "item in iterable"
    parts = for_arg.split(" in ", 1)
    if len(parts) != 2:
        return TextNode("<!-- invalid for -->"), start

    var_name = parts[0].strip()
    expr = parts[1].strip()

    # 寻找 endfor
    endfor_match = BLOCK_RE.search(source, start)
    if not endfor_match or endfor_match.group(1) != "endfor":
        return TextNode("<!-- invalid for -->"), start

    body_text = source[start:endfor_match.start()]
    body = _parse(body_text)

    return ForNode(var_name, expr, body), endfor_match.end()


def render_template(
    template: str,
    context: Dict[str, Any],
    partials: Optional[Dict[str, str]] = None,
) -> str:
    """渲染模板。

    Args:
        template: 模板字符串
        context: 变量字典
        partials: 局部模板字典

    Returns:
        渲染后的字符串
    """
    ctx = dict(context)
    if partials:
        ctx["_partials"] = partials

    nodes = compile_template(template)
    return "".join(node.render(ctx) for node in nodes)


def render_template_file(
    path: Path,
    context: Dict[str, Any],
    partials_dir: Optional[Path] = None,
) -> str:
    """从文件渲染模板。

    Args:
        path: 模板文件路径
        context: 变量字典
        partials_dir: 局部模板目录

    Returns:
        渲染后的字符串
    """
    template = path.read_text(encoding="utf-8")

    partials = {}
    if partials_dir and partials_dir.is_dir():
        # 支持 .tpl 和 .md 两种扩展名作为局部模板
        for f in list(partials_dir.glob("*.tpl")) + list(partials_dir.glob("*.md")):
            partials[f.stem] = f.read_text(encoding="utf-8")

    return render_template(template, context, partials)


def clear_cache():
    """清除模板缓存"""
    _template_cache.clear()
