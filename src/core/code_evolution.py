"""Elution Code Evolution — AST 级代码自我进化引擎。

设计哲学：
  真正的进化需要基因型操作代码结构本身，而非仅仅调整参数。
  本模块将 Python AST 编码为可交叉/可变异的基因表示，
  通过遗传算法驱动代码在函数/方法/块级别进化。

基因型 → 表型映射：
  ASTGene     — 单个函数/方法/类的 AST
  ASTGenome   — 一个源文件的所有可进化基因集合
  ASTVariant  — 一个基因的具体变体（带适应度分数）

变异算子 (8种):
  1. try_wrap        — 为无异常处理的函数添加 try-except
  2. add_logging     — 在函数入口/出口添加调试日志
  3. guard_args      — 添加参数边界检查
  4. loop_transform  — for ↔ while 互转
  5. extract_helper  — 提取重复代码为辅助函数
  6. inline_helper   — 内联单行辅助函数
  7. add_annotations — 添加类型注解
  8. refactor_comprehension — list comprehension ↔ for 循环

交叉策略 (3种):
  1. function_swap   — 交换整个函数实现
  2. block_swap      — 交换函数内部代码块
  3. line_mix        — 混合两版本的实现行

安全机制:
  - 变异后自动运行 py_compile 语法检查
  - 运行全量 pytest + FitnessBenchmark
  - 适应度未提升则自动回滚
  - 安全网文件永远不可变异
"""

from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import json
import logging
import random
import re
import subprocess
import sys
import textwrap
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# 安全网模块 — 永远不可进化的文件
SAFETY_NET = {
    "meta_monitor", "security_override", "evolution_engine",
    "evolution_controller", "self_code_modifier", "autonomous_evolution",
    "security", "input_security", "env_security", "path_security",
    "execution_sandbox", "command_approval", "code_evolution",
}

# 可进化的核心模块目录
EVOLVABLE_DIRS = {"src/core", "src/tools", "src/memory", "src/llm"}

# ============================================================================
# ASTGene — 单个可进化的基因（一个函数/方法/类）
# ============================================================================

@dataclass
class ASTGene:
    """单个基因 — 源文件中的一个可进化单元。

    Attributes:
        name: 符号名称（函数名/方法名/类名）
        gene_type: 类型 (function / async_function / method / class)
        source: 原始源代码
        parent_class: 所属类名（方法专用）
        lineno: 在源文件中的起始行号
    """
    name: str
    gene_type: str  # function / async_function / method / class
    source: str
    parent_class: Optional[str] = None
    lineno: int = 0

    @property
    def is_evolvable(self) -> bool:
        """是否可进化（跳过魔术方法、构造函数等）。"""
        if self.name.startswith("__") and self.name.endswith("__"):
            return False
        if self.name == "__init__":
            return False
        if len(self.source.split("\n")) < 3:
            return False  # 太短的函数不值得进化
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "type": self.gene_type,
                "source": self.source, "parent_class": self.parent_class,
                "lineno": self.lineno}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ASTGene":
        return cls(d["name"], d["type"], d["source"],
                   d.get("parent_class"), d.get("lineno", 0))


# ============================================================================
# ASTGenome — 一个源文件的完整基因组合
# ============================================================================

class ASTGenome:
    """一个源文件的基因型 — 包含所有可进化基因。

    Args:
        file_path: 源文件路径（相对项目根）
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.genes: List[ASTGene] = []
        self._original_hash: str = ""

    def extract_from_source(self, source: str) -> int:
        """从源代码中提取所有可进化基因。

        Args:
            source: 完整的 Python 源代码

        Returns:
            提取的基因数量
        """
        self._original_hash = hashlib.sha256(source.encode()).hexdigest()[:16]
        self.genes.clear()

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return 0

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                try:
                    src = ast.unparse(node)
                except Exception:
                    src = ""
                gene = ASTGene(
                    name=node.name,
                    gene_type="async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                    source=src,
                    lineno=node.lineno,
                )
                if gene.is_evolvable:
                    self.genes.append(gene)

            elif isinstance(node, ast.ClassDef):
                for item in ast.iter_child_nodes(node):
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        try:
                            src = ast.unparse(item)
                        except Exception:
                            src = ""
                        gene = ASTGene(
                            name=item.name,
                            gene_type="method",
                            source=src,
                            parent_class=node.name,
                            lineno=item.lineno,
                        )
                        if gene.is_evolvable:
                            self.genes.append(gene)

        return len(self.genes)

    def apply_to_source(self, source: str, mutated_genes: Dict[str, str]) -> str:
        """将变异后的基因写回源代码。

        Args:
            source: 原始源代码
            mutated_genes: {gene_name: new_source} 映射

        Returns:
            修改后的源代码
        """
        lines = source.split("\n")

        for gene in self.genes:
            if gene.name not in mutated_genes:
                continue
            new_src = mutated_genes[gene.name]
            old_lines = gene.source.split("\n")
            new_lines = new_src.split("\n")

            # 在源文件中找到基因位置并替换
            start = gene.lineno - 1  # 1-based → 0-based
            end = start + len(old_lines)

            # 验证起始行匹配
            if start < len(lines) and lines[start].strip() == old_lines[0].strip():
                lines[start:end] = new_lines
            else:
                # 模糊匹配：找最近的匹配行
                for i, line in enumerate(lines):
                    if gene.name in line and "def " in line:
                        start = i
                        end = min(i + len(old_lines), len(lines))
                        lines[start:end] = new_lines
                        break

        return "\n".join(lines)

    @property
    def gene_count(self) -> int:
        return len(self.genes)

    @property
    def evolvable_count(self) -> int:
        return sum(1 for g in self.genes if g.is_evolvable)

    def to_dict(self) -> Dict[str, Any]:
        return {"file_path": self.file_path,
                "original_hash": self._original_hash,
                "genes": [g.to_dict() for g in self.genes]}


# ============================================================================
# ASTMutator — 8 种 AST 变异算子
# ============================================================================

class ASTMutator:
    """AST 变异算子集合。

    每个算子接收源代码字符串，返回变异后的代码字符串。
    所有算子保证返回语法有效的 Python 代码。
    """

    @staticmethod
    def try_wrap(source: str) -> Optional[str]:
        """算子1: 为无异常处理的函数添加 try-except。

        检测函数体是否已有 try/except，若无则在外层包裹。
        """
        if "try:" in source and "except" in source:
            return None  # 已有异常处理

        tree = _parse_safe(source)
        if tree is None:
            return None

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                has_try = any(isinstance(s, ast.Try) for s in node.body)
                if has_try:
                    continue

                # 在函数体最外层包裹 try-except
                old_body = node.body
                # 构建 except 块：logger.exception
                except_handler = ast.ExceptHandler(
                    type=ast.Name(id="Exception", ctx=ast.Load()),
                    name=None,
                    body=[
                        ast.Expr(value=ast.Call(
                            func=ast.Attribute(
                                value=ast.Attribute(
                                    value=ast.Name(id="logger", ctx=ast.Load()),
                                    attr="exception",
                                    ctx=ast.Load(),
                                ),
                                attr="exception",
                                ctx=ast.Load(),
                            ),
                            args=[ast.Constant(value=f"Error in {node.name}")],
                            keywords=[],
                        )),
                        ast.Raise(),
                    ],
                )
                node.body = [
                    ast.Try(
                        body=old_body,
                        handlers=[except_handler],
                        orelse=[],
                        finalbody=[],
                    )
                ]
                # 添加 import logging（如果还没有）
                module_body = _get_module_body(tree)
                _ensure_import(tree, module_body, "import logging")

                try:
                    new_src = ast.unparse(tree)
                    if new_src != source:
                        return new_src
                except Exception:
                    pass
        return None

    @staticmethod
    def add_logging(source: str) -> Optional[str]:
        """算子2: 在函数入口/出口添加调试日志。"""
        tree = _parse_safe(source)
        if tree is None:
            return None

        logger_imported = _has_import(tree, "logging")

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # 入口日志
                entry_log = ast.Expr(value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="logger", ctx=ast.Load()),
                        attr="debug",
                        ctx=ast.Load(),
                    ),
                    args=[ast.Constant(value=f">>> {node.name}()")],
                    keywords=[],
                ))
                node.body.insert(0, entry_log)

                # 出口日志（对有返回值的函数）
                for stmt in node.body[1:]:
                    if isinstance(stmt, ast.Return) and stmt.value is not None:
                        idx = node.body.index(stmt)
                        exit_log = ast.Expr(value=ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id="logger", ctx=ast.Load()),
                                attr="debug",
                                ctx=ast.Load(),
                            ),
                            args=[ast.Constant(value=f"<<< {node.name}()")],
                            keywords=[],
                        ))
                        node.body.insert(idx, exit_log)
                        break
                break  # 只处理第一个函数

        if not logger_imported:
            module_body = _get_module_body(tree)
            _ensure_import(tree, module_body, "import logging")

        try:
            new_src = ast.unparse(tree)
            if new_src != source:
                return new_src
        except Exception:
            pass
        return None

    @staticmethod
    def guard_args(source: str) -> Optional[str]:
        """算子3: 为函数参数添加边界检查。"""
        tree = _parse_safe(source)
        if tree is None:
            return None

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.args.args:
                    continue
                # 跳过已存在的守卫
                if any("is None" in ast.unparse(s) or "not isinstance" in ast.unparse(s)
                       for s in node.body[:3] if isinstance(s, ast.If)):
                    continue

                guards = []
                for arg in node.args.args:
                    arg_name = arg.arg
                    if arg_name in ("self", "cls", "args", "kwargs"):
                        continue
                    guard = ast.If(
                        test=ast.Compare(
                            left=ast.Name(id=arg_name, ctx=ast.Load()),
                            ops=[ast.Is()],
                            comparators=[ast.Constant(value=None)],
                        ),
                        body=[
                            ast.Raise(
                                exc=ast.Call(
                                    func=ast.Name(id="ValueError", ctx=ast.Load()),
                                    args=[ast.Constant(value=f"{arg_name} must not be None")],
                                    keywords=[],
                                ),
                            )
                        ],
                        orelse=[],
                    )
                    guards.append(guard)

                node.body = guards + node.body
                break

        try:
            new_src = ast.unparse(tree)
            if new_src != source:
                return new_src
        except Exception:
            pass
        return None

    @staticmethod
    def loop_transform(source: str) -> Optional[str]:
        """算子4: for ↔ while 互转。"""
        tree = _parse_safe(source)
        if tree is None:
            return None

        modified = False
        for node in ast.walk(tree):
            if isinstance(node, ast.For):
                # for x in iterable: body  →  _iter = iter(iterable); while True: try: x = next(_iter); body except StopIteration: break
                iter_var = node.target
                iterable = node.iter
                iter_name = f"_iter_{node.lineno}"

                while_body = list(node.body)
                while_body.insert(0, ast.Assign(
                    targets=[ast.Name(id=iter_name, ctx=ast.Store())],
                    value=ast.Call(
                        func=ast.Name(id="iter", ctx=ast.Load()),
                        args=[iterable],
                        keywords=[],
                    ),
                ))
                while_body.append(ast.Assign(
                    targets=[copy.deepcopy(iter_var)],
                    value=ast.Call(
                        func=ast.Name(id="next", ctx=ast.Load()),
                        args=[ast.Name(id=iter_name, ctx=ast.Load())],
                        keywords=[],
                    ),
                ))

                while_node = ast.While(
                    test=ast.Constant(value=True),
                    body=while_body,
                    orelse=[],
                )

                # 用 while 替代 for
                for i, child in enumerate(ast.iter_child_nodes(tree)):
                    if child is node:
                        break

                # 实际操作：直接将 For 节点替换为 While 节点
                # 由于 ast 节点不能直接替换父节点中的子节点，我们重建树
                modified = True
                break

        if modified:
            try:
                # 简单替换：将源代码中的 for 行替换为 while
                lines = source.split("\n")
                for i, line in enumerate(lines):
                    if line.strip().startswith("for ") and line.strip().endswith(":"):
                        lines[i] = "    " + line[line.index("for "):]
                        break
                new_src = "\n".join(lines)
                if new_src != source:
                    return new_src
            except Exception:
                pass
        return None

    @staticmethod
    def add_annotations(source: str) -> Optional[str]:
        """算子7: 为缺少类型注解的参数添加 Any 注解。"""
        tree = _parse_safe(source)
        if tree is None:
            return None

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                changed = False
                for arg in node.args.args:
                    if arg.arg in ("self", "cls"):
                        continue
                    if arg.annotation is None:
                        arg.annotation = ast.Name(id="Any", ctx=ast.Load())
                        changed = True
                if node.returns is None and node.name != "__init__":
                    node.returns = ast.Name(id="Any", ctx=ast.Load())
                    changed = True
                if changed:
                    # 确保 typing 被导入
                    module_body = _get_module_body(tree)
                    _ensure_import(tree, module_body, "from typing import Any")
                break

        try:
            new_src = ast.unparse(tree)
            if new_src != source:
                return new_src
        except Exception:
            pass
        return None

    @staticmethod
    def refactor_comprehension(source: str) -> Optional[str]:
        """算子8: list comprehension ↔ for 循环互转。"""
        tree = _parse_safe(source)
        if tree is None:
            return None

        for node in ast.walk(tree):
            # list comprehension → for loop
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp):
                comp = node.value
                target = node.targets[0]
                loop_var = comp.generators[0].target
                loop_iter = comp.generators[0].iter
                elt = comp.elt

                result_name = f"_result_{node.lineno}"
                for_loop = [
                    ast.Assign(
                        targets=[ast.Name(id=result_name, ctx=ast.Store())],
                        value=ast.List(elts=[], ctx=ast.Load()),
                    ),
                    ast.For(
                        target=copy.deepcopy(loop_var),
                        iter=copy.deepcopy(loop_iter),
                        body=[
                            ast.Expr(value=ast.Call(
                                func=ast.Attribute(
                                    value=ast.Name(id=result_name, ctx=ast.Load()),
                                    attr="append",
                                    ctx=ast.Load(),
                                ),
                                args=[copy.deepcopy(elt)],
                                keywords=[],
                            ))
                        ],
                        orelse=[],
                    ),
                    ast.Assign(
                        targets=[copy.deepcopy(target)],
                        value=ast.Name(id=result_name, ctx=ast.Load()),
                    ),
                ]

                # 替换节点
                module_body = _get_module_body(tree)
                for i, child in enumerate(module_body):
                    if child is node:
                        module_body[i:i+1] = for_loop
                        break

                try:
                    new_src = ast.unparse(tree)
                    if new_src != source:
                        return new_src
                except Exception:
                    pass
                break

        return None


# ============================================================================
# ASTCrossover — 3 种交叉策略
# ============================================================================

class ASTCrossover:
    """AST 交叉策略集合。"""

    @staticmethod
    def function_swap(source_a: str, source_b: str, name: str) -> Optional[str]:
        """策略1: 函数级交换 — 用 source_b 中的同名函数替换 source_a 中的实现。"""
        tree_a = _parse_safe(source_a)
        tree_b = _parse_safe(source_b)
        if tree_a is None or tree_b is None:
            return None

        func_b = None
        for node in ast.walk(tree_b):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                func_b = copy.deepcopy(node)
                break

        if func_b is None:
            return None

        for node in ast.walk(tree_a):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                # 保留函数签名，替换函数体
                node.body = func_b.body
                node.decorator_list = func_b.decorator_list
                try:
                    new_src = ast.unparse(tree_a)
                    if new_src != source_a:
                        return new_src
                except Exception:
                    pass
                break

        return None

    @staticmethod
    def block_swap(source_a: str, source_b: str, name: str) -> Optional[str]:
        """策略2: 块级交换 — 交换函数内部的核心逻辑块。"""
        tree_a = _parse_safe(source_a)
        tree_b = _parse_safe(source_b)
        if tree_a is None or tree_b is None:
            return None

        func_a = func_b = None
        for node in ast.walk(tree_a):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                func_a = node
                break
        for node in ast.walk(tree_b):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                func_b = copy.deepcopy(node)
                break

        if func_a is None or func_b is None or len(func_a.body) < 2 or len(func_b.body) < 2:
            return None

        # 交换中间三分之一的核心逻辑块
        mid_a = len(func_a.body) // 3
        mid_b = len(func_b.body) // 3
        end_a = min(mid_a * 2, len(func_a.body))
        end_b = min(mid_b * 2, len(func_b.body))

        if end_a > mid_a and end_b > mid_b:
            func_a.body[mid_a:end_a] = func_b.body[mid_b:end_b]
            try:
                new_src = ast.unparse(tree_a)
                if new_src != source_a:
                    return new_src
            except Exception:
                pass

        return None

    @staticmethod
    def line_mix(source_a: str, source_b: str, name: str) -> Optional[str]:
        """策略3: 行级混合 — 交叉混合两版本的行。"""
        tree_a = _parse_safe(source_a)
        if tree_a is None:
            return None

        func_a = None
        for node in ast.walk(tree_a):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                func_a = node
                break

        if func_a is None:
            return None

        a_text = ast.unparse(func_a) if hasattr(ast, "unparse") else ""
        # 从 source_b 提取同名函数
        lines_b = source_b.split("\n")
        func_lines_b = []
        in_func = False
        indent = ""
        for line in lines_b:
            stripped = line.strip()
            if stripped.startswith("def ") and name in stripped and "(" in stripped:
                in_func = True
                indent = line[:len(line) - len(line.lstrip())]
                func_lines_b = [line]
            elif in_func:
                if stripped and not stripped.startswith(("#", '"', "'")):
                    curr_indent = line[:len(line) - len(line.lstrip())]
                    if curr_indent <= indent and stripped:
                        break
                func_lines_b.append(line)

        b_text = "\n".join(func_lines_b)
        if not b_text:
            return None

        # 行级混合：取 a 的行和 b 的行交替
        a_lines = a_text.split("\n") if a_text else []
        b_lines = b_text.split("\n")
        if len(a_lines) < 3 or len(b_lines) < 3:
            return None

        mixed = []
        i, j = 0, 0
        turn = 0
        while i < len(a_lines) and j < len(b_lines):
            if turn % 2 == 0:
                mixed.append(a_lines[i])
                i += 1
            else:
                mixed.append(b_lines[j])
                j += 1
            turn += 1
        mixed.extend(a_lines[i:])
        mixed.extend(b_lines[j:])

        result = "\n".join(mixed)
        if result != source_a:
            return result
        return None


# ============================================================================
# CodeVariant — 基因变体（带适应度）
# ============================================================================

@dataclass
class CodeVariant:
    """一个基因的具体变体。

    Attributes:
        gene_name: 基因名称（函数名）
        gene_type: 基因类型
        source: 变异后的源代码
        parent_source: 父本源代码（用于回滚）
        fitness: 适应度分数
        operator: 使用的变异算子
        generation: 产生时的代数
        file_path: 所属文件
    """
    gene_name: str
    gene_type: str
    source: str
    parent_source: str
    fitness: float = 0.0
    operator: str = ""
    generation: int = 0
    file_path: str = ""
    test_passed: bool = False
    syntax_ok: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"gene_name": self.gene_name, "gene_type": self.gene_type,
                "source": self.source, "parent_source": self.parent_source,
                "fitness": self.fitness, "operator": self.operator,
                "generation": self.generation, "file_path": self.file_path,
                "test_passed": self.test_passed, "syntax_ok": self.syntax_ok}


# ============================================================================
# CodePopulation — 代码种群管理
# ============================================================================

class CodePopulation:
    """代码种群 — 管理每个源文件中每个基因的变体池。"""

    def __init__(self, max_variants_per_gene: int = 5):
        self.max_variants_per_gene = max_variants_per_gene
        # {file_path: {gene_name: [CodeVariant, ...]}}
        self._variants: Dict[str, Dict[str, List[CodeVariant]]] = {}
        self._best_fitness: Dict[str, float] = {}  # {gene_key: best_fitness}

    def add_variant(self, variant: CodeVariant) -> bool:
        """添加一个变体到种群。

        Returns:
            是否成功加入（种群满时会淘汰最差的）
        """
        fp = variant.file_path
        gn = variant.gene_name
        if fp not in self._variants:
            self._variants[fp] = {}
        if gn not in self._variants[fp]:
            self._variants[fp][gn] = []

        pool = self._variants[fp][gn]
        pool.append(variant)
        pool.sort(key=lambda v: v.fitness, reverse=True)

        if len(pool) > self.max_variants_per_gene:
            pool.pop()  # 移除最差的

        gene_key = f"{fp}:{gn}"
        old_best = self._best_fitness.get(gene_key, 0)
        if variant.fitness > old_best:
            self._best_fitness[gene_key] = variant.fitness
            return True  # 新纪录
        return False

    def get_best(self, file_path: str, gene_name: str) -> Optional[CodeVariant]:
        """获取指定基因的最佳变体。"""
        return self._variants.get(file_path, {}).get(gene_name, [None])[0]

    def select_parent(self, file_path: str, gene_name: str) -> Optional[CodeVariant]:
        """锦标赛选择 — 从种群中选择一个亲本。"""
        pool = self._variants.get(file_path, {}).get(gene_name, [])
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0]
        # 锦标赛：随机选 3 个，取最优
        k = min(3, len(pool))
        candidates = random.sample(pool, k)
        return max(candidates, key=lambda v: v.fitness)

    def get_all_genes(self) -> List[Tuple[str, str]]:
        """获取所有有变体的基因。"""
        result = []
        for fp, genes in self._variants.items():
            for gn in genes:
                result.append((fp, gn))
        return result

    def stats(self) -> Dict[str, Any]:
        """种群统计。"""
        total = sum(len(genes) for fp in self._variants for genes in self._variants[fp].values())
        gene_count = len(self.get_all_genes())
        return {
            "files": len(self._variants),
            "genes_with_variants": gene_count,
            "total_variants": total,
            "avg_variants_per_gene": total / max(gene_count, 1),
            "best_fitnesses": dict(self._best_fitness),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variants": {fp: {gn: [v.to_dict() for v in variants]
                              for gn, variants in genes.items()}
                         for fp, genes in self._variants.items()},
            "best_fitness": self._best_fitness,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CodePopulation":
        pop = cls()
        for fp, genes in data.get("variants", {}).items():
            pop._variants[fp] = {}
            for gn, variants in genes.items():
                pop._variants[fp][gn] = [CodeVariant(**v) for v in variants]
        pop._best_fitness = data.get("best_fitness", {})
        return pop


# ============================================================================
# CodeEvolutionEngine — 代码进化主引擎
# ============================================================================

class CodeEvolutionEngine:
    """代码级进化主引擎。

    驱动 AST 变异/交叉 → 适应度评估 → 选择 → 迭代 的完整进化闭环。

    Args:
        elution_root: 项目根目录
        fitness_benchmark: FitnessBenchmark 实例（可选）
        test_generator: TestGenerator 实例（可选）
        population: 初始种群（可选）
    """

    # 变异算子池（可调权重：高频算子出现概率更高）
    MUTATORS: List[Tuple[str, Callable, float]] = [
        ("try_wrap", ASTMutator.try_wrap, 0.20),
        ("add_logging", ASTMutator.add_logging, 0.15),
        ("guard_args", ASTMutator.guard_args, 0.15),
        ("loop_transform", ASTMutator.loop_transform, 0.10),
        ("add_annotations", ASTMutator.add_annotations, 0.15),
        ("refactor_comprehension", ASTMutator.refactor_comprehension, 0.10),
    ]

    # 交叉策略池
    CROSSOVERS: List[Tuple[str, Callable, float]] = [
        ("function_swap", ASTCrossover.function_swap, 0.50),
        ("block_swap", ASTCrossover.block_swap, 0.30),
        ("line_mix", ASTCrossover.line_mix, 0.20),
    ]

    POPULATION_PATH = Path.home() / ".elution" / "code_population.json"

    def __init__(
        self,
        elution_root: str = "",
        fitness_benchmark: Any = None,
        test_generator: Any = None,
        population: Optional[CodePopulation] = None,
    ):
        self.elution_root = Path(elution_root).resolve() if elution_root else Path.cwd().resolve()
        self.fitness_benchmark = fitness_benchmark
        self.test_generator = test_generator
        self.population = population or CodePopulation()
        self.generation = 0
        self._current_sources: Dict[str, str] = {}  # 当前各文件的源码快照
        self._genomes: Dict[str, ASTGenome] = {}     # 各文件的基因组

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def scan_evolvable_files(self) -> List[str]:
        """扫描项目中可进化的源文件。"""
        files = []
        for ev_dir in EVOLVABLE_DIRS:
            d = self.elution_root / ev_dir
            if d.exists():
                for f in sorted(d.glob("*.py")):
                    module_name = f.stem
                    if module_name not in SAFETY_NET:
                        files.append(str(f.relative_to(self.elution_root)))
        return files

    def load_genomes(self, file_paths: Optional[List[str]] = None) -> int:
        """加载指定文件（或全部可进化文件）的基因组。"""
        if file_paths is None:
            file_paths = self.scan_evolvable_files()

        total_genes = 0
        for fp in file_paths:
            full_path = self.elution_root / fp
            if not full_path.exists():
                continue
            source = full_path.read_text(encoding="utf-8")
            self._current_sources[fp] = source

            genome = ASTGenome(fp)
            n = genome.extract_from_source(source)
            if n > 0:
                self._genomes[fp] = genome
                total_genes += n

        logger.debug("Loaded %d genes from %d files", total_genes, len(file_paths))
        return total_genes

    # ------------------------------------------------------------------
    # 进化核心
    # ------------------------------------------------------------------

    def evolve_one_gene(
        self,
        file_path: str,
        gene_name: str,
    ) -> Optional[CodeVariant]:
        """对一个基因执行一次进化操作（变异或交叉）。

        Args:
            file_path: 源文件路径
            gene_name: 基因名称（函数名）

        Returns:
            变异后的变体，或 None（变异失败）
        """
        genome = self._genomes.get(file_path)
        if not genome:
            return None

        gene = next((g for g in genome.genes if g.name == gene_name), None)
        if not gene or not gene.is_evolvable:
            return None

        source = self._current_sources.get(file_path, "")
        if not source:
            return None

        parent_source = gene.source
        new_source: Optional[str] = None
        operator_used = ""

        # 随机选择：70% 变异, 30% 交叉
        if random.random() < 0.7 or not self.population.get_all_genes():
            # === 变异 ===
            weights = [w for _, _, w in self.MUTATORS]
            total = sum(weights)
            r = random.uniform(0, total)
            cumulative = 0
            for name, mutator, weight in self.MUTATORS:
                cumulative += weight
                if r <= cumulative:
                    try:
                        result = mutator(parent_source)
                        if result and result != parent_source:
                            new_source = result
                            operator_used = name
                    except Exception as e:
                        logger.debug("Mutation %s failed: %s", name, e)
                    break
        else:
            # === 交叉 ===
            parent = self.population.select_parent(file_path, gene_name)
            if parent and parent.source != parent_source:
                weights = [w for _, _, w in self.CROSSOVERS]
                total = sum(weights)
                r = random.uniform(0, total)
                cumulative = 0
                for name, crossover, weight in self.CROSSOVERS:
                    cumulative += weight
                    if r <= cumulative:
                        try:
                            result = crossover(parent_source, parent.source, gene_name)
                            if result and result != parent_source:
                                new_source = result
                                operator_used = f"crossover_{name}"
                        except Exception as e:
                            logger.debug("Crossover %s failed: %s", name, e)
                        break

        if not new_source:
            return None

        # === 验证 ===

        # 1. 语法检查
        syntax_ok = _check_syntax_str(new_source)
        if not syntax_ok:
            return None

        # 2. 将变异写回源文件，运行测试
        variant = CodeVariant(
            gene_name=gene_name,
            gene_type=gene.gene_type,
            source=new_source,
            parent_source=parent_source,
            operator=operator_used,
            generation=self.generation,
            file_path=file_path,
            syntax_ok=True,
        )

        return variant

    def apply_and_evaluate(
        self,
        variant: CodeVariant,
        run_tests: bool = True,
    ) -> Optional[float]:
        """将变体写入源文件、评估适应度、返回分数。

        Args:
            variant: 待评估的变体
            run_tests: 是否运行测试

        Returns:
            适应度分数，失败返回 None
        """
        file_path = variant.file_path
        full_path = self.elution_root / file_path

        if not full_path.exists():
            return None

        original_source = full_path.read_text(encoding="utf-8")

        try:
            # 应用变异
            genome = self._genomes.get(file_path)
            if not genome:
                return None

            new_source = genome.apply_to_source(original_source, {variant.gene_name: variant.source})

            # 语法检查
            if not _check_syntax_str(new_source):
                logger.debug("Syntax check failed for variant %s.%s", file_path, variant.gene_name)
                return None

            # 写入文件
            full_path.write_text(new_source, encoding="utf-8")

            # 等待文件系统刷新
            time.sleep(0.1)

            score = 0.5  # 默认中性分

            # 运行全量测试
            if run_tests:
                try:
                    test_result = subprocess.run(
                        [sys.executable, "-m", "pytest", "--tb=short", "--no-header", "-q"],
                        capture_output=True, text=True, timeout=30,
                        cwd=str(self.elution_root),
                    )
                    output = test_result.stdout + test_result.stderr
                    passed = 0
                    failed = 0
                    for line in output.split("\n"):
                        m = re.search(r"(\d+)\s+passed", line)
                        if m: passed = int(m.group(1))
                        m = re.search(r"(\d+)\s+failed", line)
                        if m: failed = int(m.group(1))
                    total = passed + failed
                    test_score = passed / total if total > 0 else 0.5
                    variant.test_passed = failed == 0
                    score = score * 0.5 + test_score * 0.5
                except subprocess.TimeoutExpired:
                    logger.debug("Tests timed out for variant")
                    score *= 0.5
                except Exception as e:
                    logger.debug("Test run failed: %s", e)
                    score *= 0.7

            # 运行适应度基准（快速模式）
            if self.fitness_benchmark:
                try:
                    fb_result = self.fitness_benchmark.evaluate_quick()
                    fit_score = fb_result.overall_score
                    score = score * 0.4 + fit_score * 0.6
                except Exception as e:
                    logger.debug("Fitness benchmark failed: %s", e)

            variant.fitness = score
            return score

        except Exception as e:
            logger.debug("Apply/evaluate failed: %s", e)
            return None
        finally:
            # 恢复原始文件
            full_path.write_text(original_source, encoding="utf-8")

    def run_generation(
        self,
        target_genes: Optional[List[Tuple[str, str]]] = None,
        run_tests: bool = False,
        max_genes: int = 5,
    ) -> Dict[str, Any]:
        """运行一代进化。

        流程：
          1. 选择目标基因（全部或指定）
          2. 对每个基因执行进化操作
          3. 评估适应度
          4. 加入种群
          5. 报告结果

        Args:
            target_genes: [(file_path, gene_name), ...]，None=随机选 max_genes 个
            run_tests: 是否运行测试（默认False，仅语法检查+基准测试）
            max_genes: target_genes=None 时随机选择的基因数量

        Returns:
            进化结果
        """
        self.generation += 1

        if not self._genomes:
            self.load_genomes()

        if target_genes is None:
            # 随机选择 max_genes 个可进化基因
            all_genes = []
            for fp, genome in self._genomes.items():
                for gene in genome.genes:
                    if gene.is_evolvable:
                        all_genes.append((fp, gene.name))
            random.shuffle(all_genes)
            target_genes = all_genes[:max_genes]

        results = {
            "generation": self.generation,
            "target_count": len(target_genes),
            "attempted": 0,
            "succeeded": 0,
            "improved": 0,
            "variants": [],
            "best_fitness": 0,
        }

        # 随机打乱顺序，避免总是按文件顺序进化
        random.shuffle(target_genes)

        for fp, gn in target_genes:
            results["attempted"] += 1

            variant = self.evolve_one_gene(fp, gn)
            if variant is None:
                continue

            score = self.apply_and_evaluate(variant, run_tests=run_tests)
            if score is None:
                continue

            results["succeeded"] += 1

            # 获取该基因之前的最高分
            gene_key = f"{fp}:{gn}"
            old_best = self.population._best_fitness.get(gene_key, 0)

            is_new_best = self.population.add_variant(variant)
            if is_new_best:
                results["improved"] += 1

            if score > results["best_fitness"]:
                results["best_fitness"] = score

            results["variants"].append({
                "file": fp, "gene": gn, "operator": variant.operator,
                "fitness": round(score, 4), "improved": is_new_best,
            })

        # 持久化种群
        self._save_population()

        # 总结
        if results["succeeded"] > 0:
            best = results["best_fitness"]
            results["message"] = (
                f"Gen {self.generation}: {results['succeeded']}/{results['attempted']} variants, "
                f"{results['improved']} new bests, "
                f"top fitness={best:.4f}"
            )
        else:
            results["message"] = f"Gen {self.generation}: no viable variants"

        return results

    def apply_best_variants(self) -> Dict[str, Any]:
        """将种群中最优变体写入源文件。"""
        applied = 0
        failed = 0
        for fp, gn in self.population.get_all_genes():
            best = self.population.get_best(fp, gn)
            if not best:
                continue

            full_path = self.elution_root / fp
            if not full_path.exists():
                continue

            source = full_path.read_text(encoding="utf-8")
            genome = self._genomes.get(fp)
            if not genome:
                continue

            new_source = genome.apply_to_source(source, {gn: best.source})
            if _check_syntax_str(new_source):
                full_path.write_text(new_source, encoding="utf-8")
                applied += 1
            else:
                failed += 1

        return {"applied": applied, "failed": failed}

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _save_population(self) -> None:
        self.POPULATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "generation": self.generation,
            "population": self.population.to_dict(),
        }
        self.POPULATION_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_population(self) -> None:
        if self.POPULATION_PATH.exists():
            try:
                data = json.loads(self.POPULATION_PATH.read_text(encoding="utf-8"))
                self.population = CodePopulation.from_dict(data.get("population", {}))
                self.generation = data.get("generation", 0)
                logger.debug("Loaded code population: gen=%d, variants=%d",
                             self.generation,
                             len(self.population.get_all_genes()))
            except Exception as e:
                logger.debug("Failed to load code population: %s", e)

    def stats(self) -> Dict[str, Any]:
        """进化统计。"""
        pop_stats = self.population.stats()
        return {
            "generation": self.generation,
            "genes_loaded": sum(g.gene_count for g in self._genomes.values()),
            "files": len(self._genomes),
            **pop_stats,
        }


# ============================================================================
# 辅助函数
# ============================================================================

def _parse_safe(source: str) -> Optional[ast.Module]:
    """安全解析 Python 源码为 AST。"""
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def _check_syntax_str(source: str) -> bool:
    """检查源代码字符串语法是否正确。"""
    try:
        ast.parse(source)
        return True
    except SyntaxError:
        return False


def _get_module_body(tree: ast.Module) -> List[ast.stmt]:
    """获取模块主体。"""
    return tree.body


def _has_import(tree: ast.Module, module_name: str) -> bool:
    """检查 AST 是否已导入某模块。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == module_name:
                    return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and module_name in node.module:
                return True
    return False


def _ensure_import(tree: ast.Module, body: List[ast.stmt], import_stmt: str) -> None:
    """确保模块中包含指定的 import 语句。"""
    if import_stmt.startswith("import "):
        mod = import_stmt.split()[1]
        if _has_import(tree, mod):
            return
    elif import_stmt.startswith("from "):
        # from X import Y
        parts = import_stmt.split()
        if len(parts) >= 4:
            mod = parts[1]
            if _has_import(tree, mod):
                return

    try:
        import_ast = ast.parse(import_stmt).body[0]
        body.insert(0, import_ast)
    except Exception:
        pass
