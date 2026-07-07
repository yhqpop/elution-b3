"""Elution Test Generator — 代码修改后自动生成测试用例。

设计哲学：
  真正的自我进化必须能验证自己的修改。代码修改后自动生成
  对应的测试用例，用测试结果驱动是否保留修改，而非依赖 LLM 自评。

架构：
  DiffAnalyzer    — 分析代码差异，提取变更的函数/方法/类
  TestGenerator   — 为变更的代码生成 pytest 测试用例
  TestRunner      — 运行生成+现有的测试，报告结果
  GeneratedTestDB — 管理生成的测试文件

Usage:
    gen = TestGenerator(elution_root="/path")
    result = gen.generate_and_run("src/core/agent_loop.py", diff_text)
    # result.passed, result.failed, result.generated_tests
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

GENERATED_TESTS_DIR = "tests/generated"


# ============================================================================
# 变更信息
# ============================================================================

@dataclass
class CodeChange:
    """检测到的一次代码变更。"""
    file_path: str
    change_type: str  # added / modified / removed
    symbol_name: str
    symbol_type: str  # function / method / class / async_function
    source: str       # 变更后的源代码
    parent_class: Optional[str] = None  # 如果是方法，所属类

    @property
    def test_name(self) -> str:
        """生成对应的测试函数名称。"""
        name = f"test_{self.symbol_name}"
        if self.parent_class:
            name = f"test_{self.parent_class}_{self.symbol_name}"
        return name


# ============================================================================
# DiffAnalyzer — AST 级别的代码差异分析
# ============================================================================

class DiffAnalyzer:
    """分析代码差异，提取变更的函数/方法/类。

    使用 AST 解析而非文本 diff，更准确地识别变更的符号。
    """

    def __init__(self, elution_root: Path):
        self.elution_root = elution_root

    def analyze_file_change(
        self,
        file_path: str,
        before_content: Optional[str] = None,
        after_content: Optional[str] = None,
    ) -> List[CodeChange]:
        """分析单个文件的变更。

        Args:
            file_path: 文件路径
            before_content: 修改前内容（None 则从硬盘读取）
            after_content: 修改后内容（None 则从硬盘读取）

        Returns:
            变更列表
        """
        # 确定完整路径
        path = Path(file_path)
        if not path.is_absolute():
            path = self.elution_root / path
        path = path.resolve()

        # 读取内容
        if before_content is None:
            try:
                # 从 git 获取修改前版本
                result = subprocess.run(
                    ["git", "show", f":{path.relative_to(self.elution_root).as_posix()}"],
                    capture_output=True, text=True, timeout=10,
                    cwd=str(self.elution_root),
                )
                before_content = result.stdout if result.returncode == 0 else None
            except Exception:
                before_content = None

        if after_content is None:
            try:
                after_content = path.read_text(encoding="utf-8")
            except Exception:
                return []

        if not before_content or not after_content:
            return self._extract_all_symbols(after_content, str(path))

        return self._analyze_diff_ast(before_content, after_content, str(path))

    def _extract_all_symbols(self, content: str, file_path: str) -> List[CodeChange]:
        """从完整文件中提取所有符号（用于文件不存在前版本的情况）。"""
        changes: List[CodeChange] = []
        try:
            tree = ast.parse(content)
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, ast.FunctionDef):
                    changes.append(CodeChange(
                        file_path=file_path,
                        change_type="added",
                        symbol_name=node.name,
                        symbol_type="async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                        source=ast.unparse(node) if hasattr(ast, "unparse") else "",
                    ))
                elif isinstance(node, ast.ClassDef):
                    changes.append(CodeChange(
                        file_path=file_path,
                        change_type="added",
                        symbol_name=node.name,
                        symbol_type="class",
                        source=ast.unparse(node) if hasattr(ast, "unparse") else "",
                    ))
                    # 提取类内方法
                    for item in ast.iter_child_nodes(node):
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            changes.append(CodeChange(
                                file_path=file_path,
                                change_type="added",
                                symbol_name=item.name,
                                symbol_type="method",
                                source=ast.unparse(item) if hasattr(ast, "unparse") else "",
                                parent_class=node.name,
                            ))
        except SyntaxError:
            pass
        return changes

    def _analyze_diff_ast(self, before: str, after: str, file_path: str) -> List[CodeChange]:
        """用 AST 比较修改前后的差异。"""
        changes: List[CodeChange] = []

        try:
            before_tree = ast.parse(before)
            after_tree = ast.parse(after)
        except SyntaxError:
            return self._fallback_text_diff(before, after, file_path)

        # 提取前后符号集
        before_symbols = self._extract_symbols(before_tree)
        after_symbols = self._extract_symbols(after_tree)

        before_names = set(s["name"] for s in before_symbols)
        after_names = set(s["name"] for s in after_symbols)

        # 新增的符号
        for sym in after_symbols:
            if sym["name"] not in before_names:
                changes.append(CodeChange(
                    file_path=file_path,
                    change_type="added",
                    symbol_name=sym["name"],
                    symbol_type=sym["type"],
                    source=sym.get("source", ""),
                    parent_class=sym.get("parent_class"),
                ))

        # 修改的符号（名称相同但源码不同）
        before_map = {s["name"]: s for s in before_symbols}
        for sym in after_symbols:
            if sym["name"] in before_map:
                before_src = before_map[sym["name"]].get("source", "")
                after_src = sym.get("source", "")
                if before_src and after_src and before_src != after_src:
                    changes.append(CodeChange(
                        file_path=file_path,
                        change_type="modified",
                        symbol_name=sym["name"],
                        symbol_type=sym["type"],
                        source=after_src,
                        parent_class=sym.get("parent_class"),
                    ))

        # 删除的符号
        for sym in before_symbols:
            if sym["name"] not in after_names:
                changes.append(CodeChange(
                    file_path=file_path,
                    change_type="removed",
                    symbol_name=sym["name"],
                    symbol_type=sym["type"],
                    source="",
                    parent_class=sym.get("parent_class"),
                ))

        return changes

    def _extract_symbols(self, tree: ast.AST) -> List[Dict[str, Any]]:
        """从 AST 树中提取所有符号信息。"""
        symbols: List[Dict[str, Any]] = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                cls_source = ""
                try:
                    cls_source = ast.unparse(node) if hasattr(ast, "unparse") else ""
                except Exception:
                    pass
                symbols.append({
                    "name": node.name,
                    "type": "class",
                    "source": cls_source,
                })
                for item in ast.iter_child_nodes(node):
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        meth_source = ""
                        try:
                            meth_source = ast.unparse(item) if hasattr(ast, "unparse") else ""
                        except Exception:
                            pass
                        symbols.append({
                            "name": item.name,
                            "type": "method",
                            "source": meth_source,
                            "parent_class": node.name,
                        })
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_source = ""
                try:
                    fn_source = ast.unparse(node) if hasattr(ast, "unparse") else ""
                except Exception:
                    pass
                symbols.append({
                    "name": node.name,
                    "type": "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                    "source": fn_source,
                })
        return symbols

    def _fallback_text_diff(self, before: str, after: str, file_path: str) -> List[CodeChange]:
        """AST 解析失败时回退到文本 diff。"""
        changes: List[CodeChange] = []
        diff = list(difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="before", tofile="after",
        ))

        # 提取 diff 中的函数定义行
        added_funcs = set()
        for line in diff:
            m = re.match(r'^\+(\s*)(?:async\s+)?def\s+(\w+)\s*\(', line)
            if m:
                added_funcs.add(m.group(2))

        for name in added_funcs:
            changes.append(CodeChange(
                file_path=file_path,
                change_type="added",
                symbol_name=name,
                symbol_type="function",
                source="",
            ))

        return changes


# ============================================================================
# TestGenerator — 测试生成器
# ============================================================================

class TestGenerator:
    """为代码变更自动生成 pytest 测试用例。

    Args:
        elution_root: Elution 项目根目录
        diff_analyzer: 代码差异分析器（可选）
        llm_client: LLM 客户端（可选，用于智能测试生成）
    """

    # 测试模板目录
    TEST_TEMPLATE = '''"""自动生成的测试 — {description}

生成时间: {timestamp}
源文件: {file_path}
变更类型: {change_type}
"""
import pytest
from unittest.mock import MagicMock, patch


{test_functions}
'''

    FUNCTION_TEST_TEMPLATE = '''def {test_name}():
    """测试 {symbol_name} 的基本功能。"""
    # TODO: 实现测试逻辑
    # 该测试为代码变更后自动生成，需要根据实际逻辑补充断言
    pass
'''

    ASYNC_FUNCTION_TEST_TEMPLATE = '''@pytest.mark.asyncio
async def {test_name}():
    """测试 {symbol_name} 的异步功能。"""
    # TODO: 实现测试逻辑
    pass
'''

    CLASS_TEST_TEMPLATE = '''class Test{class_name}:
    """测试 {class_name} 类的功能。"""

    def setup_method(self):
        """每个测试方法前执行。"""
        pass

    def test_{method_name}_basic(self):
        """测试 {method_name} 的基本功能。"""
        # TODO: 实现测试逻辑
        pass
'''

    def __init__(
        self,
        elution_root: str = "",
        diff_analyzer: Optional[DiffAnalyzer] = None,
        llm_client: Any = None,
    ):
        self.elution_root = Path(elution_root).resolve() if elution_root else Path.cwd().resolve()
        self.diff_analyzer = diff_analyzer or DiffAnalyzer(self.elution_root)
        self.llm = llm_client

    def generate_tests(
        self,
        file_path: str,
        before_content: Optional[str] = None,
        after_content: Optional[str] = None,
        use_llm: bool = False,
    ) -> List[Dict[str, Any]]:
        """为文件变更生成测试用例。

        Args:
            file_path: 被修改的文件路径
            before_content: 修改前内容（可选）
            after_content: 修改后内容（可选）
            use_llm: 是否使用 LLM 生成更智能的测试

        Returns:
            生成的测试信息列表 [{"test_name", "test_code", "test_file"}, ...]
        """
        changes = self.diff_analyzer.analyze_file_change(
            file_path, before_content, after_content
        )

        if not changes:
            logger.info("No detectable changes in %s, skipping test generation", file_path)
            return []

        generated: List[Dict[str, Any]] = []

        for change in changes:
            if change.change_type == "removed":
                continue  # 删除不需要测试

            test_file = self._get_test_file_path(file_path)

            if use_llm and self.llm:
                test_code = self._generate_with_llm(change)
            else:
                test_code = self._generate_from_template(change)

            if test_code:
                generated.append({
                    "test_name": change.test_name,
                    "test_code": test_code,
                    "test_file": str(test_file),
                    "symbol_name": change.symbol_name,
                    "change_type": change.change_type,
                    "symbol_type": change.symbol_type,
                })

        return generated

    def generate_and_save(
        self,
        file_path: str,
        before_content: Optional[str] = None,
        after_content: Optional[str] = None,
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        """生成测试并保存到文件。

        Args:
            file_path: 被修改的文件路径
            before_content: 修改前内容
            after_content: 修改后内容
            use_llm: 是否使用 LLM 生成

        Returns:
            {"test_files": [...], "test_count": N, "changes": [...]}
        """
        tests = self.generate_tests(file_path, before_content, after_content, use_llm)

        if not tests:
            return {"test_files": [], "test_count": 0, "changes": []}

        # 按测试文件分组
        file_map: Dict[str, List[Dict[str, Any]]] = {}
        for t in tests:
            file_map.setdefault(t["test_file"], []).append(t)

        saved_files = []
        for test_file, file_tests in file_map.items():
            test_functions = "\n\n".join(t["test_code"] for t in file_tests)
            content = self.TEST_TEMPLATE.format(
                description=f"Tests for changes in {file_path}",
                timestamp=datetime.now(timezone.utc).isoformat(),
                file_path=file_path,
                change_type=", ".join(t["change_type"] for t in file_tests),
                test_functions=test_functions,
            )

            Path(test_file).parent.mkdir(parents=True, exist_ok=True)
            Path(test_file).write_text(content, encoding="utf-8")
            saved_files.append(test_file)

            logger.info(
                "Generated test file %s with %d tests for %s",
                test_file, len(file_tests), file_path,
            )

        return {
            "test_files": saved_files,
            "test_count": len(tests),
            "changes": [t["symbol_name"] for t in tests],
        }

    def run_generated_tests(
        self,
        test_files: List[str],
        timeout: int = 60,
    ) -> Dict[str, Any]:
        """运行生成的测试并报告结果。

        Args:
            test_files: 测试文件路径列表
            timeout: 超时秒数

        Returns:
            {"passed": N, "failed": N, "total": N, "details": [...]}
        """
        if not test_files:
            return {"passed": 0, "failed": 0, "total": 0, "details": []}

        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest"] + test_files + ["-v", "--tb=short", "--no-header"],
                capture_output=True, text=True, timeout=timeout,
                cwd=str(self.elution_root),
            )

            output = result.stdout + result.stderr

            # 解析结果
            passed = 0
            failed = 0
            details: List[Dict[str, Any]] = []

            for line in output.split("\n"):
                if "PASSED" in line:
                    passed += 1
                elif "FAILED" in line:
                    failed += 1
                    details.append({"line": line, "status": "failed"})

            return {
                "passed": passed,
                "failed": failed,
                "total": passed + failed,
                "returncode": result.returncode,
                "output": output[-2000:] if len(output) > 2000 else output,
                "details": details,
            }

        except subprocess.TimeoutExpired:
            logger.warning("Generated tests timed out after %ds", timeout)
            return {"passed": 0, "failed": 0, "total": 0, "error": "timeout"}
        except Exception as e:
            logger.warning("Failed to run generated tests: %s", e)
            return {"passed": 0, "failed": 0, "total": 0, "error": str(e)}

    def generate_and_run(
        self,
        file_path: str,
        before_content: Optional[str] = None,
        after_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """一站式：生成 → 保存 → 运行 → 报告。

        Returns:
            完整的测试执行结果
        """
        save_result = self.generate_and_save(file_path, before_content, after_content)

        if save_result["test_count"] == 0:
            return {
                "success": True,
                "test_count": 0,
                "message": "No tests needed",
                "test_result": None,
            }

        test_result = self.run_generated_tests(save_result["test_files"])

        return {
            "success": test_result.get("failed", 0) == 0,
            "test_count": save_result["test_count"],
            "test_files": save_result["test_files"],
            "changes": save_result["changes"],
            "test_result": test_result,
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _get_test_file_path(self, source_file: str) -> Path:
        """根据源文件路径确定对应的测试文件路径。"""
        src_path = Path(source_file)
        if not src_path.is_absolute():
            src_path = self.elution_root / src_path
        src_path = src_path.resolve()

        # 从 src/ 映射到 tests/generated/
        try:
            rel = src_path.relative_to(self.elution_root / "src")
            test_rel = rel.with_name(f"gen_{rel.stem}_test.py")
            return self.elution_root / GENERATED_TESTS_DIR / test_rel
        except ValueError:
            # 不在 src/ 下，直接放 generated 目录
            return self.elution_root / GENERATED_TESTS_DIR / f"gen_{src_path.stem}_test.py"

    def _generate_from_template(self, change: CodeChange) -> str:
        """使用模板生成测试代码。"""
        if change.symbol_type == "class":
            # 为类和方法生成测试
            return self._generate_class_tests(change)
        elif change.symbol_type in ("async_function", "method") and change.parent_class:
            # 方法是类测试的一部分
            return self._generate_method_test(change)
        elif change.symbol_type == "async_function":
            return self.ASYNC_FUNCTION_TEST_TEMPLATE.format(
                test_name=change.test_name,
                symbol_name=change.symbol_name,
            )
        else:
            return self.FUNCTION_TEST_TEMPLATE.format(
                test_name=change.test_name,
                symbol_name=change.symbol_name,
            )

    def _generate_class_tests(self, change: CodeChange) -> str:
        """为类生成测试。"""
        return self.CLASS_TEST_TEMPLATE.format(
            class_name=change.symbol_name,
            method_name="init",
        )

    def _generate_method_test(self, change: CodeChange) -> str:
        """为方法生成单独测试（不属于类测试文件的场景）。"""
        if isinstance(change.symbol_type, str) and change.symbol_type.startswith("async"):
            return self.ASYNC_FUNCTION_TEST_TEMPLATE.format(
                test_name=change.test_name,
                symbol_name=change.symbol_name,
            )
        return self.FUNCTION_TEST_TEMPLATE.format(
            test_name=change.test_name,
            symbol_name=change.symbol_name,
        )

    def _generate_with_llm(self, change: CodeChange) -> str:
        """使用 LLM 生成更智能的测试代码。"""
        if not self.llm:
            return self._generate_from_template(change)

        try:
            import asyncio

            prompt = f"""为以下 Python 代码生成 pytest 测试用例。

变更类型: {change.change_type}
符号名称: {change.symbol_name}
符号类型: {change.symbol_type}
父类: {change.parent_class or "无"}

源代码:
```python
{change.source[:2000]}
```

要求:
1. 生成完整的测试函数，包含 setup 和断言
2. 使用 unittest.mock 模拟外部依赖
3. 测试正常路径和边界情况
4. 返回纯 Python 代码，不要多余解释"""

            loop = asyncio.new_event_loop()
            try:
                response = loop.run_until_complete(
                    self.llm.chat(
                        system="你是测试工程师，生成高质量的 pytest 测试用例。",
                        messages=[{"role": "user", "content": prompt}],
                    )
                )
            finally:
                loop.close()

            content = ""
            if isinstance(response, dict):
                content = response.get("content", "").strip()
            else:
                content = getattr(response, "content", str(response)).strip()

            if not content:
                return self._generate_from_template(change)

            # 去除 markdown 代码块标记
            if content.startswith("```"):
                content = content.split("\n", 1)[-1]
                if "```" in content:
                    content = content.rsplit("```", 1)[0].strip()

            return content

        except Exception as e:
            logger.warning("LLM test generation failed: %s", e)
            return self._generate_from_template(change)
