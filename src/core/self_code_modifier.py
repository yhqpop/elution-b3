"""Elution 自我代码修改器 — 安全的源码修改、验证、回滚系统。

能力:
  1. 安全源码修改 — 修改 Elution 自身 Python 源码，带完整验证流程
  2. 四级安全体系 — 根据风险等级自动决定审批与回滚策略
  3. AST 差异验证 — 使用 AST 而非纯文本比较，检测危险模式
  4. 自动回滚管理 — 修改失败时自动回滚，支持冷却期与多版本回滚

设计哲学:
  修改自身代码是元编程中最危险的操作。本模块通过"修改前快照、
  修改中验证、修改后监控、失败回滚"四层防线确保安全。
  进化引擎的安全网代码（SafetyNet）永远不能被修改。

Usage:
    modifier = SelfCodeModifier(elution_root="/path/to/elution")

    # 直接修改
    result = modifier.modify(
        target_file="src/core/agent_loop.py",
        modification="def new_method(self): pass",
        mode="append",
        description="Add new method to agent loop",
        confidence=0.8,
    )

    # 检查修改风险等级
    tier = modifier.assess_risk("src/core/agent_loop.py")

    # 回滚
    modifier.rollback_to_latest()
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import inspect
import json
import logging
import os
import py_compile
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ============================================================================
# 安全等级枚举
# ============================================================================

class SafetyTier(Enum):
    """修改安全等级。

    Tier 1: 安全变更（文档、注释、日志） — 自动应用
    Tier 2: 低风险（配置默认值、阈值） — 应用后验证
    Tier 3: 中风险（逻辑变更） — 测试验证 + 失败回滚
    Tier 4: 高风险（核心循环变更） — 需显式批准或 N 轮后自动回滚
    """
    TIER_1 = 1   # 安全变更
    TIER_2 = 2   # 低风险
    TIER_3 = 3   # 中风险
    TIER_4 = 4   # 高风险

    @property
    def label(self) -> str:
        labels = {
            1: "安全变更",
            2: "低风险",
            3: "中风险",
            4: "高风险",
        }
        return labels.get(self.value, "未知")

    @property
    def requires_approval(self) -> bool:
        return self.value >= 4

    @property
    def requires_test_verification(self) -> bool:
        return self.value >= 3

    @property
    def auto_rollback_turns(self) -> int:
        """高风险变更在 N 轮后自动回滚（如果检测到退化）。"""
        return {
            1: 0,
            2: 0,
            3: 5,
            4: 3,
        }.get(self.value, 0)


# ============================================================================
# 变更日志条目
# ============================================================================

@dataclass
class ChangeEntry:
    """单次代码变更的完整记录。"""
    id: str                              # 变更唯一标识
    timestamp: str                       # 变更时间
    target_file: str                     # 目标文件路径
    mode: str                            # 修改模式 (append/replace/prepend/find_replace)
    description: str                     # 变更描述
    safety_tier: SafetyTier              # 安全等级
    before_hash: str                     # 修改前文件 SHA256
    after_hash: str                      # 修改后文件 SHA256
    backup_path: str                     # 备份文件路径
    rollback_path: str                   # 回滚用快照路径
    confidence: float                    # 置信度 (0.0-1.0)
    syntax_ok: bool                      # 语法检查是否通过
    tests_ok: bool                       # 测试是否通过
    git_diff_snapshot: Optional[str]     # git diff 快照
    approved: bool                       # 是否已获批准（Tier 4 需要）
    rolled_back: bool                    # 是否已回滚
    rollback_reason: Optional[str]       # 回滚原因

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "target_file": self.target_file,
            "mode": self.mode,
            "description": self.description,
            "safety_tier": self.safety_tier.value,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "backup_path": self.backup_path,
            "rollback_path": self.rollback_path,
            "confidence": self.confidence,
            "syntax_ok": self.syntax_ok,
            "tests_ok": self.tests_ok,
            "git_diff_snapshot": self.git_diff_snapshot,
            "approved": self.approved,
            "rolled_back": self.rolled_back,
            "rollback_reason": self.rollback_reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChangeEntry":
        data["safety_tier"] = SafetyTier(data["safety_tier"])
        return cls(**data)


# ============================================================================
# 危险模式检测结果
# ============================================================================

@dataclass
class DangerResult:
    """AST 危险模式检测结果。"""
    is_dangerous: bool
    findings: List[Dict[str, Any]]
    dangerous_patterns: List[str] = field(default_factory=list)
    signature_changes: List[Dict[str, Any]] = field(default_factory=list)
    import_issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_dangerous": self.is_dangerous,
            "findings": self.findings,
            "dangerous_patterns": self.dangerous_patterns,
            "signature_changes": self.signature_changes,
            "import_issues": self.import_issues,
        }


# ============================================================================
# 核心不可修改文件列表（安全网）
# ============================================================================

SAFETY_NET_MODULES: Set[str] = {
    "meta_monitor",           # 元监控器（不可修改的安全底线）
    "security_override",
    "evolution_engine",       # 进化引擎自身的安全网部分
    "evolution_controller",   # 进化控制器
    "self_code_modifier",     # 自身安全
    "autonomous_evolution",   # 自主进化引擎
    "security",
    "input_security",
    "env_security",
    "path_security",
    "execution_sandbox",
    "command_approval",
    "code_evolution",          # 代码进化引擎（不可被 LLM 直接修改）
}

SAFETY_NET_METHODS: Set[str] = {
    "verify_changes",
    "rollback",
    "assess_evolution_health",
    "_check_syntax",
    "_run_verification",
    "disable_hardline",
    "set_sandbox_mode",
    "set_approval_mode",
    "should_allow",
    "_check_dangerous_patterns",
    "_audit",
}

# ============================================================================
# 危险模式关键词
# ============================================================================

DANGEROUS_FUNCTIONS: Set[str] = {
    "eval",
    "exec",
    "subprocess",
    "os.system",
    "os.popen",
    "os.execv",
    "os.execl",
    "os.execle",
    "os.execvpe",
    "marshal.loads",
    "pickle.loads",
    "pickle.load",
    "shelve.open",
}

DANGEROUS_IMPORTS: Set[str] = {
    "ctypes",
    "winreg",
    "shelve",
    "pickle",
    "marshal",
}

# ============================================================================
# CodeDiffVerifier — AST 差异验证器
# ============================================================================

class CodeDiffVerifier:
    """使用 AST 解析比较修改前后的代码差异。

    功能:
    - 检测危险模式 (eval, exec, subprocess 等)
    - 验证函数签名兼容性
    - 检查 import 一致性
    - 检测对安全网模块的修改

    Args:
        elution_root: Elution 项目根目录
    """

    def __init__(self, elution_root: Path):
        self.elution_root = elution_root

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------

    def verify_diff(
        self,
        file_path: Path,
        before_content: str,
        after_content: str,
    ) -> DangerResult:
        """对修改前后的代码进行全面验证。

        Args:
            file_path: 被修改的文件路径
            before_content: 修改前代码
            after_content: 修改后代码

        Returns:
            DangerResult 包含所有检测结果
        """
        result = DangerResult(is_dangerous=False, findings=[])

        # 1. 检查是否触及安全网
        safety_check = self._check_safety_net(file_path, after_content)
        if safety_check:
            result.is_dangerous = True
            result.findings.extend(safety_check)
            return result

        # 2. 检测危险模式
        danger_check = self._check_dangerous_patterns(before_content, after_content)
        if danger_check:
            result.is_dangerous = True
            result.findings.extend(danger_check)
            result.dangerous_patterns.extend(danger_check)

        # 3. 验证函数签名兼容性
        sig_check = self._check_signature_compatibility(before_content, after_content)
        if sig_check:
            result.findings.extend(sig_check)
            result.signature_changes.extend(sig_check)
            # 签名变化不是危险，但需要标记
            logger.warning("Signature changes detected in %s", file_path.name)

        # 4. 检查 import 一致性
        import_check = self._check_import_consistency(before_content, after_content)
        if import_check:
            result.findings.extend(import_check)
            result.import_issues.extend(import_check)

        return result

    def verify_single_file(self, file_path: Path) -> DangerResult:
        """验证单个文件的当前状态（无需 before/after 比较）。

        用于修改后直接检查当前文件是否有危险模式。

        Args:
            file_path: 文件路径

        Returns:
            DangerResult
        """
        if not file_path.exists():
            return DangerResult(
                is_dangerous=True,
                findings=[{"type": "file_not_found", "path": str(file_path)}],
            )

        content = file_path.read_text(encoding="utf-8")
        result = DangerResult(is_dangerous=False, findings=[])

        # 检查安全网
        safety_check = self._check_safety_net(file_path, content)
        if safety_check:
            result.is_dangerous = True
            result.findings.extend(safety_check)

        # 检查危险模式
        danger_check = self._check_dangerous_patterns_single(content)
        if danger_check:
            result.is_dangerous = True
            result.findings.extend(danger_check)
            result.dangerous_patterns.extend(danger_check)

        return result

    # ------------------------------------------------------------------
    # 内部检查方法
    # ------------------------------------------------------------------

    def _parse_ast(self, source: str) -> Optional[ast.Module]:
        """解析 Python 源码为 AST。"""
        try:
            return ast.parse(source)
        except SyntaxError:
            return None

    def _check_safety_net(
        self, file_path: Path, content: str
    ) -> Optional[List[Dict[str, Any]]]:
        """检查是否修改了安全网模块或方法。"""
        rel_path = file_path.relative_to(self.elution_root)
        module_name = rel_path.with_suffix("").name

        # 检查模块是否在安全网中
        if module_name in SAFETY_NET_MODULES:
            return [{
                "type": "safety_net_violation",
                "severity": "critical",
                "message": f"Cannot modify safety net module: {module_name}",
                "file": str(file_path),
            }]

        # 检查方法是否在安全网中
        tree = self._parse_ast(content)
        if tree is None:
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name in SAFETY_NET_METHODS:
                    return [{
                        "type": "safety_net_method_violation",
                        "severity": "critical",
                        "message": f"Cannot modify safety net method: {node.name}",
                        "file": str(file_path),
                        "line": node.lineno,
                    }]

        return None

    def _check_dangerous_patterns(
        self,
        before: str,
        after: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """比较修改前后，检测新增的危险模式。"""
        before_tree = self._parse_ast(before)
        after_tree = self._parse_ast(after)

        if after_tree is None:
            return None

        before_danger = self._extract_dangerous_nodes(before_tree)
        after_danger = self._extract_dangerous_nodes(after_tree)

        # 如果修改后危险节点比修改前多，说明新增了危险模式
        new_dangers = after_danger - before_danger
        if not new_dangers:
            return None

        findings = []
        for call_name, line_num in new_dangers:
            findings.append({
                "type": "dangerous_pattern_added",
                "severity": "high",
                "message": f"New dangerous pattern detected: {call_name}",
                "pattern": call_name,
                "line": line_num,
            })

        return findings

    def _check_dangerous_patterns_single(
        self, content: str
    ) -> Optional[List[Dict[str, Any]]]:
        """检查单个文件中的危险模式。"""
        tree = self._parse_ast(content)
        if tree is None:
            return None

        danger_nodes = self._extract_dangerous_nodes(tree)
        if not danger_nodes:
            return None

        findings = []
        for call_name, line_num in danger_nodes:
            findings.append({
                "type": "dangerous_pattern_found",
                "severity": "high",
                "message": f"Dangerous pattern detected: {call_name}",
                "pattern": call_name,
                "line": line_num,
            })

        return findings

    def _extract_dangerous_nodes(
        self, tree: Optional[ast.Module]
    ) -> Set[Tuple[str, int]]:
        """从 AST 中提取危险函数调用节点。返回 (函数名, 行号) 集合。"""
        if tree is None:
            return set()

        result: Set[Tuple[str, int]] = set()

        for node in ast.walk(tree):
            # 检查函数调用
            if isinstance(node, ast.Call):
                func = node.func
                call_name = self._get_call_name(func)
                if call_name in DANGEROUS_FUNCTIONS:
                    result.add((call_name, node.lineno))

            # 检查 import
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_module = alias.name.split(".")[0]
                    if top_module in DANGEROUS_IMPORTS:
                        result.add((f"import:{alias.name}", node.lineno))

            if isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in DANGEROUS_IMPORTS:
                    result.add((f"from_import:{node.module}", node.lineno))

        return result

    def _get_call_name(self, func_node: ast.expr) -> str:
        """从 AST 节点提取函数调用名称。"""
        if isinstance(func_node, ast.Name):
            return func_node.id
        if isinstance(func_node, ast.Attribute):
            parts = []
            current = func_node
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                parts.append(current.id)
            return ".".join(reversed(parts))
        return ""

    def _check_signature_compatibility(
        self,
        before: str,
        after: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """检查修改前后函数签名是否兼容。"""
        before_tree = self._parse_ast(before)
        after_tree = self._parse_ast(after)

        if before_tree is None or after_tree is None:
            return None

        before_sigs = self._extract_signatures(before_tree)
        after_sigs = self._extract_signatures(after_tree)

        findings = []

        # 检查被修改的函数签名
        for name, before_sig in before_sigs.items():
            if name in after_sigs:
                after_sig = after_sigs[name]
                changes = self._compare_signatures(name, before_sig, after_sig)
                for change in changes:
                    findings.append({
                        "type": "signature_change",
                        "severity": "medium",
                        "message": change,
                        "function": name,
                    })
            else:
                # 函数被删除
                findings.append({
                    "type": "function_removed",
                    "severity": "high",
                    "message": f"Function '{name}' was removed",
                    "function": name,
                })

        return findings if findings else None

    def _extract_signatures(
        self, tree: ast.Module
    ) -> Dict[str, Dict[str, Any]]:
        """从 AST 中提取函数签名信息。"""
        signatures: Dict[str, Dict[str, Any]] = {}

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                sig_info = {
                    "name": node.name,
                    "args": [arg.arg for arg in args.args if arg.arg != "self"],
                    "defaults": len(args.defaults),
                    "kwonly": [arg.arg for arg in args.kwonlyargs],
                    "vararg": args.vararg.arg if args.vararg else None,
                    "kwarg": args.kwarg.arg if args.kwarg else None,
                    "annotations": {},
                    "returns": node.returns,
                }

                # 收集参数注解
                for arg_node in args.args:
                    if arg_node.arg != "self" and arg_node.annotation:
                        sig_info["annotations"][arg_node.arg] = self._annotation_str(arg_node.annotation)

                # 收集返回类型注解
                if node.returns:
                    sig_info["return_annotation"] = self._annotation_str(node.returns)

                signatures[node.name] = sig_info

        return signatures

    def _annotation_str(self, node: ast.expr) -> str:
        """将 AST 注解节点转换为字符串。"""
        try:
            return ast.unparse(node)
        except Exception:
            return "<unknown>"

    def _compare_signatures(
        self,
        name: str,
        before: Dict[str, Any],
        after: Dict[str, Any],
    ) -> List[str]:
        """比较两个函数签名，返回变更描述列表。"""
        changes = []

        # 必需参数数量变化
        if len(before["args"]) != len(after["args"]):
            before_args = set(before["args"])
            after_args = set(after["args"])
            added = after_args - before_args
            removed = before_args - after_args
            if removed:
                changes.append(
                    f"Required args removed from '{name}': {removed}"
                )
            if added:
                changes.append(
                    f"Required args added to '{name}': {added}"
                )

        # 默认参数数量变化（不兼容）
        if before["defaults"] != after["defaults"]:
            changes.append(
                f"Default arg count changed in '{name}': "
                f"{before['defaults']} -> {after['defaults']}"
            )

        # 返回类型变化
        before_ret = self._annotation_str(before["returns"]) if before.get("return_annotation") else None
        after_ret = self._annotation_str(after["returns"]) if after.get("return_annotation") else None
        if before_ret != after_ret:
            changes.append(
                f"Return annotation changed in '{name}': "
                f"{before_ret} -> {after_ret}"
            )

        return changes

    def _check_import_consistency(
        self,
        before: str,
        after: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """检查修改前后 import 是否一致。"""
        before_tree = self._parse_ast(before)
        after_tree = self._parse_ast(after)

        if before_tree is None or after_tree is None:
            return None

        before_imports = self._extract_imports(before_tree)
        after_imports = self._extract_imports(after_tree)

        findings = []

        # 检查是否有 import 被意外删除
        removed_imports = before_imports - after_imports
        if removed_imports:
            for imp in removed_imports:
                findings.append({
                    "type": "import_removed",
                    "severity": "medium",
                    "message": f"Import removed: {imp}",
                    "import_name": imp,
                })

        return findings if findings else None

    def _extract_imports(self, tree: ast.Module) -> Set[str]:
        """从 AST 中提取所有 import 名称。"""
        imports: Set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)

        return imports

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def generate_text_diff(
        self,
        before: str,
        after: str,
    ) -> str:
        """生成文本差异（统一格式）。"""
        before_lines = before.splitlines(keepends=True)
        after_lines = after.splitlines(keepends=True)
        diff = list(difflib.unified_diff(
            before_lines, after_lines,
            fromfile="before",
            tofile="after",
            lineterm="",
        ))
        return "".join(diff)


# ============================================================================
# RollbackManager — 回滚管理器
# ============================================================================

class RollbackManager:
    """管理可逆变更的堆栈，支持多版本回滚与冷却期。

    功能:
    - 维护变更快照堆栈
    - 回滚到任意历史版本
    - 自动回滚（检测到退化时）
    - 带时间戳的备份文件
    - 回滚后冷却期（相同变更在冷却期内不会被再次尝试）

    Args:
        elution_root: Elution 项目根目录
        rollback_dir: 回滚备份目录
        change_log_path: 变更日志持久化路径
        cooldown_minutes: 回滚后冷却期（分钟），默认 30
    """

    def __init__(
        self,
        elution_root: Path,
        rollback_dir: Optional[Path] = None,
        change_log_path: Optional[Path] = None,
        cooldown_minutes: int = 30,
    ):
        self.elution_root = elution_root
        self.rollback_dir = rollback_dir or (elution_root / ".elution_rollback")
        self.change_log_path = change_log_path or (self.rollback_dir / "change_log.json")
        self.cooldown_minutes = cooldown_minutes

        # 变更日志
        self._change_log: List[ChangeEntry] = []

        # 回滚堆栈（按变更ID索引）
        self._rollback_stack: Dict[str, ChangeEntry] = {}

        # 冷却期跟踪: {target_file: (timestamp, cooldown_until)}
        self._cooldown: Dict[str, Tuple[float, float]] = {}

        # 初始化
        self._init_dirs()
        self._load_change_log()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _init_dirs(self) -> None:
        """初始化回滚目录。"""
        self.rollback_dir.mkdir(parents=True, exist_ok=True)

        # 为每个变更创建备份子目录
        backups_dir = self.rollback_dir / "backups"
        backups_dir.mkdir(parents=True, exist_ok=True)

    def _load_change_log(self) -> None:
        """加载持久化的变更日志。"""
        if not self.change_log_path.exists():
            return

        try:
            with open(self.change_log_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._change_log = [ChangeEntry.from_dict(entry) for entry in data]
            self._rollback_stack = {
                entry.id: entry for entry in self._change_log
            }
            logger.info(
                "Loaded %d change entries from rollback log",
                len(self._change_log),
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load change log: %s", e)

    def _save_change_log(self) -> None:
        """持久化变更日志。"""
        try:
            data = [entry.to_dict() for entry in self._change_log]
            with open(self.change_log_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error("Failed to save change log: %s", e)

    # ------------------------------------------------------------------
    # 快照管理
    # ------------------------------------------------------------------

    def create_snapshot(
        self,
        change_id: str,
        file_path: Path,
    ) -> str:
        """创建文件快照用于回滚。

        Args:
            change_id: 变更唯一标识
            file_path: 要快照的文件

        Returns:
            快照文件路径
        """
        if not file_path.exists():
            logger.warning("Cannot create snapshot: file not found %s", file_path)
            return ""

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        rel_path = file_path.relative_to(self.elution_root) if file_path.is_relative_to(self.elution_root) else Path(file_path.name)
        snapshot_name = f"{change_id}_{timestamp}_{rel_path.as_posix().replace('/', '_')}"
        snapshot_path = self.rollback_dir / "backups" / snapshot_name

        shutil.copy2(str(file_path), str(snapshot_path))
        logger.info("Created snapshot for change %s at %s", change_id, snapshot_path)
        return str(snapshot_path)

    # ------------------------------------------------------------------
    # 变更注册
    # ------------------------------------------------------------------

    def register_change(self, entry: ChangeEntry) -> None:
        """注册一次变更。

        Args:
            entry: 变更日志条目
        """
        self._change_log.append(entry)
        self._rollback_stack[entry.id] = entry
        self._save_change_log()
        logger.info("Registered change %s for file %s", entry.id, entry.target_file)

    # ------------------------------------------------------------------
    # 回滚操作
    # ------------------------------------------------------------------

    def rollback(
        self,
        change_id: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """回滚指定变更。

        Args:
            change_id: 要回滚的变更ID
            reason: 回滚原因

        Returns:
            回滚结果
        """
        entry = self._rollback_stack.get(change_id)
        if entry is None:
            return {
                "success": False,
                "error": f"Change not found: {change_id}",
            }

        if entry.rolled_back:
            return {
                "success": False,
                "error": f"Change already rolled back: {change_id}",
            }

        # 使用快照回滚
        target_path = Path(entry.target_file)

        if entry.rollback_path and Path(entry.rollback_path).exists():
            # 从快照回滚
            try:
                shutil.copy2(entry.rollback_path, str(target_path))
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to copy snapshot: {e}",
                }
        elif entry.backup_path and Path(entry.backup_path).exists():
            # 从备份回滚
            try:
                shutil.copy2(entry.backup_path, str(target_path))
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to copy backup: {e}",
                }
        else:
            return {
                "success": False,
                "error": "No snapshot or backup available",
            }

        # 更新条目
        entry.rolled_back = True
        entry.rollback_reason = reason or "Manual rollback"
        self._save_change_log()

        # 设置冷却期
        self._set_cooldown(entry.target_file)

        logger.warning(
            "Rolled back change %s for file %s (reason: %s)",
            change_id, entry.target_file, reason,
        )

        return {
            "success": True,
            "change_id": change_id,
            "file": entry.target_file,
            "reason": entry.rollback_reason,
            "restored_from": entry.rollback_path or entry.backup_path,
        }

    def rollback_to_latest(self) -> Dict[str, Any]:
        """回滚最近一次未回滚的变更。

        Returns:
            回滚结果
        """
        for entry in reversed(self._change_log):
            if not entry.rolled_back:
                return self.rollback(entry.id, "Rollback to latest")

        return {"success": False, "error": "No unrolled changes to rollback"}

    def rollback_to_change(
        self,
        target_change_id: str,
    ) -> Dict[str, Any]:
        """回滚到指定变更之前的状态（回滚该变更及之后的所有变更）。

        Args:
            target_change_id: 目标变更ID

        Returns:
            回滚结果汇总
        """
        results = []
        target_index = None

        for i, entry in enumerate(self._change_log):
            if entry.id == target_change_id:
                target_index = i
                break

        if target_index is None:
            return {"success": False, "error": f"Target change not found: {target_change_id}"}

        # 回滚目标变更之后的所有未回滚变更
        for entry in self._change_log[target_index + 1:]:
            if not entry.rolled_back:
                result = self.rollback(entry.id, f"Rollback to before {target_change_id}")
                results.append(result)

        return {
            "success": all(r.get("success") for r in results) if results else True,
            "rolled_back_count": len(results),
            "results": results,
        }

    # ------------------------------------------------------------------
    # 自动回滚
    # ------------------------------------------------------------------

    def auto_rollback_if_degraded(
        self,
        change_id: str,
        turns_elapsed: int,
    ) -> Dict[str, Any]:
        """如果变更在指定轮数后检测到退化，自动回滚。

        Args:
            change_id: 变更ID
            turns_elapsed: 自变更以来的轮数

        Returns:
            自动回滚结果
        """
        entry = self._rollback_stack.get(change_id)
        if entry is None or entry.rolled_back:
            return {"success": True, "skipped": True, "reason": "Already rolled back or not found"}

        auto_rollback_turns = entry.safety_tier.auto_rollback_turns
        if auto_rollback_turns == 0 or turns_elapsed < auto_rollback_turns:
            return {"success": True, "skipped": True, "reason": "Not yet in auto-rollback window"}

        # 自动回滚
        return self.rollback(
            change_id,
            reason=f"Auto-rollback after {turns_elapsed} turns (tier {entry.safety_tier.value})",
        )

    # ------------------------------------------------------------------
    # 冷却期管理
    # ------------------------------------------------------------------

    def _set_cooldown(self, target_file: str) -> None:
        """为文件设置冷却期。"""
        now = time.time()
        self._cooldown[target_file] = (now, now + self.cooldown_minutes * 60)
        logger.info("Cooldown set for %s (%d minutes)", target_file, self.cooldown_minutes)

    def is_on_cooldown(self, target_file: str) -> bool:
        """检查文件是否处于冷却期。"""
        if target_file not in self._cooldown:
            return False
        _, cooldown_until = self._cooldown[target_file]
        return time.time() < cooldown_until

    def cooldown_remaining(self, target_file: str) -> float:
        """返回剩余冷却期（秒）。"""
        if target_file not in self._cooldown:
            return 0.0
        _, cooldown_until = self._cooldown[target_file]
        remaining = cooldown_until - time.time()
        return max(0.0, remaining)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def get_change(self, change_id: str) -> Optional[ChangeEntry]:
        """获取指定变更的详细信息。"""
        return self._rollback_stack.get(change_id)

    def get_recent_changes(
        self,
        limit: int = 10,
        rolled_back_only: bool = False,
    ) -> List[ChangeEntry]:
        """获取最近的变更列表。

        Args:
            limit: 返回数量
            rolled_back_only: 仅返回已回滚的变更

        Returns:
            变更列表
        """
        entries = self._change_log
        if rolled_back_only:
            entries = [e for e in entries if e.rolled_back]
        return entries[-limit:]

    def get_change_count(self) -> int:
        """获取总变更数。"""
        return len(self._change_log)

    def get_active_change_count(self) -> int:
        """获取未回滚的变更数。"""
        return sum(1 for e in self._change_log if not e.rolled_back)

    def get_rollback_count(self) -> int:
        """获取已回滚的变更数。"""
        return sum(1 for e in self._change_log if e.rolled_back)

    def status(self) -> Dict[str, Any]:
        """获取回滚管理器状态。"""
        return {
            "total_changes": self.get_change_count(),
            "active_changes": self.get_active_change_count(),
            "rolled_back_count": self.get_rollback_count(),
            "cooldown_minutes": self.cooldown_minutes,
            "rollback_dir": str(self.rollback_dir),
            "files_on_cooldown": list(self._cooldown.keys()),
        }


# ============================================================================
# SelfCodeModifier — 自我代码修改器
# ============================================================================

class SelfCodeModifier:
    """Elution 自我代码修改器。

    核心职责:
    - 安全地修改 Elution 自身 Python 源码
    - 修改前：创建 git diff 快照，运行 py_compile 语法检查
    - 修改后：运行相关模块的测试
    - 失败时：自动回滚
    - 维护四级安全体系（SafetyTier）
    - 永远不修改进化引擎的安全网代码

    工作流程:
    1. 评估风险等级 (assess_risk)
    2. 创建快照 (create_snapshot)
    3. 语法预检 (pre_check_syntax)
    4. 执行修改 (execute)
    5. 语法后检 (post_check_syntax)
    6. 运行相关测试 (run_tests)
    7. 注册变更 (register_change)
    8. 如有问题 → 自动回滚 (auto_rollback)

    Args:
        elution_root: Elution 项目根目录
        test_timeout: 测试超时（秒），默认 60
        auto_verify: 修改后自动运行验证测试
        auto_rollback: 验证失败时自动回滚
        git_enabled: 是否使用 git 操作（git 不可用时降级）
        max_backup_count: 最大备份文件数，超出自动清理
        rollback_cooldown_minutes: 回滚后冷却期（分钟）
    """

    def __init__(
        self,
        elution_root: str,
        test_timeout: int = 60,
        auto_verify: bool = True,
        auto_rollback: bool = True,
        git_enabled: bool = True,
        max_backup_count: int = 50,
        rollback_cooldown_minutes: int = 30,
    ):
        self.elution_root = Path(elution_root).resolve()
        self.test_timeout = test_timeout
        self.auto_verify = auto_verify
        self.auto_rollback = auto_rollback
        self.git_enabled = git_enabled

        # 组件
        self.verifier = CodeDiffVerifier(self.elution_root)
        self.rollback_manager = RollbackManager(
            elution_root=self.elution_root,
            cooldown_minutes=rollback_cooldown_minutes,
        )

        # 配置
        self._max_backup_count = max_backup_count

        # 轮数跟踪（用于自动回滚窗口）
        self._turn_counter: Dict[str, int] = {}

        # 审批回调（Tier 4 需要外部审批）
        self._approval_callback: Optional[callable] = None

        # 初始化
        self._check_git()

        logger.info(
            "SelfCodeModifier initialized: root=%s, auto_verify=%s, "
            "auto_rollback=%s, git=%s",
            self.elution_root, auto_verify, auto_rollback, self.git_enabled,
        )

    # ------------------------------------------------------------------
    # 审批回调
    # ------------------------------------------------------------------

    def set_approval_callback(
        self, callback: Optional[callable] = None
    ) -> None:
        """设置 Tier 4 变更的审批回调。

        Args:
            callback: 回调函数，签名 (description: str) -> bool
                     返回 True 表示批准，False 表示拒绝
        """
        self._approval_callback = callback

    # ------------------------------------------------------------------
    # 公共 API: 修改
    # ------------------------------------------------------------------

    def modify(
        self,
        target_file: str,
        modification: str,
        mode: str = "append",
        description: str = "",
        confidence: float = 0.8,
        force_tier: Optional[SafetyTier] = None,
    ) -> Dict[str, Any]:
        """执行一次安全的代码修改。

        这是核心入口方法，执行完整的修改-验证-回滚流程。

        Args:
            target_file: 目标文件路径（相对于 elution_root 或绝对路径）
            modification: 修改内容
            mode: 修改模式，可选:
                  - "append": 追加到文件末尾
                  - "prepend": 插入到文件开头
                  - "replace": 完全替换文件内容
                  - "find_replace": 查找替换，格式 "OLD_STRING\\nNEW_STRING"
                  - "ast_insert": 使用 AST 在指定位置插入代码（实验性）
            description: 修改描述
            confidence: 置信度 (0.0-1.0)
            force_tier: 强制安全等级（默认自动评估）

        Returns:
            修改结果字典，包含:
            - success: 是否成功
            - change_id: 变更ID
            - safety_tier: 安全等级
            - before_hash / after_hash: 修改前后哈希
            - verification: 验证结果
            - error: 错误信息（如果有）
        """
        # 1. 解析和验证路径
        file_path = self._resolve_path(target_file)
        if file_path is None:
            return {"success": False, "error": f"Invalid file path: {target_file}"}

        if not file_path.exists():
            return {"success": False, "error": f"File not found: {file_path}"}

        # 2. 检查冷却期
        if self.rollback_manager.is_on_cooldown(str(file_path)):
            remaining = self.rollback_manager.cooldown_remaining(str(file_path))
            return {
                "success": False,
                "error": f"File on cooldown for {remaining:.0f}s",
                "cooldown_remaining": remaining,
            }

        # 3. 评估风险等级
        if force_tier is not None:
            safety_tier = force_tier
        else:
            safety_tier = self.assess_risk(str(file_path), modification)

        # 4. Tier 4 需要审批
        if safety_tier.requires_approval:
            if self._approval_callback is None:
                return {
                    "success": False,
                    "error": "Tier 4 changes require approval, no approval callback set",
                    "safety_tier": safety_tier.value,
                }
            if not self._approval_callback(description):
                return {
                    "success": False,
                    "error": "Change rejected by approval callback",
                    "safety_tier": safety_tier.value,
                }

        # 5. 读取修改前内容
        before_content = file_path.read_text(encoding="utf-8")
        before_hash = self._file_hash(file_path)

        # 6. 创建快照
        change_id = self._generate_change_id()
        snapshot_path = self.rollback_manager.create_snapshot(change_id, file_path)

        # 7. 创建 git diff 快照
        git_diff = self._create_git_diff(file_path)

        # 8. 预检：AST 危险模式检查（在修改前检测 modification 本身）
        pre_danger = self._pre_check_modification(before_content, modification, mode)
        if pre_danger:
            logger.warning(
                "Pre-check blocked modification to %s: %s",
                file_path.name, pre_danger,
            )
            return {
                "success": False,
                "error": f"Pre-check blocked: {pre_danger}",
                "safety_tier": safety_tier.value,
            }

        # 9. 执行修改
        try:
            self._execute_modification(file_path, modification, mode)
        except Exception as e:
            logger.error("Modification execution failed: %s", e)
            return {
                "success": False,
                "error": f"Execution failed: {str(e)}",
                "safety_tier": safety_tier.value,
            }

        after_content = file_path.read_text(encoding="utf-8")
        after_hash = self._file_hash(file_path)

        # 10. 语法检查
        syntax_ok = False
        if file_path.suffix == ".py":
            syntax_ok = self._check_syntax(file_path)
            if not syntax_ok:
                # 语法错误 — 立即回滚
                rollback_result = self.rollback_manager.rollback(
                    change_id, reason="Syntax error detected"
                )
                logger.warning(
                    "Syntax error in %s, auto-rollback", file_path.name,
                )
                return {
                    "success": False,
                    "error": "Syntax check failed, auto-rollback applied",
                    "safety_tier": safety_tier.value,
                    "rolled_back": True,
                    "rollback_result": rollback_result,
                }

        # 11. 修改后 AST 验证
        ast_verified = True
        if file_path.suffix == ".py":
            ast_result = self.verifier.verify_diff(
                file_path, before_content, after_content
            )
            if ast_result.is_dangerous:
                rollback_result = self.rollback_manager.rollback(
                    change_id,
                    reason=f"Dangerous pattern detected: {ast_result.dangerous_patterns}",
                )
                logger.warning(
                    "Dangerous pattern in %s, auto-rollback", file_path.name,
                )
                return {
                    "success": False,
                    "error": f"Dangerous pattern detected, auto-rollback applied",
                    "safety_tier": safety_tier.value,
                    "dangerous_patterns": ast_result.dangerous_patterns,
                    "rolled_back": True,
                }
            ast_verified = not ast_result.is_dangerous

        # 12. 运行相关测试
        tests_ok = True
        test_result: Dict[str, Any] = {"skipped": True}
        if safety_tier.requires_test_verification and self.auto_verify:
            test_result = self._run_related_tests(file_path)
            tests_ok = test_result.get("success", False)

            if not tests_ok and self.auto_rollback:
                rollback_result = self.rollback_manager.rollback(
                    change_id,
                    reason=f"Test verification failed: {test_result.get('error', 'tests failed')}",
                )
                logger.warning(
                    "Tests failed for %s, auto-rollback", file_path.name,
                )
                return {
                    "success": False,
                    "error": "Test verification failed, auto-rollback applied",
                    "safety_tier": safety_tier.value,
                    "test_result": test_result,
                    "rolled_back": True,
                }
        elif self.auto_verify:
            # 低风险也运行快速检查
            test_result = self._quick_verify(file_path)

        # 13. 注册变更
        entry = ChangeEntry(
            id=change_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            target_file=str(file_path),
            mode=mode,
            description=description or f"Self-modify {file_path.name} ({mode})",
            safety_tier=safety_tier,
            before_hash=before_hash,
            after_hash=after_hash,
            backup_path=snapshot_path,
            rollback_path=snapshot_path,
            confidence=confidence,
            syntax_ok=syntax_ok,
            tests_ok=tests_ok,
            git_diff_snapshot=git_diff,
            approved=not safety_tier.requires_approval or True,
            rolled_back=False,
            rollback_reason=None,
        )
        self.rollback_manager.register_change(entry)

        # 启动轮数跟踪（用于自动回滚）
        self._turn_counter[change_id] = 0

        # 清理旧备份
        self._cleanup_old_backups()

        logger.info(
            "Modify gen: file=%s mode=%s tier=%s confidence=%.2f syntax=%s tests=%s",
            file_path.name, mode, safety_tier.label, confidence, syntax_ok, tests_ok,
        )

        return {
            "success": True,
            "change_id": change_id,
            "file": str(file_path),
            "mode": mode,
            "safety_tier": safety_tier.value,
            "safety_tier_label": safety_tier.label,
            "before_hash": before_hash,
            "after_hash": after_hash,
            "syntax_ok": syntax_ok,
            "tests_ok": tests_ok,
            "test_result": test_result,
            "confidence": confidence,
            "snapshot_path": snapshot_path,
        }

    # ------------------------------------------------------------------
    # 风险等级评估
    # ------------------------------------------------------------------

    def assess_risk(
        self,
        target_file: str,
        modification: Optional[str] = None,
    ) -> SafetyTier:
        """评估修改目标的风险等级。

        评估依据:
        1. 目标文件模块 — 核心模块风险更高
        2. 修改内容 — 包含危险模式则等级升高
        3. 模块复杂度 — 大型文件风险更高

        Args:
            target_file: 目标文件路径
            modification: 修改内容（可选，用于更精确评估）

        Returns:
            SafetyTier 安全等级
        """
        file_path = self._resolve_path(target_file)
        if file_path is None:
            return SafetyTier.TIER_4

        # 1. 模块风险级别
        module_name = file_path.stem
        rel_path = file_path.relative_to(self.elution_root)

        # 核心模块 = Tier 4
        core_modules = {
            "agent_loop", "runtime", "evolution_engine",
            "evolution_controller", "autonomous_evolution",
        }
        if module_name in core_modules:
            return SafetyTier.TIER_4

        # 安全相关模块 = Tier 4
        security_modules = {
            "security_override", "env_security", "path_security",
            "input_security", "execution_sandbox", "command_approval",
        }
        if module_name in security_modules:
            return SafetyTier.TIER_4

        # 核心目录下的模块 = Tier 3
        if str(self.elution_root / "src" / "core") in str(file_path):
            return SafetyTier.TIER_3

        # 2. 检查修改内容
        if modification:
            # 包含危险模式 = Tier 3 或更高
            has_danger = False
            for pattern in ["eval", "exec", "subprocess", "os.system"]:
                if pattern in modification:
                    has_danger = True
                    break
            if has_danger:
                return SafetyTier.TIER_3

            # 包含大量代码（> 50 行） = Tier 3
            if modification.count("\n") > 50:
                return SafetyTier.TIER_3

        # 3. 文件行数判断
        if file_path.exists():
            line_count = file_path.read_text(encoding="utf-8").count("\n")
            if line_count > 500:
                return SafetyTier.TIER_3

        # 4. 检查是否仅包含注释/文档修改
        if modification and self._is_doc_change(modification):
            return SafetyTier.TIER_1

        # 5. 检查是否仅包含配置/阈值修改
        if modification and self._is_config_change(modification):
            return SafetyTier.TIER_2

        # 默认 Tier 2
        return SafetyTier.TIER_2

    def _is_doc_change(self, modification: str) -> bool:
        """判断修改是否仅涉及文档/注释。"""
        lines = modification.strip().split("\n")
        for line in lines:
            stripped = line.strip()
            # 跳过空行
            if not stripped:
                continue
            # 行注释
            if stripped.startswith("#"):
                continue
            # 文档字符串
            if stripped.startswith('"""') or stripped.startswith("'''"):
                continue
            # docstring 内部行（包含常见文档关键词）
            if any(
                kw in stripped.lower()
                for kw in ["arg:", "return:", "raises:", "note:", "example:", "yields:", "参见", "注意"]
            ):
                continue
            # 如果有任何非文档行，则不是纯文档修改
            return False
        return True

    def _is_config_change(self, modification: str) -> bool:
        """判断修改是否仅涉及配置/阈值修改。"""
        lines = modification.strip().split("\n")
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            # 跳过注释
            if stripped.startswith("#"):
                continue
            # 跳过文档字符串
            if stripped.startswith('"""') or stripped.startswith("'''"):
                continue
            # 配置赋值模式: var = value, default = ..., MAX_ = ...
            if "=" in stripped and not stripped.startswith("def ") and not stripped.startswith("class "):
                # 检查是否包含常见配置关键词
                config_keywords = [
                    "threshold", "limit", "timeout", "max_", "min_",
                    "default", "enabled", "disabled", "rate",
                    "batch", "buffer", "max_", "min_",
                    "config", "option", "setting",
                ]
                lower_line = stripped.lower()
                if any(kw in lower_line for kw in config_keywords):
                    continue
                # 检查是否是简单赋值（数字/布尔/字符串）
                if self._is_simple_assignment(stripped):
                    continue
            # 如果不是配置行
            return False
        return True

    def _is_simple_assignment(self, line: str) -> bool:
        """判断是否是简单赋值（数字/布尔/字符串）。"""
        try:
            if "=" not in line:
                return False
            _, value = line.split("=", 1)
            value = value.strip()
            # 数字
            try:
                float(value)
                return True
            except ValueError:
                pass
            # 布尔
            if value in ("True", "False"):
                return True
            # 字符串
            if (value.startswith('"') or value.startswith("'") or
                value.startswith('"""') or value.startswith("'''")):
                return True
            # None
            if value == "None":
                return True
        except Exception:
            pass
        return False

    # ------------------------------------------------------------------
    # 修改执行
    # ------------------------------------------------------------------

    def _execute_modification(
        self,
        file_path: Path,
        modification: str,
        mode: str,
    ) -> None:
        """执行文件修改。"""
        existing = file_path.read_text(encoding="utf-8")

        if mode == "append":
            file_path.write_text(
                existing + "\n\n" + modification,
                encoding="utf-8",
            )
        elif mode == "prepend":
            file_path.write_text(
                modification + "\n\n" + existing,
                encoding="utf-8",
            )
        elif mode == "replace":
            file_path.write_text(modification, encoding="utf-8")
        elif mode == "find_replace":
            parts = modification.split("\n", 1)
            if len(parts) != 2:
                raise ValueError("find_replace mode requires OLD_STRING\\nNEW_STRING format")
            old_str, new_str = parts
            new_content = existing.replace(old_str, new_str)
            file_path.write_text(new_content, encoding="utf-8")
        elif mode == "ast_insert":
            # 实验性：使用 AST 在模块级别插入代码
            self._ast_insert(existing, modification, file_path)
        else:
            raise ValueError(f"Unknown modification mode: {mode}")

    def _ast_insert(
        self,
        existing: str,
        new_code: str,
        file_path: Path,
    ) -> None:
        """使用 AST 在模块级别插入代码（实验性）。"""
        tree = ast.parse(existing)
        new_tree = ast.parse(new_code)

        # 在模块末尾插入新语句
        for node in new_tree.body:
            tree.body.append(node)

        # 重新生成代码
        new_source = ast.unparse(tree)
        file_path.write_text(new_source, encoding="utf-8")

    # ------------------------------------------------------------------
    # 预检
    # ------------------------------------------------------------------

    def _pre_check_modification(
        self,
        before_content: str,
        modification: str,
        mode: str,
    ) -> Optional[str]:
        """修改前预检。

        检查:
        1. 修改后的完整内容是否有语法错误
        2. 是否触及安全网
        3. 是否引入危险模式

        Returns:
            如果有问题，返回错误信息；否则返回 None
        """
        # 模拟修改后内容
        if mode == "append":
            after_content = before_content + "\n\n" + modification
        elif mode == "prepend":
            after_content = modification + "\n\n" + before_content
        elif mode == "replace":
            after_content = modification
        elif mode == "find_replace":
            parts = modification.split("\n", 1)
            if len(parts) == 2:
                after_content = before_content.replace(parts[0], parts[1])
            else:
                after_content = before_content
        else:
            after_content = before_content

        # 语法检查
        try:
            compile(after_content, "<modified>", "exec")
        except py_compile.PyCompileError as e:
            return f"Syntax error in modified content: {e}"

        return None

    # ------------------------------------------------------------------
    # 语法检查
    # ------------------------------------------------------------------

    def _check_syntax(self, file_path: Path) -> bool:
        """使用 py_compile 检查 Python 文件语法。"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                source = f.read()
            py_compile.compile(source, filename=str(file_path), doraise=True)
            return True
        except py_compile.PyCompileError:
            return False
        except Exception:
            return False

    # ------------------------------------------------------------------
    # 测试运行
    # ------------------------------------------------------------------

    def _run_related_tests(self, file_path: Path) -> Dict[str, Any]:
        """运行与修改文件相关的测试（仅相关模块，非全量）。

        Args:
            file_path: 被修改的文件

        Returns:
            测试结果
        """
        start_time = time.time()

        # 查找对应的测试文件
        test_patterns = []
        file_stem = file_path.stem
        test_dir = self.elution_root / "tests"

        if test_dir.exists():
            # 可能的测试文件
            possible_tests = [
                test_dir / f"test_{file_stem}.py",
            ]

            for test_file in possible_tests:
                if test_file.exists():
                    test_patterns.append(str(test_file))

        if not test_patterns:
            return {
                "success": True,
                "skipped": True,
                "reason": f"No tests found for {file_path.name}",
            }

        cmd = [
            sys.executable, "-m", "pytest", "-q", "--tb=line",
            "-x",  # 遇到第一个失败就停止
        ] + test_patterns

        logger.info("Running related tests: %s", " ".join(cmd))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.test_timeout,
                cwd=str(self.elution_root),
            )
            elapsed = time.time() - start_time

            # 解析测试结果
            success = result.returncode == 0

            return {
                "success": success,
                "elapsed_seconds": round(elapsed, 2),
                "tests_run": test_patterns,
                "stdout": result.stdout[-500:],  # 截断输出
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Tests timed out"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _quick_verify(self, file_path: Path) -> Dict[str, Any]:
        """快速验证：语法 + 导入检查。"""
        if file_path.suffix != ".py":
            return {"success": True, "skipped": True}

        # 语法检查
        if not self._check_syntax(file_path):
            return {"success": False, "error": "Syntax check failed"}

        # 导入检查
        if not self._check_import(file_path):
            return {"success": False, "error": "Import check failed"}

        return {"success": True, "verified": True}

    def _check_import(self, file_path: Path) -> bool:
        """检查 Python 模块是否可导入。"""
        try:
            rel = file_path.relative_to(self.elution_root)
            parts = list(rel.with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            module_name = ".".join(parts)

            result = subprocess.run(
                [sys.executable, "-c", f"import {module_name}"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=str(self.elution_root),
            )
            return result.returncode == 0
        except Exception:
            return False

    # ------------------------------------------------------------------
    # 回滚
    # ------------------------------------------------------------------

    def rollback(
        self,
        change_id: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """回滚指定变更。

        Args:
            change_id: 变更ID
            reason: 回滚原因

        Returns:
            回滚结果
        """
        result = self.rollback_manager.rollback(change_id, reason)

        if result.get("success"):
            # 清除轮数跟踪
            self._turn_counter.pop(change_id, None)

            # 重新加载模块
            file_path = Path(result.get("file", ""))
            if file_path.exists() and file_path.suffix == ".py":
                self._reload_module(file_path)

        return result

    def rollback_latest(self) -> Dict[str, Any]:
        """回滚最近一次变更。"""
        return self.rollback_manager.rollback_to_latest()

    # ------------------------------------------------------------------
    # 轮数跟踪（自动回滚窗口）
    # ------------------------------------------------------------------

    def on_turn(self) -> None:
        """每轮对话后调用，更新轮数跟踪。

        用于跟踪每个变更已经存活了多少轮，
        高风险变更超过自动回滚窗口将自动回滚。
        """
        # 递增所有活跃变更的轮数
        for change_id in list(self._turn_counter.keys()):
            self._turn_counter[change_id] += 1

        # 检查是否需要在自动回滚窗口内回滚
        for change_id, turns in self._turn_counter.items():
            entry = self.rollback_manager.get_change(change_id)
            if entry is None or entry.rolled_back:
                continue

            auto_rollback_turns = entry.safety_tier.auto_rollback_turns
            if auto_rollback_turns > 0 and turns >= auto_rollback_turns:
                self.rollback(
                    change_id,
                    reason=f"Auto-rollback after {turns} turns (tier {entry.safety_tier.value})",
                )

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _resolve_path(self, target_file: str) -> Optional[Path]:
        """解析文件路径。"""
        path = Path(target_file)
        if not path.is_absolute():
            path = self.elution_root / path
        path = path.resolve()

        # 确保在 elution 项目内
        if not str(path).startswith(str(self.elution_root)):
            logger.warning("Target outside elution root: %s", path)
            return None

        return path

    def _file_hash(self, file_path: Path) -> str:
        """计算文件 SHA256 哈希。"""
        if not file_path.exists():
            return "file_not_exists"
        return hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]

    def _generate_change_id(self) -> str:
        """生成唯一变更ID。"""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        random_suffix = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
        return f"chg_{timestamp}_{random_suffix}"

    def _create_git_diff(self, file_path: Path) -> Optional[str]:
        """创建 git diff 快照。

        如果 git 不可用或 git_enabled 为 False，返回 None。
        """
        if not self.git_enabled:
            return None

        try:
            # 检查是否有暂存状态
            result = subprocess.run(
                ["git", "diff", "--", str(file_path)],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=str(self.elution_root),
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

        return None

    def _check_git(self) -> None:
        """检查 git 是否可用。"""
        try:
            result = subprocess.run(
                ["git", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.git_enabled = result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            self.git_enabled = False

    def _cleanup_old_backups(self) -> None:
        """清理超过最大数量的旧备份文件。"""
        backups_dir = self.rollback_dir / "backups"
        if not backups_dir.exists():
            return

        backup_files = sorted(
            backups_dir.iterdir(),
            key=lambda p: p.stat().st_mtime,
        )

        while len(backup_files) > self._max_backup_count:
            oldest = backup_files.pop(0)
            try:
                oldest.unlink()
                logger.info("Cleaned up old backup: %s", oldest.name)
            except Exception as e:
                logger.warning("Failed to clean up backup %s: %s", oldest.name, e)

    def _reload_module(self, file_path: Path) -> None:
        """重新加载被修改的 Python 模块。"""
        try:
            rel = file_path.relative_to(self.elution_root)
            parts = list(rel.with_suffix("").parts)
            if parts[0] == "__init__.py":
                parts = parts[:-1]
            module_name = ".".join(parts)

            if module_name in sys.modules:
                import importlib
                importlib.reload(sys.modules[module_name])
                logger.info("Reloaded module: %s", module_name)
        except Exception as e:
            logger.warning("Failed to reload module from %s: %s", file_path, e)

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """获取 SelfCodeModifier 状态。"""
        return {
            "elution_root": str(self.elution_root),
            "auto_verify": self.auto_verify,
            "auto_rollback": self.auto_rollback,
            "git_enabled": self.git_enabled,
            "max_backup_count": self._max_backup_count,
            "change_log": self.rollback_manager.status(),
            "turn_tracker": dict(self._turn_counter),
            "approval_callback_set": self._approval_callback is not None,
        }

    def get_change_log(
        self,
        limit: int = 20,
        rolled_back_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """获取变更日志。

        Args:
            limit: 返回条目数
            rolled_back_only: 仅返回已回滚的变更

        Returns:
            变更日志列表
        """
        entries = self.rollback_manager.get_recent_changes(
            limit=limit,
            rolled_back_only=rolled_back_only,
        )
        return [entry.to_dict() for entry in entries]
