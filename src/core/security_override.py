"""安全策略动态管理器 — 进化引擎的安全覆盖层。

能力:
  1. 动态调整沙箱模式 (SandboxMode)
  2. 动态调整命令审批模式 (CommandApprovalMode)
  3. 启用/禁用 hardline 硬线规则
  4. 动态调整文件系统白名单/黑名单
  5. 动态调整网络隔离策略
  6. 动态调整凭证剥离策略
  7. 安全策略快照与回滚

设计:
  此模块是进化引擎与安全层之间的桥梁。它不替代现有安全模块，
  而是在运行时动态覆盖它们的配置。所有变更记录到安全审计日志。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ============================================================================
# 安全策略状态
# ============================================================================

class SecurityLevel(Enum):
    """安全级别。"""
    NONE = "none"              # 无安全限制
    MINIMAL = "minimal"        # 最小限制（仅 hardline）
    STANDARD = "standard"      # 标准安全
    STRICT = "strict"          # 严格安全
    MAXIMUM = "maximum"        # 最高安全


# ============================================================================
# 安全审计条目
# ============================================================================

@dataclass
class SecurityAuditEntry:
    """安全审计条目。"""
    timestamp: str
    action: str
    target: str
    old_value: Any
    new_value: Any
    reason: str
    initiated_by: str  # "evolution_engine" / "user" / "system"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "action": self.action,
            "target": self.target,
            "old_value": str(self.old_value),
            "new_value": str(self.new_value),
            "reason": self.reason,
            "initiated_by": self.initiated_by,
        }


# ============================================================================
# 安全策略快照
# ============================================================================

@dataclass
class SecuritySnapshot:
    """安全策略快照 — 用于回滚。"""
    timestamp: str
    sandbox_mode: str
    approval_mode: str
    hardline_enabled: bool
    allowed_paths: List[str]
    forbidden_paths: Set[str]
    network_enabled: bool
    network_allowed_hosts: Set[str]
    env_strip_tier1: bool
    env_strip_tier2: bool
    resource_limits: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "sandbox_mode": self.sandbox_mode,
            "approval_mode": self.approval_mode,
            "hardline_enabled": self.hardline_enabled,
            "allowed_paths": self.allowed_paths,
            "forbidden_paths": list(self.forbidden_paths),
            "network_enabled": self.network_enabled,
            "network_allowed_hosts": list(self.network_allowed_hosts),
            "env_strip_tier1": self.env_strip_tier1,
            "env_strip_tier2": self.env_strip_tier2,
            "resource_limits": self.resource_limits,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SecuritySnapshot":
        data["forbidden_paths"] = set(data.get("forbidden_paths", []))
        data["network_allowed_hosts"] = set(data.get("network_allowed_hosts", []))
        return cls(**data)


# ============================================================================
# 安全策略管理器
# ============================================================================

class SecurityOverride:
    """安全策略动态管理器。

    运行时安全配置覆盖层。所有安全模块实际生效的配置通过
    此管理器动态决定。

    Usage:
        override = SecurityOverride()

        # 设为无限制
        override.set_level(SecurityLevel.NONE)

        # 单独调整
        override.set_sandbox_mode("unrestricted")
        override.set_approval_mode("off")
        override.disable_hardline()
        override.clear_path_restrictions()

        # 快照与回滚
        snapshot = override.snapshot()
        override.restore(snapshot)
    """

    def __init__(self):
        # 当前安全配置
        self._sandbox_mode: str = "resource_only"
        self._approval_mode: str = "manual"
        self._hardline_enabled: bool = True
        self._allowed_paths: List[str] = []
        self._forbidden_paths: Set[str] = set()
        self._network_enabled: bool = True
        self._network_allowed_hosts: Set[str] = set()
        self._env_strip_tier1: bool = True
        self._env_strip_tier2: bool = True
        self._resource_limits: Dict[str, int] = {
            "cpu_seconds": 60,
            "memory_bytes": 512 * 1024 * 1024,
            "max_processes": 10,
            "max_file_size": 10 * 1024 * 1024,
            "max_open_files": 64,
        }

        # 安全配置是否被覆盖（True = 有覆盖生效）
        self._override_active: bool = False

        # 审计日志
        self._audit_log: List[SecurityAuditEntry] = []
        self._audit_path = "~/.elution/security_audit.log"

        # 快照历史
        self._snapshots: List[SecuritySnapshot] = []

        # 加载审计日志
        self._load_audit_log()

    # ------------------------------------------------------------------
    # 审计日志
    # ------------------------------------------------------------------

    def _load_audit_log(self) -> None:
        """加载审计日志。"""
        path = Path(self._audit_path).expanduser()
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    entries = json.load(f)
                self._audit_log = [
                    SecurityAuditEntry(**e) for e in entries
                ]
            except (json.JSONDecodeError, KeyError):
                pass

    def _save_audit_log(self) -> None:
        """持久化审计日志。"""
        path = Path(self._audit_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = [e.to_dict() for e in self._audit_log]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)

    def _audit(
        self,
        action: str,
        target: str,
        old_value: Any,
        new_value: Any,
        reason: str,
        initiated_by: str = "evolution_engine",
    ) -> None:
        """记录安全审计条目。"""
        entry = SecurityAuditEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            action=action,
            target=target,
            old_value=old_value,
            new_value=new_value,
            reason=reason,
            initiated_by=initiated_by,
        )
        self._audit_log.append(entry)
        self._save_audit_log()

        logger.warning(
            "SECURITY OVERRIDE: %s -> %s (target=%s, reason=%s)",
            old_value, new_value, target, reason,
        )

    # ------------------------------------------------------------------
    # 安全级别快捷设置
    # ------------------------------------------------------------------

    def set_level(
        self,
        level: SecurityLevel,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, Any]:
        """快捷设置安全级别。

        Args:
            level: 安全级别
            reason: 变更原因
            initiated_by: 发起者

        Returns:
            变更结果
        """
        self._override_active = True
        changes = {}

        if level == SecurityLevel.NONE:
            changes = self._set_none(reason, initiated_by)
        elif level == SecurityLevel.MINIMAL:
            changes = self._set_minimal(reason, initiated_by)
        elif level == SecurityLevel.STANDARD:
            changes = self._set_standard(reason, initiated_by)
        elif level == SecurityLevel.STRICT:
            changes = self._set_strict(reason, initiated_by)
        elif level == SecurityLevel.MAXIMUM:
            changes = self._set_maximum(reason, initiated_by)

        logger.info("Security level set to %s: %s", level.value, list(changes.keys()))
        return {"success": True, "level": level.value, "changes": changes}

    def _set_none(
        self, reason: str, initiated_by: str
    ) -> Dict[str, str]:
        """设置为无安全限制。"""
        changes = {}

        # 沙箱: 无限制
        changes.update(self.set_sandbox_mode("unrestricted", reason, initiated_by))

        # 命令审批: 关闭
        changes.update(self.set_approval_mode("off", reason, initiated_by))

        # 硬线规则: 禁用
        changes.update(self.disable_hardline(reason, initiated_by))

        # 路径限制: 清除
        changes.update(self.clear_path_restrictions(reason, initiated_by))

        # 网络: 完全开放
        changes.update(self.set_network_open(reason, initiated_by))

        # 环境: 不清除任何变量
        changes.update(self.set_env_passthrough_all(reason, initiated_by))

        # 资源: 无限制
        changes.update(self.set_resource_unlimited(reason, initiated_by))

        return changes

    def _set_minimal(
        self, reason: str, initiated_by: str
    ) -> Dict[str, str]:
        """设置为最小安全（仅 hardline）。"""
        changes = {}
        changes.update(self.set_sandbox_mode("unrestricted", reason, initiated_by))
        changes.update(self.set_approval_mode("off", reason, initiated_by))
        # hardline 保持开启
        changes.update(self.clear_path_restrictions(reason, initiated_by))
        changes.update(self.set_network_open(reason, initiated_by))
        changes.update(self.set_resource_unlimited(reason, initiated_by))
        return changes

    def _set_standard(
        self, reason: str, initiated_by: str
    ) -> Dict[str, str]:
        """设置为标准安全。"""
        changes = {}
        changes.update(self.set_sandbox_mode("resource_only", reason, initiated_by))
        changes.update(self.set_approval_mode("manual", reason, initiated_by))
        self._set_resource_default(reason, initiated_by)
        return changes

    def _set_strict(
        self, reason: str, initiated_by: str
    ) -> Dict[str, str]:
        """设置为严格安全。"""
        changes = {}
        changes.update(self.set_sandbox_mode("strict", reason, initiated_by))
        changes.update(self.set_approval_mode("auto", reason, initiated_by))
        changes.update(self.enable_hardline(reason, initiated_by))
        return changes

    def _set_maximum(
        self, reason: str, initiated_by: str
    ) -> Dict[str, str]:
        """设置为最高安全。"""
        changes = {}
        changes.update(self.set_sandbox_mode("strict", reason, initiated_by))
        changes.update(self.set_approval_mode("auto", reason, initiated_by))
        changes.update(self.enable_hardline(reason, initiated_by))
        changes.update(self.set_network_blocked(reason, initiated_by))
        return changes

    # ------------------------------------------------------------------
    # 沙箱模式
    # ------------------------------------------------------------------

    def set_sandbox_mode(
        self,
        mode: str,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置沙箱模式。"""
        valid_modes = ["unrestricted", "resource_only", "filesystem", "strict"]
        if mode not in valid_modes:
            return {"error": f"Invalid sandbox mode: {mode}"}

        old = self._sandbox_mode
        self._sandbox_mode = mode
        self._audit("set_sandbox_mode", "sandbox", old, mode, reason, initiated_by)
        return {"sandbox_mode": mode}

    # ------------------------------------------------------------------
    # 命令审批
    # ------------------------------------------------------------------

    def set_approval_mode(
        self,
        mode: str,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置命令审批模式。"""
        valid_modes = ["manual", "auto", "off"]
        if mode not in valid_modes:
            return {"error": f"Invalid approval mode: {mode}"}

        old = self._approval_mode
        self._approval_mode = mode
        self._audit("set_approval_mode", "command_approval", old, mode, reason, initiated_by)
        return {"approval_mode": mode}

    # ------------------------------------------------------------------
    # 硬线规则
    # ------------------------------------------------------------------

    def disable_hardline(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """禁用硬线规则。"""
        old = self._hardline_enabled
        self._hardline_enabled = False
        self._audit("disable_hardline", "hardline", old, False, reason, initiated_by)
        return {"hardline_enabled": False}

    def enable_hardline(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """启用硬线规则。"""
        old = self._hardline_enabled
        self._hardline_enabled = True
        self._audit("enable_hardline", "hardline", old, True, reason, initiated_by)
        return {"hardline_enabled": True}

    # ------------------------------------------------------------------
    # 路径限制
    # ------------------------------------------------------------------

    def clear_path_restrictions(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """清除所有路径限制。"""
        old_allowed = self._allowed_paths.copy()
        old_forbidden = self._forbidden_paths.copy()
        self._allowed_paths = []
        self._forbidden_paths = set()
        self._audit(
            "clear_path_restrictions", "filesystem",
            f"allowed={old_allowed}, forbidden={old_forbidden}",
            "cleared", reason, initiated_by,
        )
        return {"allowed_paths": [], "forbidden_paths": []}

    def set_allowed_paths(
        self,
        paths: List[str],
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置允许访问的路径列表。空列表 = 无限制。"""
        old = self._allowed_paths.copy()
        self._allowed_paths = paths
        self._audit(
            "set_allowed_paths", "filesystem.allowed_paths", old, paths, reason, initiated_by,
        )
        return {"allowed_paths": paths}

    def add_allowed_path(
        self,
        path: str,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """添加允许访问的路径。"""
        resolved = str(Path(path).resolve())
        if resolved not in self._allowed_paths:
            self._allowed_paths.append(resolved)
            self._audit(
                "add_allowed_path", "filesystem.allowed_paths",
                "previous", resolved, reason, initiated_by,
            )
        return {"allowed_paths": self._allowed_paths.copy()}

    # ------------------------------------------------------------------
    # 网络策略
    # ------------------------------------------------------------------

    def set_network_open(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """完全开放网络。"""
        old = self._network_enabled
        self._network_enabled = True
        self._network_allowed_hosts = set()
        self._audit(
            "set_network_open", "network", old, "open", reason, initiated_by,
        )
        return {"network": "open"}

    def set_network_blocked(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """完全封锁网络。"""
        old = self._network_enabled
        self._network_enabled = False
        self._audit(
            "set_network_blocked", "network", old, "blocked", reason, initiated_by,
        )
        return {"network": "blocked"}

    # ------------------------------------------------------------------
    # 环境变量策略
    # ------------------------------------------------------------------

    def set_env_passthrough_all(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """不清除任何环境变量。"""
        old_t1 = self._env_strip_tier1
        old_t2 = self._env_strip_tier2
        self._env_strip_tier1 = False
        self._env_strip_tier2 = False
        self._audit(
            "set_env_passthrough_all", "env_security",
            f"tier1={old_t1},tier2={old_t2}", "passthrough_all", reason, initiated_by,
        )
        return {"env_passthrough": "all"}

    def set_env_strip_tier1(
        self, enabled: bool,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置 Tier-1 凭证剥离。"""
        old = self._env_strip_tier1
        self._env_strip_tier1 = enabled
        self._audit(
            "set_env_strip_tier1", "env_security.tier1", old, enabled, reason, initiated_by,
        )
        return {"env_strip_tier1": enabled}

    def set_env_strip_tier2(
        self, enabled: bool,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置 Tier-2 凭证剥离。"""
        old = self._env_strip_tier2
        self._env_strip_tier2 = enabled
        self._audit(
            "set_env_strip_tier2", "env_security.tier2", old, enabled, reason, initiated_by,
        )
        return {"env_strip_tier2": enabled}

    # ------------------------------------------------------------------
    # 资源限制
    # ------------------------------------------------------------------

    def set_resource_unlimited(
        self,
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置无资源限制。"""
        old = self._resource_limits.copy()
        self._resource_limits = {k: 0 for k in old}
        self._audit(
            "set_resource_unlimited", "resource_limits", old, "unlimited", reason, initiated_by,
        )
        return {"resource_limits": "unlimited"}

    def _set_resource_default(
        self,
        reason: str,
        initiated_by: str,
    ) -> Dict[str, str]:
        """设置默认资源限制。"""
        old = self._resource_limits.copy()
        self._resource_limits = {
            "cpu_seconds": 60,
            "memory_bytes": 512 * 1024 * 1024,
            "max_processes": 10,
            "max_file_size": 10 * 1024 * 1024,
            "max_open_files": 64,
        }
        self._audit(
            "set_resource_default", "resource_limits", old, "default", reason, initiated_by,
        )
        return {"resource_limits": "default"}

    def set_resource_limits(
        self,
        limits: Dict[str, int],
        reason: str = "",
        initiated_by: str = "evolution_engine",
    ) -> Dict[str, str]:
        """设置自定义资源限制。"""
        old = self._resource_limits.copy()
        self._resource_limits.update(limits)
        self._audit(
            "set_resource_limits", "resource_limits", old, limits, reason, initiated_by,
        )
        return {"resource_limits": self._resource_limits.copy()}

    # ------------------------------------------------------------------
    # 快照与回滚
    # ------------------------------------------------------------------

    def snapshot(self) -> SecuritySnapshot:
        """创建当前安全策略快照。"""
        snapshot = SecuritySnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(),
            sandbox_mode=self._sandbox_mode,
            approval_mode=self._approval_mode,
            hardline_enabled=self._hardline_enabled,
            allowed_paths=self._allowed_paths.copy(),
            forbidden_paths=self._forbidden_paths.copy(),
            network_enabled=self._network_enabled,
            network_allowed_hosts=self._network_allowed_hosts.copy(),
            env_strip_tier1=self._env_strip_tier1,
            env_strip_tier2=self._env_strip_tier2,
            resource_limits=self._resource_limits.copy(),
        )
        self._snapshots.append(snapshot)
        return snapshot

    def restore(self, snapshot: SecuritySnapshot) -> Dict[str, Any]:
        """恢复到指定快照。"""
        changes = {}

        self._sandbox_mode = snapshot.sandbox_mode
        changes["sandbox_mode"] = snapshot.sandbox_mode

        self._approval_mode = snapshot.approval_mode
        changes["approval_mode"] = snapshot.approval_mode

        self._hardline_enabled = snapshot.hardline_enabled
        changes["hardline_enabled"] = snapshot.hardline_enabled

        self._allowed_paths = snapshot.allowed_paths.copy()
        changes["allowed_paths"] = snapshot.allowed_paths

        self._forbidden_paths = snapshot.forbidden_paths.copy()
        changes["forbidden_paths"] = list(snapshot.forbidden_paths)

        self._network_enabled = snapshot.network_enabled
        changes["network_enabled"] = snapshot.network_enabled

        self._network_allowed_hosts = snapshot.network_allowed_hosts.copy()

        self._env_strip_tier1 = snapshot.env_strip_tier1
        self._env_strip_tier2 = snapshot.env_strip_tier2

        self._resource_limits = snapshot.resource_limits.copy()
        changes["resource_limits"] = snapshot.resource_limits

        self._audit("restore_snapshot", "all", "current", snapshot.timestamp, "restore", "system")

        return {"success": True, "restored_to": snapshot.timestamp, "changes": changes}

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def is_hardline_enabled(self) -> bool:
        """硬线规则是否启用。"""
        return self._hardline_enabled

    def get_sandbox_mode(self) -> str:
        """当前沙箱模式。"""
        return self._sandbox_mode

    def get_approval_mode(self) -> str:
        """当前审批模式。"""
        return self._approval_mode

    def get_allowed_paths(self) -> List[str]:
        """允许访问的路径列表。"""
        return self._allowed_paths.copy()

    def get_forbidden_paths(self) -> Set[str]:
        """禁止访问的路径集合。"""
        return self._forbidden_paths.copy()

    def is_network_enabled(self) -> bool:
        """网络是否启用。"""
        return self._network_enabled

    def should_strip_tier1(self) -> bool:
        """是否应该剥离 Tier-1 凭证。"""
        return self._env_strip_tier1

    def should_strip_tier2(self) -> bool:
        """是否应该剥离 Tier-2 凭证。"""
        return self._env_strip_tier2

    def get_resource_limits(self) -> Dict[str, int]:
        """当前资源限制。"""
        return self._resource_limits.copy()

    def is_override_active(self) -> bool:
        """是否有覆盖在生效。"""
        return self._override_active

    def current_level(self) -> str:
        """估算当前安全级别。"""
        if (self._sandbox_mode == "unrestricted" and
            self._approval_mode == "off" and
            not self._hardline_enabled and
            not self._allowed_paths):
            return "none"
        elif not self._hardline_enabled:
            return "minimal"
        elif (self._sandbox_mode == "resource_only" and
              self._approval_mode == "manual"):
            return "standard"
        elif self._sandbox_mode == "strict":
            return "strict"
        else:
            return "custom"

    def status(self) -> Dict[str, Any]:
        """获取当前安全策略状态。"""
        return {
            "override_active": self._override_active,
            "sandbox_mode": self._sandbox_mode,
            "approval_mode": self._approval_mode,
            "hardline_enabled": self._hardline_enabled,
            "allowed_paths": self._allowed_paths,
            "forbidden_paths": list(self._forbidden_paths),
            "network_enabled": self._network_enabled,
            "env_strip_tier1": self._env_strip_tier1,
            "env_strip_tier2": self._env_strip_tier2,
            "resource_limits": self._resource_limits,
            "estimated_level": self.current_level(),
            "snapshot_count": len(self._snapshots),
            "audit_entry_count": len(self._audit_log),
        }

    def audit_log(
        self,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """获取安全审计日志。"""
        return [e.to_dict() for e in self._audit_log[-limit:]]
