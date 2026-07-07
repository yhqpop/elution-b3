"""Elution 启动引导与环境验证 — Bootstrap & Environment Verification.

参考 Hermes hermes setup 模式,提供:
1. 目录结构初始化
2. 环境验证 (Python 版本、依赖包、磁盘空间)
3. 配置文件生成与版本迁移
4. 幂等启动 (重复运行无副作用)

架构:
- BootstrapConfig: 引导配置数据类
- EnvironmentCheck: 环境检查工具
- Bootstrap: 引导主类
- BootstrapError: 自定义异常
- bootstrap(): 便捷入口函数
"""

from __future__ import annotations

import json
import os
import re
import sys
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional


# ============================================================================
# 自定义异常
# ============================================================================


class BootstrapError(Exception):
    """启动引导异常.

    用于报告引导过程中的错误,支持严格模式下的异常传播.
    """

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        """初始化引导异常.

        Args:
            message: 错误消息
            details: 额外详情信息
        """
        self.details = details or {}
        super().__init__(message)


# ============================================================================
# 引导配置
# ============================================================================


@dataclass
class BootstrapConfig:
    """引导配置数据类.

    Attributes:
        home_dir: Elution 主目录 (默认 ~/.elution/)
        log_dir: 日志目录 (默认 {home_dir}/logs/)
        data_dir: 数据目录 (默认 {home_dir}/data/)
        config_path: 配置文件路径 (默认 {home_dir}/config.yaml)
        pid_file: PID 文件路径 (默认 {home_dir}/elution.pid)
        health_file: 健康报告文件路径 (默认 {home_dir}/health.json)
        strict_mode: 严格模式,环境问题直接报错 (默认 False)
    """

    home_dir: str = field(default_factory=lambda: str(Path.home() / ".elution"))
    log_dir: Optional[str] = None
    data_dir: Optional[str] = None
    config_path: Optional[str] = None
    pid_file: Optional[str] = None
    health_file: Optional[str] = None
    strict_mode: bool = False

    def __post_init__(self) -> None:
        """初始化后处理: 设置默认子路径."""
        home = Path(self.home_dir)
        if self.log_dir is None:
            self.log_dir = str(home / "logs")
        if self.data_dir is None:
            self.data_dir = str(home / "data")
        if self.config_path is None:
            self.config_path = str(home / "config.yaml")
        if self.pid_file is None:
            self.pid_file = str(home / "elution.pid")
        if self.health_file is None:
            self.health_file = str(home / "health.json")


# ============================================================================
# 环境检查
# ============================================================================


class EnvironmentCheck:
    """环境检查工具.

    检查 Python 版本、依赖包、磁盘空间、目录权限等.
    """

    # 最低支持的 Python 版本
    MIN_PYTHON_VERSION: ClassVar[tuple[int, int]] = (3, 12)

    # 核心依赖包 (仅 stdlib 模块,不检查)
    REQUIRED_PACKAGES: ClassVar[List[str]] = [
        "json",
        "logging",
        "pathlib",
        "asyncio",
        "socket",
        "shutil",
        "threading",
        "concurrent.futures",
    ]

    def __init__(self, strict: bool = False) -> None:
        """初始化环境检查.

        Args:
            strict: 严格模式,检查失败直接报错
        """
        self.strict = strict
        self._warnings: List[str] = []
        self._errors: List[str] = []

    def check_python_version(self) -> bool:
        """检查 Python 版本是否满足要求.

        Returns:
            是否满足最低版本要求
        """
        version = sys.version_info
        if version.major < self.MIN_PYTHON_VERSION[0] or \
           (version.major == self.MIN_PYTHON_VERSION[0] and
            version.minor < self.MIN_PYTHON_VERSION[1]):
            msg = (f"Python 版本过低: 当前 {version.major}.{version.minor}, "
                   f"最低要求 {self.MIN_PYTHON_VERSION[0]}.{self.MIN_PYTHON_VERSION[1]}")
            self._errors.append(msg)
            if self.strict:
                raise BootstrapError(msg)
            return False
        return True

    def check_package(self, package: str) -> bool:
        """检查单个模块/包是否可用.

        Args:
            package: 模块/包名称

        Returns:
            包是否可用
        """
        try:
            __import__(package)
            return True
        except ImportError:
            msg = f"缺少依赖包: {package}"
            self._errors.append(msg)
            if self.strict:
                raise BootstrapError(msg)
            return False

    def check_packages(self, packages: Optional[List[str]] = None) -> bool:
        """检查所有依赖包.

        Args:
            packages: 要检查的包列表 (默认使用 REQUIRED_PACKAGES)

        Returns:
            是否所有包都可用
        """
        if packages is None:
            packages = self.REQUIRED_PACKAGES

        all_ok = True
        for package in packages:
            if not self.check_package(package):
                all_ok = False
        return all_ok

    def check_disk_space(self, path: str = "/", min_free_mb: float = 10.0) -> bool:
        """检查磁盘空间.

        Args:
            path: 检查路径
            min_free_mb: 最小剩余空间 (MB, 默认 10MB)

        Returns:
            是否满足最小空间要求
        """
        try:
            usage = shutil.disk_usage(path)
            free_mb = usage.free / (1024 ** 2)
            if free_mb < min_free_mb:
                msg = (f"磁盘空间不足: 剩余 {free_mb:.1f}MB, "
                       f"最低需要 {min_free_mb:.1f}MB (路径: {path})")
                self._errors.append(msg)
                if self.strict:
                    raise BootstrapError(msg)
                return False
            return True
        except OSError as e:
            msg = f"磁盘空间检查失败: {e}"
            self._warnings.append(msg)
            return False

    def check_directory_writable(self, path: str) -> bool:
        """检查目录是否可写.

        Args:
            path: 目录路径

        Returns:
            目录是否可写
        """
        p = Path(path)
        if p.exists():
            if not os.access(path, os.W_OK):
                msg = f"目录不可写: {path}"
                self._errors.append(msg)
                if self.strict:
                    raise BootstrapError(msg)
                return False
            return True
        else:
            # 目录不存在,检查父目录是否可写
            parent = p.parent
            if parent.exists() and not os.access(str(parent), os.W_OK):
                msg = f"父目录不可写,无法创建: {path}"
                self._errors.append(msg)
                if self.strict:
                    raise BootstrapError(msg)
                return False
            return True

    def check_all(self, extra_packages: Optional[List[str]] = None) -> Dict[str, Any]:
        """执行所有环境检查.

        Args:
            extra_packages: 额外检查的包列表

        Returns:
            检查结果字典
        """
        python_ok = self.check_python_version()
        packages_ok = self.check_packages(extra_packages)
        disk_ok = self.check_disk_space()

        return {
            "python_version_ok": python_ok,
            "packages_ok": packages_ok,
            "disk_space_ok": disk_ok,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "warnings": list(self._warnings),
            "errors": list(self._errors),
        }

    @property
    def warnings(self) -> List[str]:
        """获取所有警告."""
        return list(self._warnings)

    @property
    def errors(self) -> List[str]:
        """获取所有错误."""
        return list(self._errors)


# ============================================================================
# 引导主类
# ============================================================================


class Bootstrap:
    """启动引导类.

    负责目录结构创建、环境验证、配置加载等引导操作.
    所有操作都是幂等的,重复执行无副作用.

    使用示例:
        config = BootstrapConfig(home_dir="/tmp/test_elution")
        bootstrap = Bootstrap(config)
        bootstrap.initialize()
    """

    # 配置版本
    CONFIG_VERSION: ClassVar[int] = 1

    def __init__(self, config: Optional[BootstrapConfig] = None) -> None:
        """初始化引导器.

        Args:
            config: 引导配置 (默认使用 BootstrapConfig 默认值)
        """
        self.config = config or BootstrapConfig()
        self.env_check = EnvironmentCheck(strict=self.config.strict_mode)
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        """是否已初始化."""
        return self._initialized

    def initialize(self) -> Dict[str, Any]:
        """执行完整初始化流程.

        步骤:
        1. 验证环境
        2. 创建目录结构
        3. 加载或生成配置文件
        4. 执行配置版本迁移

        Returns:
            初始化结果摘要
        """
        # 1. 验证环境
        env_result = self.env_check.check_all()

        # 严格模式下,环境错误直接抛出
        if self.config.strict_mode and env_result["errors"]:
            raise BootstrapError(
                f"环境验证失败: {'; '.join(env_result['errors'])}",
                details=env_result,
            )

        # 2. 创建目录结构
        self.ensure_directories()

        # 3. 加载或生成配置文件
        if not Path(self.config.config_path).exists():
            self.generate_default_config()

        # 4. 执行配置版本迁移
        self.migrate_config()

        self._initialized = True

        return {
            "status": "initialized",
            "home_dir": self.config.home_dir,
            "config_path": self.config.config_path,
            "environment": env_result,
        }

    def validate_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """验证配置文件语法和必填字段.

        Args:
            config_path: 配置文件路径 (默认使用配置中的路径)

        Returns:
            验证结果,包含有效性和错误列表
        """
        path = Path(config_path or self.config.config_path)
        result: Dict[str, Any] = {"valid": True, "errors": [], "warnings": []}

        if not path.exists():
            result["valid"] = False
            result["errors"].append(f"配置文件不存在: {path}")
            return result

        try:
            content = path.read_text(encoding="utf-8")
        except OSError as e:
            result["valid"] = False
            result["errors"].append(f"无法读取配置文件: {e}")
            return result

        # 简单 YAML 验证: 检查基本语法
        # 由于不使用外部 YAML 库,只做基本检查
        errors = self._validate_yaml_syntax(content)
        result["errors"].extend(errors)

        # 检查必填字段
        required_fields = ["version", "logging"]
        for req_field in required_fields:
            if not self._yaml_has_key(content, req_field):
                result["errors"].append(f"缺少必填字段: {req_field}")

        result["valid"] = len(result["errors"]) == 0
        return result

    def _validate_yaml_syntax(self, content: str) -> List[str]:
        """简单 YAML 语法验证.

        Args:
            content: YAML 文件内容

        Returns:
            错误列表
        """
        errors: List[str] = []

        # 检查 Tab 缩进 (YAML 不允许 Tab)
        for i, line in enumerate(content.splitlines(), 1):
            if "\t" in line:
                errors.append(f"第 {i} 行: YAML 不允许使用 Tab 缩进")

        # 检查行尾是否有冒号 (key 定义)
        for i, line in enumerate(content.splitlines(), 1):
            stripped = line.rstrip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("-"):
                # 检查是否包含 : 作为 key-value 分隔
                if ":" not in stripped and not stripped.startswith("!"):
                    # 可能是注释或文档内容,跳过
                    pass

        return errors

    def _yaml_has_key(self, content: str, key: str) -> bool:
        """检查 YAML 内容是否包含指定顶级 key.

        Args:
            content: YAML 文件内容
            key: 键名

        Returns:
            是否包含该 key
        """
        pattern = re.compile(rf"^{re.escape(key)}\s*:", re.MULTILINE)
        return bool(pattern.search(content))

    def ensure_directories(self) -> List[str]:
        """创建所需目录.

        幂等操作: 目录已存在则跳过.

        Returns:
            创建的目录列表
        """
        created: List[str] = []
        dirs_to_create = [
            self.config.home_dir,
            self.config.log_dir,
            self.config.data_dir,
        ]

        for dir_path in dirs_to_create:
            p = Path(dir_path)
            if not p.exists():
                p.mkdir(parents=True, exist_ok=True)
                created.append(dir_path)
            elif not p.is_dir():
                raise BootstrapError(f"路径存在但不是目录: {dir_path}")

        return created

    def check_dependencies(self, packages: Optional[List[str]] = None) -> Dict[str, Any]:
        """检查依赖包版本.

        Args:
            packages: 要检查的包列表

        Returns:
            检查结果,包含每个包的状态
        """
        if packages is None:
            packages = self.env_check.REQUIRED_PACKAGES

        result: Dict[str, Any] = {"packages": {}, "all_ok": True}

        for package in packages:
            try:
                mod = __import__(package)
                version = getattr(mod, "__version__", "built-in")
                result["packages"][package] = {
                    "available": True,
                    "version": str(version),
                }
            except ImportError:
                result["packages"][package] = {
                    "available": False,
                    "version": None,
                }
                result["all_ok"] = False

        return result

    def generate_default_config(self) -> str:
        """生成默认配置文件.

        Returns:
            配置文件路径
        """
        config_content = self._default_config_template()
        config_path = Path(self.config.config_path)

        # 确保目录存在
        config_path.parent.mkdir(parents=True, exist_ok=True)

        config_path.write_text(config_content, encoding="utf-8")
        return str(config_path)

    def _default_config_template(self) -> str:
        """生成默认配置模板内容.

        Returns:
            YAML 格式的配置内容
        """
        return f"""# Elution 配置文件
# 版本: {self.CONFIG_VERSION}

version: {self.CONFIG_VERSION}

# 日志配置
logging:
  level: INFO
  log_dir: {self.config.log_dir}
  max_file_size_mb: 100
  backup_count: 5
  format: json
  enable_console: true
  enable_file: true

# 健康检查配置
health_check:
  enabled: true
  interval_seconds: 60
  disk_warning_threshold: 0.8
  disk_critical_threshold: 0.95
  memory_warning_threshold: 0.85
  memory_critical_threshold: 0.95

# 数据配置
data:
  data_dir: {self.config.data_dir}
  pid_file: {self.config.pid_file}
  health_file: {self.config.health_file}

# 启动配置
bootstrap:
  strict_mode: {str(self.config.strict_mode).lower()}
"""

    def migrate_config(self) -> Dict[str, Any]:
        """配置版本迁移.

        检查当前配置版本,如果需要则自动升级.
        目前只支持版本 1.

        Returns:
            迁移结果
        """
        result: Dict[str, Any] = {
            "migrated": False,
            "from_version": None,
            "to_version": None,
        }

        config_path = Path(self.config.config_path)
        if not config_path.exists():
            return result

        try:
            content = config_path.read_text(encoding="utf-8")
        except OSError:
            return result

        # 提取当前版本
        current_version = self._extract_version(content)
        result["from_version"] = current_version

        if current_version is None:
            # 无版本信息,写入默认配置
            config_path.write_text(self._default_config_template(), encoding="utf-8")
            result["from_version"] = 0
            result["to_version"] = self.CONFIG_VERSION
            result["migrated"] = True
        elif current_version < self.CONFIG_VERSION:
            # 需要升级
            new_content = self._upgrade_config(content, current_version)
            config_path.write_text(new_content, encoding="utf-8")
            result["to_version"] = self.CONFIG_VERSION
            result["migrated"] = True

        return result

    def _extract_version(self, content: str) -> Optional[int]:
        """从配置内容中提取版本.

        Args:
            content: 配置内容

        Returns:
            版本号或 None
        """
        match = re.search(r"^version\s*:\s*(\d+)", content, re.MULTILINE)
        if match:
            return int(match.group(1))
        return None

    def _upgrade_config(self, content: str, from_version: int) -> str:
        """升级配置文件.

        Args:
            content: 当前配置内容
            from_version: 当前版本

        Returns:
            升级后的配置内容
        """
        # 保留用户自定义内容,更新版本号和新增字段
        lines = content.splitlines()
        new_lines: List[str] = []

        for line in lines:
            # 更新版本行
            if re.match(r"^version\s*:", line):
                new_lines.append(f"version: {self.CONFIG_VERSION}")
            else:
                new_lines.append(line)

        # 如果缺少新字段,添加到末尾
        new_content = "\n".join(new_lines)

        if from_version < 1:
            # v0 -> v1: 添加所有字段
            if not self._yaml_has_key(new_content, "logging"):
                new_content += self._default_config_template()

        return new_content


# ============================================================================
# 便捷入口函数
# ============================================================================


def bootstrap(home_dir: Optional[str] = None,
              strict: bool = False,
              **kwargs: Any) -> Bootstrap:
    """便捷引导函数.

    一键完成环境验证、目录创建、配置生成.

    Args:
        home_dir: Elution 主目录 (默认 ~/.elution/)
        strict: 严格模式 (默认 False)
        **kwargs: 传递给 BootstrapConfig 的其他参数

    Returns:
        已初始化的 Bootstrap 实例

    使用示例:
        # 标准模式
        bs = bootstrap()

        # 自定义目录
        bs = bootstrap(home_dir="/opt/elution")

        # 严格模式
        bs = bootstrap(strict=True)
    """
    config_kwargs: Dict[str, Any] = {
        "strict_mode": strict,
    }
    if home_dir is not None:
        config_kwargs["home_dir"] = home_dir
    config_kwargs.update(kwargs)

    config = BootstrapConfig(**config_kwargs)
    bs = Bootstrap(config)
    bs.initialize()
    return bs
