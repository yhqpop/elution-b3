"""Elution 启动引导与环境验证测试 — Bootstrap & Environment Verification Tests.

测试覆盖:
- BootstrapConfig 默认值/自定义
- EnvironmentCheck Python版本/依赖/磁盘
- Bootstrap 目录创建、配置生成、初始化
- validate_config 合法/非法配置
- ensure_directories 幂等
- check_dependencies 满足/缺失
- generate_default_config 内容验证
- migrate_config 版本升级
- BootstrapError 异常
- bootstrap() 便捷函数
- strict mode vs lenient mode
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest
from src.deploy.bootstrap import (
    Bootstrap,
    BootstrapConfig,
    BootstrapError,
    EnvironmentCheck,
    bootstrap,
)


# ============================================================================
# BootstrapConfig 测试 (8 个)
# ============================================================================


class TestBootstrapConfig:
    """引导配置测试"""

    def test_default_values(self) -> None:
        config = BootstrapConfig()
        expected_home = str(Path.home() / ".elution")
        assert config.home_dir == expected_home
        assert config.strict_mode is False

    def test_default_subpaths(self) -> None:
        config = BootstrapConfig()
        assert config.log_dir == os.path.join(config.home_dir, "logs")
        assert config.data_dir == os.path.join(config.home_dir, "data")
        assert config.config_path == os.path.join(config.home_dir, "config.yaml")
        assert config.pid_file == os.path.join(config.home_dir, "elution.pid")
        assert config.health_file == os.path.join(config.home_dir, "health.json")

    def test_custom_home_dir(self) -> None:
        config = BootstrapConfig(home_dir="/tmp/test_elution")
        assert config.home_dir == "/tmp/test_elution"
        assert config.log_dir == "/tmp/test_elution/logs"
        assert config.data_dir == "/tmp/test_elution/data"

    def test_custom_log_dir(self) -> None:
        config = BootstrapConfig(
            home_dir="/tmp/test_elution",
            log_dir="/var/log/elution",
        )
        assert config.log_dir == "/var/log/elution"
        assert config.data_dir == "/tmp/test_elution/data"

    def test_strict_mode(self) -> None:
        config = BootstrapConfig(strict_mode=True)
        assert config.strict_mode is True

    def test_all_custom_paths(self) -> None:
        config = BootstrapConfig(
            home_dir="/opt/elution",
            log_dir="/var/log/elution",
            data_dir="/var/data/elution",
            config_path="/etc/elution/config.yaml",
            pid_file="/var/run/elution.pid",
            health_file="/var/run/elution/health.json",
        )
        assert config.config_path == "/etc/elution/config.yaml"
        assert config.pid_file == "/var/run/elution.pid"
        assert config.health_file == "/var/run/elution/health.json"

    def test_post_init_sets_defaults(self) -> None:
        """__post_init__ 自动设置子路径"""
        config = BootstrapConfig(home_dir="/tmp/x")
        assert config.log_dir is not None
        assert config.data_dir is not None
        assert config.config_path is not None


# ============================================================================
# EnvironmentCheck 测试 (12 个)
# ============================================================================


class TestEnvironmentCheck:
    """环境检查测试"""

    def test_default_lenient(self) -> None:
        check = EnvironmentCheck()
        assert check.strict is False

    def test_strict_mode(self) -> None:
        check = EnvironmentCheck(strict=True)
        assert check.strict is True

    def test_python_version_ok(self) -> None:
        check = EnvironmentCheck()
        result = check.check_python_version()
        # 当前环境应该是 Python 3.12+
        assert result is True

    def test_python_version_info(self) -> None:
        check = EnvironmentCheck()
        assert check.MIN_PYTHON_VERSION == (3, 12)

    def test_check_stdlib_package(self) -> None:
        check = EnvironmentCheck()
        assert check.check_package("json") is True

    def test_check_missing_package(self) -> None:
        check = EnvironmentCheck()
        result = check.check_package("this_package_does_not_exist_xyz")
        assert result is False
        assert "this_package_does_not_exist_xyz" in check.errors[0]

    def test_check_packages_all_ok(self) -> None:
        check = EnvironmentCheck()
        result = check.check_packages(["json", "os", "sys"])
        assert result is True

    def test_check_packages_some_missing(self) -> None:
        check = EnvironmentCheck()
        result = check.check_packages(
            ["json", "nonexistent_pkg_xyz_123"]
        )
        assert result is False

    def test_check_disk_space_ok(self) -> None:
        check = EnvironmentCheck()
        result = check.check_disk_space("/", min_free_mb=1.0)
        assert result is True

    def test_check_disk_space_strict(self) -> None:
        """严格模式下磁盘不足直接报错"""
        check = EnvironmentCheck(strict=True)
        # 设置一个不切实际的高阈值
        with pytest.raises(BootstrapError):
            check.check_disk_space("/", min_free_mb=1e10)

    def test_check_directory_writable_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            check = EnvironmentCheck()
            assert check.check_directory_writable(tmpdir) is True

    def test_check_directory_writable_new(self) -> None:
        """新目录的父目录可写应该返回 True"""
        with tempfile.TemporaryDirectory() as tmpdir:
            new_path = os.path.join(tmpdir, "new_subdir")
            check = EnvironmentCheck()
            assert check.check_directory_writable(new_path) is True

    def test_warnings_property(self) -> None:
        check = EnvironmentCheck()
        assert check.warnings == []

    def test_errors_property(self) -> None:
        check = EnvironmentCheck()
        assert check.errors == []
        check.check_package("does_not_exist_123")
        assert len(check.errors) >= 1

    def test_check_all(self) -> None:
        check = EnvironmentCheck()
        result = check.check_all()
        assert "python_version_ok" in result
        assert "packages_ok" in result
        assert "disk_space_ok" in result
        assert "python_version" in result
        assert "warnings" in result
        assert "errors" in result

    def test_check_all_with_extra_packages(self) -> None:
        check = EnvironmentCheck()
        result = check.check_all(extra_packages=["os", "sys"])
        assert result["packages_ok"] is True


# ============================================================================
# Bootstrap 测试 (15 个)
# ============================================================================


class TestBootstrap:
    """引导类测试"""

    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @pytest.fixture
    def config(self, temp_dir):
        return BootstrapConfig(home_dir=temp_dir)

    def test_default_config(self) -> None:
        bs = Bootstrap()
        assert bs.config is not None
        assert bs.is_initialized is False

    def test_initialize_creates_dirs(self, config) -> None:
        bs = Bootstrap(config)
        result = bs.initialize()
        assert Path(config.home_dir).exists()
        assert Path(config.log_dir).exists()
        assert Path(config.data_dir).exists()

    def test_initialize_generates_config(self, config) -> None:
        bs = Bootstrap(config)
        bs.initialize()
        assert Path(config.config_path).exists()
        content = Path(config.config_path).read_text()
        assert "version:" in content
        assert "logging:" in content

    def test_initialize_result(self, config) -> None:
        bs = Bootstrap(config)
        result = bs.initialize()
        assert result["status"] == "initialized"
        assert "home_dir" in result
        assert "config_path" in result
        assert "environment" in result

    def test_initialize_sets_flag(self, config) -> None:
        bs = Bootstrap(config)
        bs.initialize()
        assert bs.is_initialized is True

    def test_ensure_directories_idempotent(self, config) -> None:
        bs = Bootstrap(config)
        created_first = bs.ensure_directories()
        assert len(created_first) >= 1
        created_second = bs.ensure_directories()
        assert created_second == []

    def test_ensure_directories_created_list(self, config) -> None:
        bs = Bootstrap(config)
        created = bs.ensure_directories()
        assert config.home_dir in created or len(created) > 0

    def test_ensure_directories_path_is_file(self, config) -> None:
        """路径存在但不是目录应该报错"""
        # 先创建一个文件，然后让它作为 log_dir
        log_file = os.path.join(config.home_dir, "logs")
        os.makedirs(config.home_dir, exist_ok=True)
        Path(log_file).touch()  # 创建文件而不是目录
        config.log_dir = log_file
        bs = Bootstrap(config)
        with pytest.raises(BootstrapError):
            bs.ensure_directories()

    def test_validate_config_missing(self) -> None:
        bs = Bootstrap(BootstrapConfig(home_dir="/tmp/missing_xyz"))
        result = bs.validate_config("/nonexistent/config.yaml")
        assert result["valid"] is False
        assert len(result["errors"]) > 0

    def test_validate_config_valid(self, config) -> None:
        bs = Bootstrap(config)
        bs.generate_default_config()
        result = bs.validate_config()
        assert result["valid"] is True

    def test_validate_config_tab_indent(self, config) -> None:
        """Tab 缩进应该报错"""
        config_path = Path(config.config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("version:\t1\n\tlogging:\n\t\tlevel: INFO")
        bs = Bootstrap(config)
        result = bs.validate_config()
        assert result["valid"] is False
        assert any("Tab" in err or "tab" in err.lower() for err in result["errors"])

    def test_validate_config_missing_fields(self, config) -> None:
        """缺少必填字段应该报错"""
        config_path = Path(config.config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("some_other_key: value\n")
        bs = Bootstrap(config)
        result = bs.validate_config()
        assert result["valid"] is False
        assert any("version" in err for err in result["errors"])

    def test_check_dependencies(self, config) -> None:
        bs = Bootstrap(config)
        result = bs.check_dependencies()
        assert "packages" in result
        assert "all_ok" in result
        # stdlib 包应该都可用
        assert result["all_ok"] is True

    def test_check_dependencies_with_missing(self) -> None:
        bs = Bootstrap()
        result = bs.check_dependencies(["nonexistent_xyz_123"])
        assert result["all_ok"] is False
        assert "nonexistent_xyz_123" in result["packages"]
        assert result["packages"]["nonexistent_xyz_123"]["available"] is False

    def test_generate_default_config(self, config) -> None:
        bs = Bootstrap(config)
        path = bs.generate_default_config()
        assert Path(path).exists()
        content = Path(path).read_text()
        assert "version:" in content
        assert "logging:" in content
        assert "health_check:" in content

    def test_generate_default_config_content(self, config) -> None:
        bs = Bootstrap(config)
        bs.generate_default_config()
        content = Path(config.config_path).read_text()
        assert "level: INFO" in content
        assert "max_file_size_mb: 100" in content


# ============================================================================
# migrate_config 测试 (6 个)
# ============================================================================


class TestMigrateConfig:
    """配置迁移测试"""

    @pytest.fixture
    def config(self, tmp_path):
        return BootstrapConfig(home_dir=str(tmp_path))

    def test_no_config_no_migrate(self, config) -> None:
        bs = Bootstrap(config)
        result = bs.migrate_config()
        assert result["migrated"] is False

    def test_old_config_no_version(self, config) -> None:
        """无版本信息的配置文件应该迁移到最新版本"""
        config_path = Path(config.config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("some_key: value\n")
        bs = Bootstrap(config)
        result = bs.migrate_config()
        assert result["migrated"] is True
        assert result["from_version"] == 0
        assert result["to_version"] == Bootstrap.CONFIG_VERSION

    def test_current_version_no_change(self, config) -> None:
        """当前版本不需要迁移"""
        bs = Bootstrap(config)
        bs.generate_default_config()
        result = bs.migrate_config()
        assert result["migrated"] is False

    def test_upgrade_version(self, config) -> None:
        """旧版本应该升级"""
        config_path = Path(config.config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        # 假设 CONFIG_VERSION 是 1，写入版本 0
        config_path.write_text("version: 0\n")
        bs = Bootstrap(config)
        result = bs.migrate_config()
        assert result["migrated"] is True

    def test_extract_version(self, config) -> None:
        bs = Bootstrap(config)
        assert bs._extract_version("version: 5") == 5
        assert bs._extract_version("version : 3") == 3
        assert bs._extract_version("no_version_here") is None

    def test_upgrade_preserves_other_lines(self, config) -> None:
        """升级应该保留非版本行"""
        config_path = Path(config.config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("version: 0\ncustom_key: custom_value\n")
        bs = Bootstrap(config)
        bs.migrate_config()
        new_content = config_path.read_text()
        assert "custom_key: custom_value" in new_content


# ============================================================================
# BootstrapError 测试 (3 个)
# ============================================================================


class TestBootstrapError:
    """引导异常测试"""

    def test_basic_error(self) -> None:
        err = BootstrapError("test error")
        assert str(err) == "test error"
        assert err.details == {}

    def test_error_with_details(self) -> None:
        details = {"key": "value", "code": 42}
        err = BootstrapError("test", details=details)
        assert err.details == details

    def test_error_inheritance(self) -> None:
        err = BootstrapError("test")
        assert isinstance(err, Exception)


# ============================================================================
# bootstrap() 便捷函数测试 (5 个)
# ============================================================================


class TestBootstrapFunction:
    """便捷入口函数测试"""

    def test_default_bootstrap(self) -> None:
        bs = bootstrap()
        assert bs.is_initialized is True
        assert Path(bs.config.home_dir).exists()

    def test_custom_home(self, tmp_path) -> None:
        bs = bootstrap(home_dir=str(tmp_path))
        assert bs.config.home_dir == str(tmp_path)
        assert Path(tmp_path).exists()

    def test_strict_bootstrap(self, tmp_path) -> None:
        bs = bootstrap(home_dir=str(tmp_path), strict=True)
        assert bs.config.strict_mode is True

    def test_bootstrap_returns_instance(self) -> None:
        bs = bootstrap()
        assert isinstance(bs, Bootstrap)

    def test_bootstrap_kwargs(self, tmp_path) -> None:
        custom_log = str(tmp_path / "custom_logs")
        bs = bootstrap(home_dir=str(tmp_path), log_dir=custom_log)
        assert bs.config.log_dir == custom_log


# ============================================================================
# 严格模式 vs 宽容模式测试 (4 个)
# ============================================================================


class TestStrictMode:
    """严格模式测试"""

    def test_strict_raises_on_env_error(self) -> None:
        """严格模式下环境错误应该抛出异常"""
        check = EnvironmentCheck(strict=True)
        with pytest.raises(BootstrapError):
            check.check_disk_space("/", min_free_mb=1e10)

    def test_lenient_returns_false(self) -> None:
        """宽容模式下环境错误应该返回 False"""
        check = EnvironmentCheck(strict=False)
        result = check.check_disk_space("/", min_free_mb=1e10)
        assert result is False

    def test_strict_missing_package(self) -> None:
        check = EnvironmentCheck(strict=True)
        with pytest.raises(BootstrapError):
            check.check_package("does_not_exist_xyz_123")

    def test_lenient_missing_package(self) -> None:
        check = EnvironmentCheck(strict=False)
        result = check.check_package("does_not_exist_xyz_123")
        assert result is False
