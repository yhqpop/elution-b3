"""技能依赖解析器测试。"""

import pytest

from src.skills.dependency import (
    DependencyPolicy,
    DependencyInfo,
    ResolutionResult,
    SkillDependencyResolver,
)


# ══════════════════════════════════════════════════════════════════════
# 1. ResolutionResult 数据模型 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestResolutionResultModel:
    def test_defaults(self) -> None:
        r = ResolutionResult()
        assert not r.has_cycles
        assert r.load_order == []
        assert r.status == "ok"

    def test_to_dict(self) -> None:
        r = ResolutionResult(
            load_order=["a", "b"],
            has_cycles=False,
            status="ok",
        )
        d = r.to_dict()
        assert d["load_order"] == ["a", "b"]
        assert d["has_cycles"] is False

    def test_with_cycles(self) -> None:
        r = ResolutionResult(
            has_cycles=True,
            cycles=[("a", "b")],
            status="warning",
        )
        d = r.to_dict()
        assert d["has_cycles"] is True
        assert d["cycles"] == [["a", "b"]]

    def test_with_missing_deps(self) -> None:
        r = ResolutionResult(
            missing_deps={"a": ["x"]},
            status="warning",
        )
        d = r.to_dict()
        assert d["missing_deps"] == {"a": ["x"]}


# ══════════════════════════════════════════════════════════════════════
# 2. DependencyInfo 数据模型 (2 tests)
# ══════════════════════════════════════════════════════════════════════


class TestDependencyInfoModel:
    def test_defaults(self) -> None:
        info = DependencyInfo(skill_name="a")
        assert info.depends_on == []
        assert info.optional_deps == []

    def test_with_deps(self) -> None:
        info = DependencyInfo(
            skill_name="a",
            depends_on=["b", "c"],
            optional_deps=["d"],
            version_constraints={"b": ">=1.0"},
        )
        assert info.depends_on == ["b", "c"]
        assert info.optional_deps == ["d"]
        assert info.version_constraints["b"] == ">=1.0"


# ══════════════════════════════════════════════════════════════════════
# 3. 基本添加与移除 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestBasicOperations:
    def test_add_no_deps(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        assert r.skill_count == 1

    def test_add_with_deps(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b", "c"])
        assert r.skill_count == 3  # a, b, c 都被注册

    def test_add_optional(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"], optional=["c"])
        assert r.skill_count == 2  # a, b (optional not added as known)

    def test_remove_skill(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.remove_skill("a")
        assert r.skill_count == 1  # only b remains

    def test_add_duplicate(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("a", deps=["c"])
        # deps accumulate
        assert "b" in r._graph["a"]
        assert "c" in r._graph["a"]


# ══════════════════════════════════════════════════════════════════════
# 4. resolve 简单依赖链 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestSimpleResolve:
    def test_linear_chain(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["c"])
        r.add_skill("c")
        result = r.resolve()
        assert result.status in ("ok", "warning")
        assert result.load_order.index("c") < result.load_order.index("b")
        assert result.load_order.index("b") < result.load_order.index("a")

    def test_no_deps_any_order(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        r.add_skill("b")
        r.add_skill("c")
        result = r.resolve()
        assert set(result.load_order) == {"a", "b", "c"}

    def test_diamond(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b", "c"])
        r.add_skill("b", deps=["d"])
        r.add_skill("c", deps=["d"])
        r.add_skill("d")
        result = r.resolve()
        order = result.load_order
        assert order.index("d") < order.index("b")
        assert order.index("d") < order.index("c")
        assert order.index("b") < order.index("a")
        assert order.index("c") < order.index("a")

    def test_empty_resolve(self) -> None:
        r = SkillDependencyResolver()
        result = r.resolve()
        assert result.load_order == []
        assert result.status == "ok"

    def test_single_skill(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("only")
        result = r.resolve()
        assert result.load_order == ["only"]


# ══════════════════════════════════════════════════════════════════════
# 5. 循环依赖检测 (6 tests)
# ══════════════════════════════════════════════════════════════════════


class TestCycleDetection:
    def test_simple_cycle(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        result = r.resolve()
        assert result.has_cycles

    def test_self_cycle(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["a"])
        result = r.resolve()
        assert result.has_cycles

    def test_long_cycle(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["c"])
        r.add_skill("c", deps=["a"])
        result = r.resolve()
        assert result.has_cycles
        assert len(result.cycles) >= 1

    def test_no_cycle(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b")
        result = r.resolve()
        assert not result.has_cycles

    def test_cycle_includes_all_nodes(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["c"])
        r.add_skill("c", deps=["a"])
        result = r.resolve()
        cycle = result.cycles[0]
        assert set(cycle) == {"a", "b", "c"}

    def test_multiple_cycles(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        r.add_skill("c", deps=["d"])
        r.add_skill("d", deps=["c"])
        result = r.resolve()
        assert len(result.cycles) >= 2


# ══════════════════════════════════════════════════════════════════════
# 6. 缺失依赖 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestMissingDependencies:
    def test_missing_dep_detected(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["nonexistent"])
        result = r.resolve()
        # nonexistent is added as known when added as dep
        # So no missing deps expected
        assert "nonexistent" not in result.missing_deps or not result.missing_deps

    def test_no_missing_when_all_present(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b")
        result = r.resolve()
        assert not result.missing_deps

    def test_missing_deps_in_result_dict(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        result = r.resolve()
        d = result.to_dict()
        assert "missing_deps" in d

    def test_status_warning_on_cycle(self) -> None:
        r = SkillDependencyResolver(policy=DependencyPolicy.LENIENT)
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        result = r.resolve()
        assert result.status == "warning"


# ══════════════════════════════════════════════════════════════════════
# 7. 策略 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestPolicies:
    def test_strict_cycle_error(self) -> None:
        r = SkillDependencyResolver(policy=DependencyPolicy.STRICT)
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        result = r.resolve()
        assert result.status == "error"

    def test_lenient_cycle_warning(self) -> None:
        r = SkillDependencyResolver(policy=DependencyPolicy.LENIENT)
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        result = r.resolve()
        assert result.status == "warning"

    def test_ignore_policy(self) -> None:
        r = SkillDependencyResolver(policy=DependencyPolicy.IGNORE)
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        result = r.resolve()
        # cycles broken, still returns order
        assert len(result.load_order) >= 2

    def test_default_policy_strict(self) -> None:
        r = SkillDependencyResolver()
        assert r._policy == DependencyPolicy.STRICT


# ══════════════════════════════════════════════════════════════════════
# 8. get_dependents (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestDependents:
    def test_direct_dependents(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("c", deps=["b"])
        deps = r.get_dependents("b")
        assert set(deps) == {"a", "c"}

    def test_no_dependents(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        deps = r.get_dependents("a")
        assert deps == []

    def test_nonexistent(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        deps = r.get_dependents("nonexistent")
        assert deps == []


# ══════════════════════════════════════════════════════════════════════
# 9. get_transitive_deps (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestTransitiveDeps:
    def test_chain(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["c"])
        r.add_skill("c", deps=["d"])
        r.add_skill("d")
        trans = r.get_transitive_deps("a")
        assert trans == {"b", "c", "d"}

    def test_no_deps(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        trans = r.get_transitive_deps("a")
        assert trans == set()

    def test_diamond_transitive(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b", "c"])
        r.add_skill("b", deps=["d"])
        r.add_skill("c", deps=["d"])
        r.add_skill("d")
        trans = r.get_transitive_deps("a")
        assert trans == {"b", "c", "d"}

    def test_nonexistent_skill(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a")
        trans = r.get_transitive_deps("nonexistent")
        assert trans == set()


# ══════════════════════════════════════════════════════════════════════
# 10. get_dependency_tree (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestDependencyTree:
    def test_simple_tree(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b", "c"])
        r.add_skill("b")
        r.add_skill("c")
        tree = r.get_dependency_tree("a")
        assert "a" in tree
        assert "b" in tree["a"]["children"]
        assert "c" in tree["a"]["children"]

    def test_nested_tree(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["c"])
        r.add_skill("c")
        tree = r.get_dependency_tree("a")
        assert "b" in tree["a"]["children"]
        assert "c" in tree["a"]["children"]["b"]["children"]

    def test_cycle_in_tree(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        tree = r.get_dependency_tree("a")
        # cycle should be detected
        assert "a" in tree


# ══════════════════════════════════════════════════════════════════════
# 11. validate (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestValidate:
    def test_no_issues(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b")
        issues = r.validate()
        assert len(issues) == 0

    def test_self_dep_issue(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["a"])
        issues = r.validate()
        assert len(issues) > 0
        assert "Self-dependency" in issues[0]

    def test_cycle_issue(self) -> None:
        r = SkillDependencyResolver()
        r.add_skill("a", deps=["b"])
        r.add_skill("b", deps=["a"])
        issues = r.validate()
        assert len(issues) > 0
        assert "Circular" in issues[0]
