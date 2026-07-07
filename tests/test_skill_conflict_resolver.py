"""技能冲突解决器测试。"""

from src.skills.conflict_resolver import (
    ConflictPolicy,
    ConflictReason,
    ConflictReport,
    ConflictResolver,
    ConflictResult,
    ConflictSeverity,
    ConflictType,
)
from src.skills.skill import Skill, parse_skill_md
from src.skills.registry import SkillRegistry


# ══════════════════════════════════════════════════════════════════════


def _make_skill(name: str, triggers=None, category: str = "", metadata=None, instructions=None) -> Skill:
    triggers = triggers or []
    metadata = metadata or {}
    if instructions is None:
        instructions = f"# {name}\n\nInstructions for {name}"
    return Skill(
        name=name,
        description=f"{name} description",
        category=category,
        triggers=triggers,
        instructions=instructions,
        metadata=metadata,
    )


# ══════════════════════════════════════════════════════════════════════
# 1. ConflictReport 数据模型 (6 tests)
# ══════════════════════════════════════════════════════════════════════


class TestConflictReportModel:
    def test_create_report(self) -> None:
        report = ConflictReport(
            type=ConflictType.OVERLAPPING_TRIGGERS,
            severity=ConflictSeverity.WARNING,
            skills=["a", "b"],
            details={"trigger": "deploy"},
        )
        assert report.type == ConflictType.OVERLAPPING_TRIGGERS
        assert report.severity == ConflictSeverity.WARNING

    def test_report_to_dict(self) -> None:
        report = ConflictReport(
            type=ConflictType.TRIGGER_OVERLAP,
            severity=ConflictSeverity.HIGH,
            skills=["x", "y"],
            details={"overlap": ["deploy"]},
        )
        d = report.to_dict()
        assert d["skills"] == ["x", "y"]
        assert d["severity"] == "high"

    def test_report_str(self) -> None:
        report = ConflictReport(
            type=ConflictType.OVERLAPPING_TRIGGERS,
            severity=ConflictSeverity.WARNING,
            skills=["a", "b"],
        )
        s = str(report)
        assert "a" in s and "b" in s

    def test_report_default_severity(self) -> None:
        report = ConflictReport(
            type=ConflictType.UNKNOWN,
            severity=ConflictSeverity.INFO,
            skills=["a"],
        )
        assert report.severity == ConflictSeverity.INFO

    def test_report_empty_details(self) -> None:
        report = ConflictReport(
            type=ConflictType.OVERLAPPING_TRIGGERS,
            severity=ConflictSeverity.INFO,
            skills=["a", "b"],
        )
        assert report.details == {}

    def test_report_all_fields(self) -> None:
        report = ConflictReport(
            type=ConflictType.TRIGGER_OVERLAP,
            severity=ConflictSeverity.HIGH,
            skills=["a", "b"],
            details={"reason": "test"},
        )
        assert report.type == ConflictType.TRIGGER_OVERLAP
        assert report.severity == ConflictSeverity.HIGH
        assert report.skills == ["a", "b"]
        assert report.details == {"reason": "test"}


# ══════════════════════════════════════════════════════════════════════
# 2. ConflictResult 数据模型 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestConflictResultModel:
    def test_no_conflict(self) -> None:
        r = ConflictResult(
            has_conflict=False,
            selected="a",
            reason=ConflictReason.NO_CONFLICT,
        )
        assert not r.has_conflict
        assert r.selected == "a"

    def test_with_conflict(self) -> None:
        r = ConflictResult(
            has_conflict=True,
            selected="a",
            reason=ConflictReason.HIGHEST_PRIORITY,
            rejected=["b"],
            report=ConflictReport(
                type=ConflictType.OVERLAPPING_TRIGGERS,
                severity=ConflictSeverity.WARNING,
                skills=["a", "b"],
            ),
        )
        assert r.has_conflict
        assert "b" in r.rejected

    def test_result_to_dict(self) -> None:
        r = ConflictResult(
            has_conflict=False,
            selected="a",
            reason=ConflictReason.NO_CONFLICT,
        )
        d = r.to_dict()
        assert d["has_conflict"] is False
        assert d["selected"] == "a"

    def test_result_str(self) -> None:
        r = ConflictResult(
            has_conflict=True,
            selected="winner",
            reason=ConflictReason.HIGHEST_PRIORITY,
            rejected=["loser"],
        )
        s = str(r)
        assert "winner" in s


# ══════════════════════════════════════════════════════════════════════
# 3. detect_conflicts 触发词重叠 (8 tests)
# ══════════════════════════════════════════════════════════════════════


class TestDetectTriggerOverlap:
    def test_no_overlap(self) -> None:
        skills = [_make_skill("a", ["deploy"]), _make_skill("b", ["test"])]
        reports = ConflictResolver.detect_conflicts(skills)
        assert len(reports) == 0

    def test_overlap_detected(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        reports = ConflictResolver.detect_conflicts(skills)
        overlap = [r for r in reports if r.type == ConflictType.TRIGGER_OVERLAP]
        assert len(overlap) == 1
        assert "a" in overlap[0].skills and "b" in overlap[0].skills

    def test_no_triggers_no_conflict(self) -> None:
        skills = [_make_skill("a"), _make_skill("b")]
        reports = ConflictResolver.detect_conflicts(skills)
        assert len(reports) == 0

    def test_three_way_overlap(self) -> None:
        skills = [
            _make_skill("a", ["build"]),
            _make_skill("b", ["build"]),
            _make_skill("c", ["build"]),
        ]
        reports = ConflictResolver.detect_conflicts(skills)
        overlap = [r for r in reports if r.type == ConflictType.TRIGGER_OVERLAP]
        assert len(overlap) >= 2  # (a,b), (a,c), (b,c)

    def test_partial_overlap_only(self) -> None:
        skills = [
            _make_skill("a", ["build", "test"]),
            _make_skill("b", ["deploy", "test"]),
        ]
        reports = ConflictResolver.detect_conflicts(skills)
        overlap = [r for r in reports if r.type == ConflictType.TRIGGER_OVERLAP]
        assert len(overlap) == 1
        assert "test" in str(overlap[0].details)

    def test_empty_skills_list(self) -> None:
        reports = ConflictResolver.detect_conflicts([])
        assert len(reports) == 0

    def test_single_skill_no_conflict(self) -> None:
        reports = ConflictResolver.detect_conflicts([_make_skill("a", ["deploy"])])
        assert len(reports) == 0

    def test_overlap_details_correct(self) -> None:
        skills = [
            _make_skill("a", ["deploy", "release"]),
            _make_skill("b", ["deploy"]),
        ]
        reports = ConflictResolver.detect_conflicts(skills)
        overlap = [r for r in reports if r.type == ConflictType.TRIGGER_OVERLAP]
        assert "deploy" in str(overlap[0].details)


# ══════════════════════════════════════════════════════════════════════
# 4. resolve_conflict 策略 (10 tests)
# ══════════════════════════════════════════════════════════════════════


class TestResolveConflictPolicies:
    def test_first_wins(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.FIRST)
        assert r.selected == "a"
        assert r.has_conflict

    def test_last_wins(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.LAST)
        assert r.selected == "b"

    def test_highest_priority(self) -> None:
        skills = [
            _make_skill("a", ["deploy"], metadata={"priority": 5}),
            _make_skill("b", ["deploy"], metadata={"priority": 8}),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.HIGHEST_PRIORITY)
        assert r.selected == "b"

    def test_highest_priority_all_same(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.HIGHEST_PRIORITY)
        assert r.selected == "a"  # default: first

    def test_lowest_priority(self) -> None:
        skills = [
            _make_skill("a", ["deploy"], metadata={"priority": 8}),
            _make_skill("b", ["deploy"], metadata={"priority": 3}),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.LOWEST_PRIORITY)
        assert r.selected == "b"

    def test_no_conflict(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["test"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.FIRST)
        assert not r.has_conflict
        assert r.reason == ConflictReason.NO_CONFLICT

    def test_empty_skills(self) -> None:
        r = ConflictResolver.resolve_conflict([], ConflictPolicy.FIRST)
        assert r.selected is None

    def test_single_skill(self) -> None:
        skills = [_make_skill("only", ["deploy"])]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.FIRST)
        assert r.selected == "only"
        assert not r.has_conflict

    def test_conflict_has_rejected(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.FIRST)
        assert "b" in r.rejected

    def test_conflict_has_report(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.FIRST)
        assert r.report is not None
        assert r.report.severity == ConflictSeverity.WARNING


# ══════════════════════════════════════════════════════════════════════
# 5. resolve_all_conflicts (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestResolveAllConflicts:
    def test_no_conflicts(self) -> None:
        skills = [_make_skill("a", ["x"]), _make_skill("b", ["y"])]
        results = ConflictResolver.resolve_all_conflicts(skills, ConflictPolicy.FIRST)
        assert len(results) == 0

    def test_one_conflict(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        results = ConflictResolver.resolve_all_conflicts(skills, ConflictPolicy.FIRST)
        assert len(results) == 1
        assert results[0].selected == "a"

    def test_multiple_conflicts(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
            _make_skill("c", ["test"]),
            _make_skill("d", ["test"]),
        ]
        results = ConflictResolver.resolve_all_conflicts(skills, ConflictPolicy.FIRST)
        assert len(results) == 2

    def test_returns_winning_skills(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        results = ConflictResolver.resolve_all_conflicts(skills, ConflictPolicy.FIRST)
        winners = [r.selected for r in results]
        assert "a" in winners

    def test_empty_input(self) -> None:
        results = ConflictResolver.resolve_all_conflicts([], ConflictPolicy.FIRST)
        assert len(results) == 0


# ══════════════════════════════════════════════════════════════════════
# 6. filter_skills_by_conflict_policy (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestFilterSkills:
    def test_returns_winning_skills(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b", ["deploy"]),
        ]
        result = ConflictResolver.filter_skills_by_conflict_policy(
            skills, ConflictPolicy.FIRST
        )
        assert len(result) == 1
        assert result[0].name == "a"

    def test_no_conflict_returns_all(self) -> None:
        skills = [_make_skill("a", ["x"]), _make_skill("b", ["y"])]
        result = ConflictResolver.filter_skills_by_conflict_policy(
            skills, ConflictPolicy.FIRST
        )
        assert len(result) == 2

    def test_empty_returns_empty(self) -> None:
        result = ConflictResolver.filter_skills_by_conflict_policy(
            [], ConflictPolicy.FIRST
        )
        assert len(result) == 0

    def test_priority_filtering(self) -> None:
        skills = [
            _make_skill("a", ["deploy"], metadata={"priority": 3}),
            _make_skill("b", ["deploy"], metadata={"priority": 9}),
        ]
        result = ConflictResolver.filter_skills_by_conflict_policy(
            skills, ConflictPolicy.HIGHEST_PRIORITY
        )
        assert len(result) == 1
        assert result[0].name == "b"


# ══════════════════════════════════════════════════════════════════════
# 7. merge_skills (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestMergeSkills:
    def test_merges_triggers(self) -> None:
        a = _make_skill("a", ["deploy"])
        b = _make_skill("b", ["release"])
        merged = ConflictResolver.merge_skills([a, b])
        assert "deploy" in merged.triggers
        assert "release" in merged.triggers

    def test_merges_instructions(self) -> None:
        a = _make_skill("a", instructions="# A\nInstr A")
        b = _make_skill("b", instructions="# B\nInstr B")
        merged = ConflictResolver.merge_skills([a, b])
        assert merged.name == "a+b"

    def test_single_skill(self) -> None:
        a = _make_skill("a", ["deploy"])
        merged = ConflictResolver.merge_skills([a])
        assert merged.name == "a"


# ══════════════════════════════════════════════════════════════════════
# 8. 枚举值 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestEnums:
    def test_severity_order(self) -> None:
        # String enums compare by value string alphabetically
        assert ConflictSeverity.INFO.value == "info"
        assert ConflictSeverity.WARNING.value == "warning"
        assert ConflictSeverity.HIGH.value == "high"
        assert ConflictSeverity.CRITICAL.value == "critical"

    def test_conflict_types(self) -> None:
        assert ConflictType.TRIGGER_OVERLAP.value == "trigger_overlap"
        assert ConflictType.OVERLAPPING_TRIGGERS.value == "overlapping_triggers"

    def test_policies(self) -> None:
        assert ConflictPolicy.FIRST.value == "first"
        assert ConflictPolicy.LAST.value == "last"
        assert ConflictPolicy.HIGHEST_PRIORITY.value == "highest_priority"
        assert ConflictPolicy.LOWEST_PRIORITY.value == "lowest_priority"

    def test_reasons(self) -> None:
        assert ConflictReason.NO_CONFLICT.value == "no_conflict"
        assert ConflictReason.HIGHEST_PRIORITY.value == "highest_priority"


# ══════════════════════════════════════════════════════════════════════
# 9. Registry 集成 (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestRegistryIntegration:
    def test_detect_in_registry(self) -> None:
        registry = SkillRegistry()
        registry.register(_make_skill("a", ["deploy"]))
        registry.register(_make_skill("b", ["deploy"]))
        reports = ConflictResolver.detect_conflicts(registry.list_skills())
        assert len(reports) > 0

    def test_resolve_in_registry(self) -> None:
        registry = SkillRegistry()
        registry.register(_make_skill("a", ["deploy"]))
        registry.register(_make_skill("b", ["deploy"]))
        results = ConflictResolver.resolve_all_conflicts(
            registry.list_skills(), ConflictPolicy.FIRST
        )
        assert len(results) == 1

    def test_filter_registry(self) -> None:
        registry = SkillRegistry()
        registry.register(_make_skill("a", ["deploy"]))
        registry.register(_make_skill("b", ["deploy"]))
        result = ConflictResolver.filter_skills_by_conflict_policy(
            registry.list_skills(), ConflictPolicy.FIRST
        )
        assert len(result) == 1


# ══════════════════════════════════════════════════════════════════════
# 10. 边界条件 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    def test_skills_no_triggers(self) -> None:
        skills = [_make_skill("a"), _make_skill("b")]
        reports = ConflictResolver.detect_conflicts(skills)
        assert len(reports) == 0

    def test_mixed_triggers(self) -> None:
        skills = [
            _make_skill("a", ["deploy"]),
            _make_skill("b"),  # no triggers
        ]
        reports = ConflictResolver.detect_conflicts(skills)
        assert len(reports) == 0

    def test_priority_float(self) -> None:
        skills = [
            _make_skill("a", ["deploy"], metadata={"priority": 5.5}),
            _make_skill("b", ["deploy"], metadata={"priority": 7.2}),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.HIGHEST_PRIORITY)
        assert r.selected == "b"

    def test_priority_invalid(self) -> None:
        skills = [
            _make_skill("a", ["deploy"], metadata={"priority": "high"}),
            _make_skill("b", ["deploy"]),
        ]
        r = ConflictResolver.resolve_conflict(skills, ConflictPolicy.HIGHEST_PRIORITY)
        assert r.selected == "a"  # both default to 5, first wins
