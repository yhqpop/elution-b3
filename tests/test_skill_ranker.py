"""技能优先级评分器测试。"""

import time

from src.skills.ranker import (
    DEFAULT_CATEGORY_WEIGHTS,
    RankerConfig,
    SkillRanker,
    SkillScore,
)
from src.skills.skill import Skill


# ══════════════════════════════════════════════════════════════════════


def _make_skill(name: str, triggers=None, category: str = "", metadata=None) -> Skill:
    triggers = triggers or []
    metadata = metadata or {}
    return Skill(
        name=name,
        description=f"{name} description for testing",
        category=category,
        triggers=triggers,
        instructions=f"# {name}\n\nDo {name} stuff.",
        metadata=metadata,
    )


# ══════════════════════════════════════════════════════════════════════
# 1. SkillScore 数据模型 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestSkillScoreModel:
    def test_defaults(self) -> None:
        s = Skill(name="x")
        score = SkillScore(skill=s, total_score=0.5)
        assert score.total_score == 0.5
        assert score.rank == 0
        assert score.trigger_score == 0.0

    def test_full(self) -> None:
        s = Skill(name="x")
        score = SkillScore(
            skill=s,
            total_score=0.9,
            trigger_score=1.0,
            category_score=0.5,
            usage_score=0.3,
            priority_score=0.8,
            context_score=0.6,
            rank=1,
        )
        assert score.rank == 1
        assert score.trigger_score == 1.0

    def test_to_dict(self) -> None:
        s = Skill(name="test")
        score = SkillScore(skill=s, total_score=0.75, rank=2)
        d = score.to_dict()
        assert d["skill_name"] == "test"
        assert d["total_score"] == 0.75
        assert d["rank"] == 2

    def test_rounding(self) -> None:
        s = Skill(name="x")
        score = SkillScore(skill=s, total_score=0.123456789)
        d = score.to_dict()
        assert d["total_score"] == 0.1235


# ══════════════════════════════════════════════════════════════════════
# 2. RankerConfig 默认值 (2 tests)
# ══════════════════════════════════════════════════════════════════════


class TestRankerConfigDefaults:
    def test_weights_sum_near_one(self) -> None:
        c = RankerConfig()
        total = c.trigger_weight + c.category_weight + c.usage_weight + c.priority_weight + c.context_weight
        assert abs(total - 1.0) < 0.01

    def test_decay_half_life(self) -> None:
        c = RankerConfig()
        assert c.decay_half_life == 86400.0

    def test_top_n(self) -> None:
        c = RankerConfig()
        assert c.top_n == 5


# ══════════════════════════════════════════════════════════════════════
# 3. 基本 rank (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestBasicRanking:
    def test_empty_list(self) -> None:
        r = SkillRanker()
        result = r.rank([], "test query")
        assert result == []

    def test_single_skill(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", triggers=["test"])
        result = r.rank([skill], "test query")
        assert len(result) == 1
        assert result[0].rank == 1

    def test_sorted_by_score(self) -> None:
        r = SkillRanker()
        # "build" skill has trigger match, "random" does not
        skills = [
            _make_skill("build", triggers=["build"], category="devops"),
            _make_skill("random", triggers=["pizza"], category="general"),
        ]
        result = r.rank(skills, "build project")
        assert result[0].total_score >= result[1].total_score

    def test_ranks_assigned(self) -> None:
        r = SkillRanker()
        skills = [_make_skill(f"s{i}", triggers=[f"t{i}"]) for i in range(3)]
        result = r.rank(skills, "t2")
        assert [s.rank for s in result] == [1, 2, 3]

    def test_top_n_limit(self) -> None:
        r = SkillRanker(config=RankerConfig(top_n=2))
        skills = [_make_skill(f"s{i}", triggers=[f"t{i}"]) for i in range(5)]
        result = r.rank(skills, "t0")
        assert len(result) == 2


# ══════════════════════════════════════════════════════════════════════
# 4. 触发词评分 (8 tests)
# ══════════════════════════════════════════════════════════════════════


class TestTriggerScoring:
    def test_exact_match(self) -> None:
        r = SkillRanker()
        skill = _make_skill("deploy", triggers=["deploy"])
        score = r.get_score_breakdown(skill, "run deploy now")
        assert score["trigger_score"] > 0

    def test_no_match(self) -> None:
        r = SkillRanker()
        skill = _make_skill("deploy", triggers=["deploy"])
        score = r.get_score_breakdown(skill, "pizza party")
        assert score["trigger_score"] == 0.0

    def test_substring_match(self) -> None:
        r = SkillRanker()
        skill = _make_skill("deploy", triggers=["deployment"])
        score = r.get_score_breakdown(skill, "deployment pipeline")
        assert score["trigger_score"] > 0

    def test_partial_word_match(self) -> None:
        r = SkillRanker()
        skill = _make_skill("deploy", triggers=["deployment"])
        score = r.get_score_breakdown(skill, "deployment pipeline")
        assert score["trigger_score"] > 0

    def test_no_triggers(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a")
        score = r.get_score_breakdown(skill, "test")
        assert score["trigger_score"] == 0.0

    def test_empty_query(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", triggers=["test"])
        score = r.get_score_breakdown(skill, "")
        assert score["trigger_score"] == 0.0

    def test_multi_trigger_best(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", triggers=["build", "test"])
        score = r.get_score_breakdown(skill, "build and test")
        assert score["trigger_score"] == 1.0

    def test_trigger_normalized(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", triggers=["DEPLOY"])
        score = r.get_score_breakdown(skill, "deploy now")
        assert score["trigger_score"] > 0


# ══════════════════════════════════════════════════════════════════════
# 5. 分类权重评分 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestCategoryScoring:
    def test_devops_higher_than_general(self) -> None:
        r = SkillRanker()
        devops = _make_skill("a", category="devops")
        general = _make_skill("b", category="general")
        s1 = r.get_score_breakdown(devops, "test")
        s2 = r.get_score_breakdown(general, "test")
        assert s1["category_score"] > s2["category_score"]

    def test_no_category_mid(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a")
        score = r.get_score_breakdown(skill, "test")
        assert score["category_score"] == 0.5

    def test_unknown_category(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="unknown_cat")
        score = r.get_score_breakdown(skill, "test")
        # weight 1.0 -> (1.0-0.5)/(2.0-0.5) = 0.333
        assert 0.2 < score["category_score"] < 0.5

    def test_custom_weights(self) -> None:
        config = RankerConfig(category_weights={"mycat": 2.0})
        r = SkillRanker(config=config)
        skill = _make_skill("a", category="mycat")
        score = r.get_score_breakdown(skill, "test")
        assert score["category_score"] > 0.8

    def test_case_insensitive_category(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="DevOps")
        score = r.get_score_breakdown(skill, "test")
        assert score["category_score"] > 0.5


# ══════════════════════════════════════════════════════════════════════
# 6. 使用频率评分 (6 tests)
# ══════════════════════════════════════════════════════════════════════


class TestUsageScoring:
    def test_no_usage(self) -> None:
        r = SkillRanker()
        score = r.get_score_breakdown(_make_skill("a"), "test")
        assert score["usage_score"] == 0.0

    def test_recent_usage_boosts(self) -> None:
        r = SkillRanker()
        r.record_usage("a")
        score = r.get_score_breakdown(_make_skill("a"), "test")
        assert score["usage_score"] > 0.0

    def test_frequent_usage_higher(self) -> None:
        r = SkillRanker()
        now = time.time()
        for _ in range(5):
            r.record_usage("a", now=now)
        score = r.get_score_breakdown(_make_skill("a"), "test", now=now)
        assert score["usage_score"] > 0.3

    def test_max_usage_capped(self) -> None:
        r = SkillRanker()
        now = time.time()
        for _ in range(20):
            r.record_usage("a", now=now)
        score = r.get_score_breakdown(_make_skill("a"), "test", now=now)
        assert score["usage_score"] <= 1.0

    def test_old_usage_decays(self) -> None:
        r = SkillRanker()
        old_time = time.time() - 86400 * 10  # 10 days ago
        r.record_usage("a", now=old_time)
        score = r.get_score_breakdown(_make_skill("a"), "test", now=time.time())
        assert score["usage_score"] < 0.1

    def test_record_usage_updates_history(self) -> None:
        r = SkillRanker()
        r.record_usage("x")
        assert len(r.usage_history.get("x", [])) == 1


# ══════════════════════════════════════════════════════════════════════
# 7. 优先级评分 (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestPriorityScoring:
    def test_default_priority(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a")
        score = r.get_score_breakdown(skill, "test")
        assert score["priority_score"] == 0.5

    def test_high_priority(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", metadata={"priority": 10})
        score = r.get_score_breakdown(skill, "test")
        assert score["priority_score"] == 1.0

    def test_low_priority(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", metadata={"priority": 1})
        score = r.get_score_breakdown(skill, "test")
        assert score["priority_score"] == 0.1

    def test_invalid_priority_defaults(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", metadata={"priority": "not_a_number"})
        score = r.get_score_breakdown(skill, "test")
        assert score["priority_score"] == 0.5


# ══════════════════════════════════════════════════════════════════════
# 8. 上下文匹配评分 (5 tests)
# ══════════════════════════════════════════════════════════════════════


class TestContextScoring:
    def test_keyword_in_description(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="devops")
        skill.description = "Docker container deployment and orchestration"
        score = r.get_score_breakdown(skill, "docker deploy")
        assert score["context_score"] > 0

    def test_keyword_in_instructions(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="devops")
        skill.instructions = "To deploy containers, use docker commands."
        score = r.get_score_breakdown(skill, "docker container")
        assert score["context_score"] > 0

    def test_no_context_match(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="devops")
        skill.description = "Something completely unrelated"
        score = r.get_score_breakdown(skill, "pizza delivery")
        assert score["context_score"] == 0.0

    def test_empty_query_context(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="devops")
        score = r.get_score_breakdown(skill, "")
        assert score["context_score"] == 0.0

    def test_context_normalized(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a", category="devops")
        skill.description = "Deploy docker containers"
        skill.instructions = "Deploy docker containers"
        score = r.get_score_breakdown(skill, "docker deploy containers")
        assert 0 <= score["context_score"] <= 1.0


# ══════════════════════════════════════════════════════════════════════
# 9. get_top_skill (3 tests)
# ══════════════════════════════════════════════════════════════════════


class TestGetTopSkill:
    def test_returns_highest(self) -> None:
        r = SkillRanker()
        skills = [
            _make_skill("a", triggers=["deploy"], category="devops"),
            _make_skill("b", triggers=["pizza"], category="general"),
        ]
        top = r.get_top_skill(skills, "deploy container")
        assert top is not None
        assert top.skill.name == "a"

    def test_empty_returns_none(self) -> None:
        r = SkillRanker()
        top = r.get_top_skill([], "test")
        assert top is None

    def test_single_returns_it(self) -> None:
        r = SkillRanker()
        skill = _make_skill("only", triggers=["x"])
        top = r.get_top_skill([skill], "x")
        assert top.skill.name == "only"


# ══════════════════════════════════════════════════════════════════════
# 10. rank_and_select (4 tests)
# ══════════════════════════════════════════════════════════════════════


class TestRankAndSelect:
    def test_filters_by_min_score(self) -> None:
        r = SkillRanker()
        skills = [
            _make_skill("a", triggers=["deploy"]),
            _make_skill("b", triggers=["pizza"]),
        ]
        selected = r.rank_and_select(skills, "deploy", min_score=0.1)
        assert any(s.name == "a" for s in selected)

    def test_all_below_threshold(self) -> None:
        r = SkillRanker()
        skills = [_make_skill("a", triggers=["xyz"])]
        selected = r.rank_and_select(skills, "pizza", min_score=0.9)
        assert len(selected) == 0

    def test_all_above_threshold(self) -> None:
        r = SkillRanker()
        skills = [
            _make_skill("a", triggers=["deploy"]),
            _make_skill("b", triggers=["deploy"]),
        ]
        selected = r.rank_and_select(skills, "deploy", min_score=0.0)
        assert len(selected) == 2

    def test_returns_skill_objects(self) -> None:
        r = SkillRanker()
        skills = [_make_skill("a", triggers=["x"])]
        selected = r.rank_and_select(skills, "x", min_score=0.0)
        assert isinstance(selected[0], Skill)


# ══════════════════════════════════════════════════════════════════════
# 11. get_score_breakdown (2 tests)
# ══════════════════════════════════════════════════════════════════════


class TestScoreBreakdown:
    def test_contains_config(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a")
        breakdown = r.get_score_breakdown(skill, "test")
        assert "config" in breakdown
        assert "trigger_weight" in breakdown["config"]

    def test_contains_all_scores(self) -> None:
        r = SkillRanker()
        skill = _make_skill("a")
        breakdown = r.get_score_breakdown(skill, "test")
        for key in ["trigger_score", "category_score", "usage_score", "priority_score", "context_score"]:
            assert key in breakdown


# ══════════════════════════════════════════════════════════════════════
# 12. DEFAULT_CATEGORY_WEIGHTS (2 tests)
# ══════════════════════════════════════════════════════════════════════


class TestDefaultCategoryWeights:
    def test_has_common_categories(self) -> None:
        assert "devops" in DEFAULT_CATEGORY_WEIGHTS
        assert "security" in DEFAULT_CATEGORY_WEIGHTS
        assert "general" in DEFAULT_CATEGORY_WEIGHTS

    def test_devops_highest(self) -> None:
        assert DEFAULT_CATEGORY_WEIGHTS["devops"] > DEFAULT_CATEGORY_WEIGHTS["general"]


# ══════════════════════════════════════════════════════════════════════
# 13. 综合测试 (2 tests)
# ══════════════════════════════════════════════════════════════════════


class TestIntegration:
    def test_trigger_wins_over_category(self) -> None:
        """触发词精确匹配应使低分类权重技能胜出。"""
        r = SkillRanker()
        skills = [
            _make_skill("a", triggers=["deploy"], category="general"),
            _make_skill("b", triggers=["pizza"], category="devops"),
        ]
        result = r.rank(skills, "deploy")
        assert result[0].skill.name == "a"

    def test_usage_can_boost(self) -> None:
        """频繁使用的技能应获得更高排名。"""
        r = SkillRanker()
        skills = [
            _make_skill("a", triggers=["build"]),
            _make_skill("b", triggers=["build"]),
        ]
        now = time.time()
        for _ in range(10):
            r.record_usage("a", now=now)
        result = r.rank(skills, "build", now=now)
        assert result[0].skill.name == "a"


# ══════════════════════════════════════════════════════════════════════
# 14. 边界条件 (2 tests)
# ══════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    def test_custom_config(self) -> None:
        config = RankerConfig(
            trigger_weight=0.5,
            category_weight=0.1,
            usage_weight=0.1,
            priority_weight=0.2,
            context_weight=0.1,
            top_n=3,
        )
        r = SkillRanker(config=config)
        assert r.config.trigger_weight == 0.5
        assert r.config.top_n == 3

    def test_score_always_normalized(self) -> None:
        r = SkillRanker()
        skills = [
            _make_skill("a", triggers=["x"], category="devops", metadata={"priority": 10}),
            _make_skill("b", triggers=["pizza"]),
        ]
        result = r.rank(skills, "x")
        for s in result:
            assert 0 <= s.total_score <= 1.0 + 0.01  # small epsilon for rounding
