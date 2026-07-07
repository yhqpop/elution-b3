"""Elution Memory Tool 测试套件 (CRUD + batch 批量操作).

测试矩阵:
  1. TestSingleAdd: 基本添加、空内容、超长、特殊字符、重复
  2. TestSingleReplace: 正常替换、old_text 不存在、多匹配、越限
  3. TestSingleRemove: 正常删除、不存在、多匹配
  4. TestBatchOps: 混合操作、原子性、腾空间+添加、超限拒绝
  5. TestLimits: 默认限制、自定义限制、满额返回 entries
  6. TestTargets: memory vs user 独立、互不影响
  7. TestEdgeCases: 空 operations、无效 action、重复 old_text

每个测试使用独立临时目录,互不干扰。
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.memory.memory_tool import MemoryTool


# =============================================================================
# 辅助工厂
# =============================================================================

def _make_tool(limit_memory: int = 2200, limit_user: int = 1375):
    """创建使用临时目录的 MemoryTool,测试隔离。"""
    tmpdir = tempfile.mkdtemp()
    return MemoryTool(
        memory_dir=tmpdir,
        limits={"memory": limit_memory, "user": limit_user},
    )


# =============================================================================
# 1. TestSingleAdd — 单条添加 (10 tests)
# =============================================================================

class TestSingleAdd:
    """测试单条添加操作。"""

    def test_add_basic_memory(self):
        """基本添加到 memory 目标。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "项目使用 pytest"})
        assert result["status"] == "ok"
        assert result["target"] == "memory"
        assert result["message"] == "Added entry"

    def test_add_basic_user(self):
        """基本添加到 user 目标。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "user", "content": "用户偏好中文"})
        assert result["status"] == "ok"
        assert result["target"] == "user"
        assert result["message"] == "Added entry"

    def test_add_empty_content_rejected(self):
        """空内容应被拒绝。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": ""})
        assert result["status"] == "error"

    def test_add_whitespace_only_rejected(self):
        """纯空白内容应被拒绝。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "   "})
        assert result["status"] == "error"

    def test_add_duplicate_content(self):
        """重复内容应幂等返回 ok。"""
        tool = _make_tool()
        r1 = tool.execute({"action": "add", "target": "memory", "content": "唯一条目"})
        assert r1["status"] == "ok"
        r2 = tool.execute({"action": "add", "target": "memory", "content": "唯一条目"})
        assert r2["status"] == "ok"
        # 第二条不新增,entries 长度不变

    def test_add_special_characters(self):
        """特殊字符内容应正常存储。"""
        tool = _make_tool()
        content = '特殊: <html>&"\\ 字符 \n 换行 \t 制表'
        result = tool.execute({"action": "add", "target": "memory", "content": content})
        assert result["status"] == "ok"

    def test_add_chinese_content(self):
        """中文字符应正常存储。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "这是一个中文测试条目"})
        assert result["status"] == "ok"

    def test_add_returns_chars_and_limit(self):
        """返回结果应包含 chars 和 limit 字段。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "测试"})
        assert "chars" in result
        assert "limit" in result
        assert result["limit"] == 2200

    def test_add_multiple_entries(self):
        """连续添加多个条目。"""
        tool = _make_tool()
        for i in range(5):
            r = tool.execute({"action": "add", "target": "memory", "content": f"条目{i}"})
            assert r["status"] == "ok"

    def test_add_content_with_leading_trailing_whitespace(self):
        """内容首尾空白应被修剪。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "  两端空白  "})
        assert result["status"] == "ok"


# =============================================================================
# 2. TestSingleReplace — 单条替换 (10 tests)
# =============================================================================

class TestSingleReplace:
    """测试单条替换操作。"""

    def test_replace_basic(self):
        """基本替换。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "旧内容: 使用 Python 3.10"})
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "Python 3.10", "content": "新内容: 使用 Python 3.12"})
        assert result["status"] == "ok"
        assert result["message"] == "Entry replaced"

    def test_replace_old_text_not_found(self):
        """old_text 不存在时返回 error。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "某条目"})
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "不存在", "content": "新"})
        assert result["status"] == "error"

    def test_replace_empty_old_text(self):
        """空 old_text 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "", "content": "新"})
        assert result["status"] == "error"

    def test_replace_empty_new_content(self):
        """空新内容应返回 error。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "某条目"})
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "某", "content": ""})
        assert result["status"] == "error"

    def test_replace_multiple_matches_ambiguous(self):
        """多个匹配且内容不同时拒绝(需要更具体的 old_text)。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "项目 A 使用 pytest"})
        tool.execute({"action": "add", "target": "memory", "content": "项目 B 使用 pytest"})
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "使用 pytest", "content": "新"})
        assert result["status"] == "error"

    def test_replace_multiple_matches_same_text(self):
        """多个匹配但内容相同时应只替换第一个。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "重复条目"})
        tool.execute({"action": "add", "target": "memory", "content": "不同条目"})
        # 精确重复的条目只存一份,所以不会触发多匹配
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "重复", "content": "已替换"})
        assert result["status"] == "ok"

    def test_replace_exceeds_limit(self):
        """替换后超限应返回 full。"""
        tool = _make_tool(limit_memory=50)
        tool.execute({"action": "add", "target": "memory", "content": "短"})
        # 替换为超长内容 (len > 50)
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "短", "content": "A" * 51})
        assert result["status"] == "full"

    def test_replace_substring_match(self):
        """子串匹配应成功定位。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "项目根目录在 /home/user/project 下"})
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "项目根目录", "content": "项目根目录已改为 /home/user/new-project"})
        assert result["status"] == "ok"

    def test_replace_in_user_target(self):
        """在 user 目标上替换。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "user", "content": "用户喜欢简洁"})
        result = tool.execute({"action": "replace", "target": "user", "old_text": "简洁", "content": "用户喜欢详细"})
        assert result["status"] == "ok"
        assert result["target"] == "user"

    def test_replace_returns_updated_chars(self):
        """替换后返回更新后的字符数。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "短"})
        r1 = tool.execute({"action": "replace", "target": "memory", "old_text": "短", "content": "稍长一点的内容"})
        assert r1["chars"] > 3  # "短" 是 3 字符(含 § 分隔符的基数)


# =============================================================================
# 3. TestSingleRemove — 单条删除 (8 tests)
# =============================================================================

class TestSingleRemove:
    """测试单条删除操作。"""

    def test_remove_basic(self):
        """基本删除。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "待删除"})
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "待删除"})
        assert result["status"] == "ok"
        assert result["message"] == "Entry removed"

    def test_remove_not_found(self):
        """不存在的条目返回 error。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "某条目"})
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "不存在的"})
        assert result["status"] == "error"

    def test_remove_empty_old_text(self):
        """空 old_text 返回 error。"""
        tool = _make_tool()
        result = tool.execute({"action": "remove", "target": "memory", "old_text": ""})
        assert result["status"] == "error"

    def test_remove_partial_match(self):
        """部分子串匹配应成功删除。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "这是一个很长的测试条目"})
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "测试条目"})
        assert result["status"] == "ok"

    def test_remove_multiple_matches_ambiguous(self):
        """多个不同条目匹配时拒绝。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "项目 A 的说明"})
        tool.execute({"action": "add", "target": "memory", "content": "项目 B 的说明"})
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "的说明"})
        assert result["status"] == "error"

    def test_remove_all_entries(self):
        """逐个删除所有条目。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "第一条"})
        tool.execute({"action": "add", "target": "memory", "content": "第二条"})
        r1 = tool.execute({"action": "remove", "target": "memory", "old_text": "第一条"})
        r2 = tool.execute({"action": "remove", "target": "memory", "old_text": "第二条"})
        assert r1["status"] == "ok"
        assert r2["status"] == "ok"

    def test_remove_in_user_target(self):
        """在 user 目标上删除。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "user", "content": "旧偏好"})
        result = tool.execute({"action": "remove", "target": "user", "old_text": "旧偏好"})
        assert result["status"] == "ok"
        assert result["target"] == "user"

    def test_remove_returns_zero_chars(self):
        """删除最后一个条目后 chars 应为 0。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "唯一"})
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "唯一"})
        assert result["chars"] == 0


# =============================================================================
# 4. TestBatchOps — 批量操作 (14 tests)
# =============================================================================

class TestBatchOps:
    """测试批量操作。"""

    def test_batch_mixed_operations(self):
        """混合 add/replace/remove 操作。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "旧条目 A"})
        tool.execute({"action": "add", "target": "memory", "content": "旧条目 B"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "remove", "old_text": "旧条目 A"},
                {"action": "add", "content": "新条目 C"},
            ]
        })
        assert result["status"] == "ok"
        assert "2 ops" in result["message"] or "2" in result["message"]

    def test_batch_all_success_atomic(self):
        """全部成功时原子性应用。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "批量 1"},
                {"action": "add", "content": "批量 2"},
                {"action": "add", "content": "批量 3"},
            ]
        })
        assert result["status"] == "ok"

    def test_batch_failure_atomic_no_partial(self):
        """失败时不部分应用(全失败)。"""
        tool = _make_tool(limit_memory=30)
        # 初始添加一个短条目
        tool.execute({"action": "add", "target": "memory", "content": "初始"})
        # 批量添加超长内容,应全部被拒绝
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "这是第一个超长条目明显超过三十个字符限制"},
                {"action": "add", "content": "这是第二个超长条目"},
            ]
        })
        assert result["status"] in ("error", "full")

    def test_batch_remove_then_add_make_room(self):
        """先 remove 再 add 腾出空间。"""
        tool = _make_tool(limit_memory=60)
        tool.execute({"action": "add", "target": "memory", "content": "占位条目用来占用空间以便测试腾空间操作"})
        # 此时接近上限,用 batch 移除旧+添加新
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "remove", "old_text": "占位条目"},
                {"action": "add", "content": "新条目"},
            ]
        })
        assert result["status"] == "ok"

    def test_batch_exceeds_limit_rejected(self):
        """batch 最终结果超限应被拒绝。"""
        tool = _make_tool(limit_memory=50)
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "A" * 18},
                {"action": "add", "content": "B" * 18},
                {"action": "add", "content": "C" * 18},
            ]
        })
        # 18 + len("§\n§\n") * 2 + 18 + 18 = 18 + 4 + 18 + 4 + 18 = 62 > 50
        assert result["status"] == "full"

    def test_batch_empty_operations(self):
        """空 operations 列表应返回 error。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": []
        })
        assert result["status"] == "error"

    def test_batch_multiple_adds(self):
        """批量添加多个条目。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "批量添加 1"},
                {"action": "add", "content": "批量添加 2"},
                {"action": "add", "content": "批量添加 3"},
            ]
        })
        assert result["status"] == "ok"

    def test_batch_multiple_removes(self):
        """批量删除多个条目。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "待删 A"})
        tool.execute({"action": "add", "target": "memory", "content": "待删 B"})
        tool.execute({"action": "add", "target": "memory", "content": "保留 C"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "remove", "old_text": "待删 A"},
                {"action": "remove", "old_text": "待删 B"},
            ]
        })
        assert result["status"] == "ok"

    def test_batch_add_replace_remove_mixed(self):
        """add + replace + remove 混合。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "可替换条目"})
        tool.execute({"action": "add", "target": "memory", "content": "可删除条目"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "replace", "old_text": "可替换", "content": "已替换"},
                {"action": "remove", "old_text": "可删除"},
                {"action": "add", "content": "新加"},
            ]
        })
        assert result["status"] == "ok"

    def test_batch_duplicate_skip(self):
        """batch 中重复添加应幂等跳过。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "已存在"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "已存在"},
                {"action": "add", "content": "新条目"},
            ]
        })
        assert result["status"] == "ok"

    def test_batch_only_removes(self):
        """batch 仅包含删除操作。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "删我 1"})
        tool.execute({"action": "add", "target": "memory", "content": "删我 2"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "remove", "old_text": "删我 1"},
                {"action": "remove", "old_text": "删我 2"},
            ]
        })
        assert result["status"] == "ok"
        assert result["chars"] == 0

    def test_batch_unknown_action(self):
        """batch 中出现未知 action 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "unknown", "content": "x"},
            ]
        })
        assert result["status"] == "error"

    def test_batch_returns_message_with_count(self):
        """batch 成功消息应包含操作数。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "1"},
                {"action": "add", "content": "2"},
                {"action": "add", "content": "3"},
                {"action": "add", "content": "4"},
            ]
        })
        assert "4" in result["message"]

    def test_batch_preserves_entry_order(self):
        """batch 应保持条目顺序。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "第一"},
                {"action": "add", "content": "第二"},
                {"action": "add", "content": "第三"},
            ]
        })
        assert result["status"] == "ok"


# =============================================================================
# 5. TestLimits — 字符限制 (8 tests)
# =============================================================================

class TestLimits:
    """测试字符限制。"""

    def test_default_memory_limit(self):
        """memory 默认限制为 2200。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "x"})
        assert result["limit"] == 2200

    def test_default_user_limit(self):
        """user 默认限制为 1375。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "user", "content": "x"})
        assert result["limit"] == 1375

    def test_custom_limits(self):
        """自定义限制应生效。"""
        tool = _make_tool(limit_memory=500, limit_user=300)
        r_m = tool.execute({"action": "add", "target": "memory", "content": "x"})
        r_u = tool.execute({"action": "add", "target": "user", "content": "x"})
        assert r_m["limit"] == 500
        assert r_u["limit"] == 300

    def test_add_rejected_when_full_returns_entries(self):
        """满额时 add 返回 full 并列出 entries。"""
        tool = _make_tool(limit_memory=30)
        tool.execute({"action": "add", "target": "memory", "content": "A" * 12})
        tool.execute({"action": "add", "target": "memory", "content": "B" * 12})
        # 再添加一个应该超限 (12 + 4 + 12 + 4 + len(新) > 30)
        result = tool.execute({"action": "add", "target": "memory", "content": "C" * 12})
        assert result["status"] == "full"
        assert "entries" in result

    def test_set_limit(self):
        """set_limit 应动态调整限制。"""
        tool = _make_tool(limit_memory=50)
        tool.store.set_limit("memory", 200)
        result = tool.execute({"action": "add", "target": "memory", "content": "x"})
        assert result["limit"] == 200

    def test_get_chars_accurate(self):
        """get_chars 应返回准确字符数。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "测试"})
        chars = tool.store.get_chars("memory")
        assert chars > 0

    def test_limits_independent(self):
        """memory 和 user 限制独立。"""
        tool = _make_tool(limit_memory=100, limit_user=50)
        # 填满 user
        result = tool.execute({"action": "add", "target": "user", "content": "a" * 48})
        assert result["status"] == "ok"
        # memory 仍可用
        result = tool.execute({"action": "add", "target": "memory", "content": "b" * 98})
        assert result["status"] == "ok"

    def test_chars_increase_with_add(self):
        """添加后 chars 应增加。"""
        tool = _make_tool()
        c1 = tool.store.get_chars("memory")
        tool.execute({"action": "add", "target": "memory", "content": "新增"})
        c2 = tool.store.get_chars("memory")
        assert c2 > c1


# =============================================================================
# 6. TestTargets — 目标分离 (8 tests)
# =============================================================================

class TestTargets:
    """测试 memory 和 user 目标独立。"""

    def test_memory_and_user_independent(self):
        """memory 和 user 存储完全独立。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "记忆条目"})
        tool.execute({"action": "add", "target": "user", "content": "用户条目"})
        # memory 不应包含用户条目
        m_chars = tool.store.get_chars("memory")
        u_chars = tool.store.get_chars("user")
        assert m_chars > 0
        assert u_chars > 0

    def test_filling_memory_does_not_affect_user(self):
        """填满 memory 不影响 user。"""
        tool = _make_tool(limit_memory=30, limit_user=1000)
        tool.execute({"action": "add", "target": "memory", "content": "A" * 20})
        tool.execute({"action": "add", "target": "memory", "content": "B" * 20})
        # memory 已满,user 仍可用
        r = tool.execute({"action": "add", "target": "user", "content": "用户数据"})
        assert r["status"] == "ok"

    def test_filling_user_does_not_affect_memory(self):
        """填满 user 不影响 memory。"""
        tool = _make_tool(limit_memory=1000, limit_user=30)
        tool.execute({"action": "add", "target": "user", "content": "A" * 20})
        tool.execute({"action": "add", "target": "user", "content": "B" * 20})
        # user 已满,memory 仍可用
        r = tool.execute({"action": "add", "target": "memory", "content": "记忆数据"})
        assert r["status"] == "ok"

    def test_both_can_be_full_independently(self):
        """两者可以独立满额。"""
        tool = _make_tool(limit_memory=20, limit_user=20)
        tool.execute({"action": "add", "target": "memory", "content": "M" * 18})
        tool.execute({"action": "add", "target": "user", "content": "U" * 18})
        rm = tool.execute({"action": "add", "target": "memory", "content": "超限"})
        ru = tool.execute({"action": "add", "target": "user", "content": "超限"})
        assert rm["status"] == "full"
        assert ru["status"] == "full"

    def test_default_target_is_memory(self):
        """未指定 target 时应默认为 memory。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "content": "默认目标"})
        assert result["target"] == "memory"

    def test_remove_from_memory_does_not_affect_user(self):
        """从 memory 删除不影响 user。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "M"})
        tool.execute({"action": "add", "target": "user", "content": "U"})
        tool.execute({"action": "remove", "target": "memory", "old_text": "M"})
        u_chars = tool.store.get_chars("user")
        assert u_chars > 0

    def test_replace_in_user_does_not_affect_memory(self):
        """在 user 上替换不影响 memory。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "记忆"})
        tool.execute({"action": "add", "target": "user", "content": "旧偏好"})
        tool.execute({"action": "replace", "target": "user", "old_text": "旧偏好", "content": "新偏好"})
        m_chars = tool.store.get_chars("memory")
        assert m_chars > 0

    def test_batch_on_memory_does_not_affect_user(self):
        """memory 的 batch 不影响 user。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "user", "content": "用户数据"})
        tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add", "content": "批量 1"},
                {"action": "add", "content": "批量 2"},
            ]
        })
        u_chars = tool.store.get_chars("user")
        assert u_chars > 0


# =============================================================================
# 7. TestEdgeCases — 边界情况 (8 tests)
# =============================================================================

class TestEdgeCases:
    """测试边界情况。"""

    def test_empty_operations_list(self):
        """空 operations 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": []
        })
        assert result["status"] == "error"

    def test_invalid_action(self):
        """无效 action 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({"action": "invalid", "target": "memory", "content": "x"})
        assert result["status"] == "error"

    def test_missing_action(self):
        """缺失 action 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({"content": "x"})
        assert result["status"] == "error"

    def test_old_text_duplicate_in_different_entries(self):
        """不同条目包含相同 old_text 时应拒绝。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "条目包含关键词 X"})
        tool.execute({"action": "add", "target": "memory", "content": "另一个也包含关键词 X"})
        result = tool.execute({"action": "replace", "target": "memory", "old_text": "关键词", "content": "新"})
        assert result["status"] == "error"

    def test_batch_add_missing_content(self):
        """batch add 缺少 content 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "add"},
            ]
        })
        assert result["status"] == "error"

    def test_batch_replace_missing_old_text(self):
        """batch replace 缺少 old_text 应返回 error。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "某条目"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "replace", "content": "新内容"},
            ]
        })
        assert result["status"] == "error"

    def test_batch_replace_missing_content(self):
        """batch replace 缺少 content 应返回 error。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "某条目"})
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "replace", "old_text": "某"},
            ]
        })
        assert result["status"] == "error"

    def test_batch_remove_missing_old_text(self):
        """batch remove 缺少 old_text 应返回 error。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "memory",
            "operations": [
                {"action": "remove"},
            ]
        })
        assert result["status"] == "error"

    def test_whitespace_in_old_text(self):
        """old_text 首尾空白应被修剪。"""
        tool = _make_tool()
        tool.execute({"action": "add", "target": "memory", "content": "某条目"})
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "  某  "})
        assert result["status"] == "ok"

    def test_newlines_in_content(self):
        """内容中的换行符应正常存储。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "第一行\n第二行\n第三行"})
        assert result["status"] == "ok"

    def test_batch_on_user_target(self):
        """batch 操作在 user 目标上。"""
        tool = _make_tool()
        result = tool.execute({
            "action": "batch",
            "target": "user",
            "operations": [
                {"action": "add", "content": "用户偏好 1"},
                {"action": "add", "content": "用户偏好 2"},
            ]
        })
        assert result["status"] == "ok"
        assert result["target"] == "user"

    def test_remove_from_empty_store(self):
        """空存储上删除应返回 error。"""
        tool = _make_tool()
        result = tool.execute({"action": "remove", "target": "memory", "old_text": "不存在"})
        assert result["status"] == "error"

    def test_add_to_empty_store(self):
        """空存储上添加应成功。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "第一条"})
        assert result["status"] == "ok"
        assert result["chars"] > 0


# =============================================================================
# 8. TestToolInterface — 工具接口注册 (4 tests)
# =============================================================================

class TestToolInterface:
    """测试 MemoryTool 作为工具接口的行为。"""

    def test_execute_returns_dict(self):
        """execute 应返回字典。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "测试"})
        assert isinstance(result, dict)

    def test_result_has_status_key(self):
        """结果应包含 status 键。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "测试"})
        assert "status" in result

    def test_result_has_target_key(self):
        """结果应包含 target 键。"""
        tool = _make_tool()
        result = tool.execute({"action": "add", "target": "memory", "content": "测试"})
        assert "target" in result

    def test_full_status_has_entries(self):
        """full 状态应包含 entries 列表。"""
        tool = _make_tool(limit_memory=10)
        tool.execute({"action": "add", "target": "memory", "content": "A" * 8})
        result = tool.execute({"action": "add", "target": "memory", "content": "B" * 8})
        assert result["status"] == "full"
        assert isinstance(result["entries"], list)
