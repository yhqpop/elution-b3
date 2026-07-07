"""Elution Clarify 用户交互引擎测试套件。

覆盖:
  1. TestClarifyRequest: 请求数据类 (6+ 测试)
  2. TestClarifyEngine: 引擎基本操作 (10+ 测试)
  3. TestClarifyWait: 阻塞等待机制 (8+ 测试)
  4. TestClarifyTimeout: 超时处理 (6+ 测试)
  5. TestInputHandler: 输入处理器 (6+ 测试)
  6. TestClarifyTool: 工具接口 (10+ 测试)
  7. TestEdgeCases: 边界情况 (6+ 测试)
"""

import sys
import threading
import time
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.core.clarify import (
    ClarifyEngine,
    ClarifyRequest,
    ClarifyResponse,
    MAX_CHOICES,
    DEFAULT_TIMEOUT,
    MODE_MULTIPLE_CHOICE,
    MODE_OPEN_ENDED,
    STATUS_ANSWERED,
    STATUS_TIMEOUT,
    STATUS_CANCELLED,
    STATUS_PENDING,
    CUSTOM_CHOICE_INDEX,
)
from src.core.clarify_tool import ClarifyTool


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def engine():
    """默认交互引擎。"""
    return ClarifyEngine()


@pytest.fixture
def engine_short_timeout():
    """短超时引擎 (1s)。"""
    return ClarifyEngine(default_timeout=1)


@pytest.fixture
def tool(engine):
    """ClarifyTool 实例。"""
    return ClarifyTool(engine)


# ============================================================================
# 1. TestClarifyRequest — 请求数据类
# ============================================================================

class TestClarifyRequest:
    """ClarifyRequest 数据类测试。"""

    def test_create_basic_request(self):
        """创建基本请求。"""
        req = ClarifyRequest(question="你确定要删除吗?")
        assert req.question == "你确定要删除吗?"
        assert req.choices == []
        assert req.timeout == DEFAULT_TIMEOUT
        assert isinstance(req.request_id, str)
        assert isinstance(req.created_at, datetime)

    def test_create_request_with_choices(self):
        """创建多选项请求。"""
        req = ClarifyRequest(
            question="选择部署环境",
            choices=["开发环境", "测试环境", "生产环境"],
        )
        assert len(req.choices) == 3
        assert req.choices[0] == "开发环境"

    def test_create_open_ended_request(self):
        """创建开放问题请求。"""
        req = ClarifyRequest(question="请描述您的需求")
        assert req.choices == []
        assert req.mode() == MODE_OPEN_ENDED

    def test_create_multiple_choice_mode(self):
        """多选项模式识别。"""
        req = ClarifyRequest(
            question="选择颜色",
            choices=["红色", "蓝色"],
        )
        assert req.mode() == MODE_MULTIPLE_CHOICE

    def test_max_choices_limit(self):
        """最多 4 个选项。"""
        req = ClarifyRequest(
            question="选择",
            choices=["A", "B", "C", "D"],
        )
        assert len(req.choices) == 4

    def test_custom_request_id(self):
        """自定义请求 ID。"""
        req = ClarifyRequest(
            question="测试",
            request_id="custom-001",
        )
        assert req.request_id == "custom-001"

    def test_custom_timeout(self):
        """自定义超时。"""
        req = ClarifyRequest(
            question="测试",
            timeout=300,
        )
        assert req.timeout == 300

    def test_request_id_unique(self):
        """默认请求 ID 唯一性。"""
        ids = set()
        for _ in range(20):
            req = ClarifyRequest(question="测试")
            ids.add(req.request_id)
        # 20 个独立创建的请求应该有唯一 ID
        assert len(ids) == 20


# ============================================================================
# 2. TestClarifyEngine — 引擎基本操作
# ============================================================================

class TestClarifyEngine:
    """ClarifyEngine 基本操作测试。"""

    def test_ask_and_respond_basic(self, engine):
        """基本 ask + respond 流程。"""
        req = engine.ask("你准备好了吗?")
        response = engine.respond(req.request_id, "准备好了")
        assert response.status == STATUS_ANSWERED
        assert response.answer == "准备好了"
        assert response.choice_index == CUSTOM_CHOICE_INDEX

    def test_ask_with_choices_and_select(self, engine):
        """多选项选择。"""
        req = engine.ask("选择语言", choices=["Python", "Rust", "Go"])
        response = engine.respond(req.request_id, "", choice_index=0)
        assert response.status == STATUS_ANSWERED
        assert response.answer == "Python"
        assert response.choice_index == 0

    def test_ask_with_custom_input(self, engine):
        """自定义输入 (选择索引为 -1)。"""
        req = engine.ask("选择语言", choices=["Python", "Rust"])
        response = engine.respond(req.request_id, "Java", choice_index=-1)
        assert response.status == STATUS_ANSWERED
        assert response.answer == "Java"
        assert response.choice_index == -1

    def test_ask_empty_question_raises(self, engine):
        """空问题拒绝。"""
        with pytest.raises(ValueError, match="不能为空"):
            engine.ask("")
        with pytest.raises(ValueError, match="不能为空"):
            engine.ask("   ")
        with pytest.raises(ValueError, match="不能为空"):
            engine.ask(None)

    def test_ask_too_many_choices_raises(self, engine):
        """选项数量超限拒绝。"""
        with pytest.raises(ValueError, match="不能超过"):
            engine.ask("选", choices=["A", "B", "C", "D", "E"])

    def test_ask_custom_timeout(self, engine):
        """自定义超时。"""
        req = engine.ask("测试", timeout=300)
        assert req.timeout == 300

    def test_ask_custom_request_id(self, engine):
        """自定义请求 ID。"""
        req = engine.ask("测试", request_id="my-id")
        assert req.request_id == "my-id"

    def test_duplicate_response_raises(self, engine):
        """重复响应拒绝。"""
        req = engine.ask("测试问题")
        engine.respond(req.request_id, "第一次")
        with pytest.raises(ValueError, match="已被响应"):
            engine.respond(req.request_id, "第二次")

    def test_nonexistent_request_raises(self, engine):
        """不存在的请求响应报错。"""
        with pytest.raises(ValueError, match="请求不存在"):
            engine.respond("fake-id", "回答")

    def test_concurrent_multiple_requests(self, engine):
        """并发多请求。"""
        requests = []
        for i in range(10):
            req = engine.ask(f"问题 {i}")
            requests.append(req)

        assert engine.pending_count == 10

        # 逐个响应
        for i, req in enumerate(requests):
            response = engine.respond(req.request_id, f"回答 {i}")
            assert response.status == STATUS_ANSWERED

        assert engine.pending_count == 0
        assert engine.response_count == 10

    def test_cancel_request(self, engine):
        """取消请求。"""
        req = engine.ask("测试取消")
        response = engine.cancel(req.request_id)
        assert response.status == STATUS_CANCELLED
        assert engine.pending_count == 0

    def test_cancel_nonexistent_raises(self, engine):
        """取消不存在的请求报错。"""
        with pytest.raises(ValueError, match="请求不存在"):
            engine.cancel("fake-id")


# ============================================================================
# 3. TestClarifyWait — 阻塞等待机制
# ============================================================================

class TestClarifyWait:
    """ClarifyEngine.wait 测试。"""

    def test_wait_gets_response(self, engine):
        """正常等待并收到响应。"""
        req = engine.ask("等待测试")
        request_id = req.request_id

        # 在后台线程提交响应
        def delayed_respond():
            time.sleep(0.1)
            engine.respond(request_id, "收到了")

        thread = threading.Thread(target=delayed_respond)
        thread.start()

        response = engine.wait(request_id, timeout=5)
        thread.join()

        assert response is not None
        assert response.status == STATUS_ANSWERED
        assert response.answer == "收到了"

    def test_wait_timeout_returns_timeout_response(self, engine):
        """超时返回 timeout 状态的响应。"""
        req = engine.ask("超时测试", timeout=1)
        response = engine.wait(req.request_id, timeout=1)

        assert response is not None
        assert response.status == STATUS_TIMEOUT

    def test_wait_cancelled_request(self, engine):
        """取消后等待立即返回。"""
        req = engine.ask("取消测试")
        engine.cancel(req.request_id)

        response = engine.wait(req.request_id)
        assert response is not None
        assert response.status == STATUS_CANCELLED

    def test_wait_nonexistent_request(self, engine):
        """不存在的 request_id 返回 None。"""
        response = engine.wait("nonexistent-id")
        assert response is None

    def test_wait_with_custom_timeout(self, engine):
        """自定义超时等待。"""
        req = engine.ask("等待测试", timeout=300)
        request_id = req.request_id

        def delayed_respond():
            time.sleep(0.1)
            engine.respond(request_id, "快速回答")

        thread = threading.Thread(target=delayed_respond)
        thread.start()

        response = engine.wait(request_id, timeout=5)
        thread.join()

        assert response is not None
        assert response.status == STATUS_ANSWERED

    def test_wait_already_answered(self, engine):
        """已回答的请求等待直接返回。"""
        req = engine.ask("预回答")
        engine.respond(req.request_id, "已回答")

        response = engine.wait(req.request_id)
        assert response is not None
        assert response.status == STATUS_ANSWERED

    def test_wait_preserves_choice_index(self, engine):
        """等待保留选择索引。"""
        req = engine.ask("选语言", choices=["Python", "Rust"])

        def delayed_select():
            time.sleep(0.1)
            engine.respond(req.request_id, "", choice_index=1)

        thread = threading.Thread(target=delayed_select)
        thread.start()

        response = engine.wait(req.request_id, timeout=5)
        thread.join()

        assert response is not None
        assert response.choice_index == 1
        assert response.answer == "Rust"

    def test_wait_zero_timeout_fast_fail(self, engine):
        """零超时快速返回。"""
        req = engine.ask("快速失败")
        response = engine.wait(req.request_id, timeout=0)
        assert response is None


# ============================================================================
# 4. TestClarifyTimeout — 超时处理
# ============================================================================

class TestClarifyTimeout:
    """超时机制测试。"""

    def test_default_timeout_value(self, engine):
        """默认超时 600s。"""
        req = engine.ask("测试默认超时")
        assert req.timeout == 600

    def test_custom_default_timeout(self):
        """自定义默认超时。"""
        custom_engine = ClarifyEngine(default_timeout=300)
        req = custom_engine.ask("测试")
        assert req.timeout == 300

    def test_timeout_check_finds_expired(self, engine):
        """timeout_check 发现过期请求。"""
        req = engine.ask("过期测试", timeout=1)
        time.sleep(1.5)

        timed_out = engine.timeout_check()
        assert req.request_id in timed_out
        assert engine.pending_count == 0

    def test_timeout_check_no_effect_on_fresh(self, engine):
        """timeout_check 不影響未过期请求。"""
        req = engine.ask("新鲜请求", timeout=600)
        timed_out = engine.timeout_check()
        assert len(timed_out) == 0
        assert engine.pending_count == 1

    def test_timeout_check_multiple_expired(self, engine):
        """超时检查多个过期请求。"""
        req1 = engine.ask("过期1", timeout=1)
        req2 = engine.ask("过期2", timeout=1)
        req3 = engine.ask("新鲜", timeout=600)
        time.sleep(1.5)

        timed_out = engine.timeout_check()
        assert req1.request_id in timed_out
        assert req2.request_id in timed_out
        assert req3.request_id not in timed_out
        assert engine.pending_count == 1  # 只剩 req3

    def test_timeout_after_respond_ignored(self, engine):
        """已响应的请求超时检查忽略。"""
        req = engine.ask("测试", timeout=1)
        engine.respond(req.request_id, "已回答")
        time.sleep(0.1)

        timed_out = engine.timeout_check()
        assert req.request_id not in timed_out


# ============================================================================
# 5. TestInputHandler — 输入处理器
# ============================================================================

class TestInputHandler:
    """输入处理器测试。"""

    def test_register_handler(self, engine):
        """注册 handler。"""
        def my_handler(question, choices):
            return "自动回答", 0

        engine.register_input_handler("my_handler", my_handler)
        assert "my_handler" in engine._input_handlers

    def test_unregister_handler(self, engine):
        """注销 handler。"""
        engine.register_input_handler("temp", lambda q, c: ("a", 0))
        engine.unregister_input_handler("temp")
        assert "temp" not in engine._input_handlers

    def test_unregister_nonexistent(self, engine):
        """注销不存在的 handler 不报错。"""
        engine.unregister_input_handler("not_exist")

    def test_auto_resolve_with_handler(self, engine):
        """auto_resolve 调用 handler。"""
        def auto_answer(question, choices):
            return "自动填写", 0

        engine.register_input_handler("auto", auto_answer)
        req = engine.ask("测试自动解析", choices=["A", "B"])

        response = engine.auto_resolve(req.request_id, handler_name="auto")
        assert response.status == STATUS_ANSWERED
        assert response.answer == "自动填写"

    def test_auto_resolve_with_direct_handler(self, engine):
        """auto_resolve 直接传入 handler。"""
        def direct_handler(question, choices):
            return choices[1] if choices else "无选项", 1

        req = engine.ask("选择", choices=["第一项", "第二项"])
        response = engine.auto_resolve(req.request_id, handler=direct_handler)

        assert response.status == STATUS_ANSWERED
        assert response.choice_index == 1
        assert response.answer == "第二项"

    def test_auto_resolve_handler_returns_custom(self, engine):
        """handler 返回自定义文本。"""
        def custom_handler(question, choices):
            return "完全自定义", -1

        engine.register_input_handler("custom", custom_handler)
        req = engine.ask("开放问题")

        response = engine.auto_resolve(req.request_id, handler_name="custom")
        assert response.answer == "完全自定义"
        assert response.choice_index == -1

    def test_auto_resolve_no_handler_raises(self, engine):
        """未提供 handler 报错。"""
        req = engine.ask("测试")
        with pytest.raises(ValueError, match="需要提供"):
            engine.auto_resolve(req.request_id)

    def test_auto_resolve_handler_not_found(self, engine):
        """handler 不存在报错。"""
        req = engine.ask("测试")
        with pytest.raises(ValueError, match="未找到"):
            engine.auto_resolve(req.request_id, handler_name="no_such")

    def test_handler_receives_question_and_choices(self, engine):
        """handler 收到正确的参数。"""
        received = {}

        def capture_handler(question, choices):
            received["question"] = question
            received["choices"] = choices
            return "ok", 0

        engine.register_input_handler("capture", capture_handler)
        req = engine.ask("捕获测试", choices=["X", "Y"])
        engine.auto_resolve(req.request_id, handler_name="capture")

        assert received["question"] == "捕获测试"
        assert received["choices"] == ["X", "Y"]


# ============================================================================
# 6. TestClarifyTool — 工具接口
# ============================================================================

class TestClarifyTool:
    """ClarifyTool 工具接口测试。"""

    def test_ask_creates_request(self, tool):
        """ask 创建请求。"""
        result = tool.execute({
            "action": "ask",
            "question": "测试工具",
        })
        assert result["status"] == "pending"
        assert result["question"] == "测试工具"
        assert "request_id" in result

    def test_ask_multiple_choice_mode(self, tool):
        """ask 多选项模式识别。"""
        result = tool.execute({
            "action": "ask",
            "question": "选语言",
            "choices": ["Python", "Rust"],
        })
        assert result["mode"] == "multiple_choice"

    def test_ask_open_ended_mode(self, tool):
        """ask 开放模式识别。"""
        result = tool.execute({
            "action": "ask",
            "question": "自由回答",
        })
        assert result["mode"] == "open_ended"

    def test_wait_gets_response(self, tool):
        """wait 获取响应。"""
        ask_result = tool.execute({
            "action": "ask",
            "question": "测试",
        })
        rid = ask_result["request_id"]

        # 直接响应
        tool.execute({
            "action": "respond",
            "request_id": rid,
            "answer": "工具回答",
        })

        wait_result = tool.execute({
            "action": "wait",
            "request_id": rid,
        })
        assert wait_result["status"] == "answered"
        assert wait_result["answer"] == "工具回答"

    def test_list_shows_pending(self, tool):
        """list 显示待处理请求。"""
        tool.execute({"action": "ask", "question": "待处理1"})
        tool.execute({"action": "ask", "question": "待处理2"})

        result = tool.execute({"action": "list"})
        assert len(result["pending"]) == 2

    def test_respond_submits_answer(self, tool):
        """respond 提交回答。"""
        ask_result = tool.execute({
            "action": "ask",
            "question": "选",
            "choices": ["A", "B", "C"],
        })
        respond_result = tool.execute({
            "action": "respond",
            "request_id": ask_result["request_id"],
            "answer": "B",
            "choice_index": 1,
        })
        assert respond_result["status"] == "answered"
        assert respond_result["choice_index"] == 1

    def test_cancel_request(self, tool):
        """cancel 取消请求。"""
        ask_result = tool.execute({"action": "ask", "question": "取消"})
        cancel_result = tool.execute({
            "action": "cancel",
            "request_id": ask_result["request_id"],
        })
        assert cancel_result["status"] == "cancelled"

    def test_status_pending(self, tool):
        """status 返回 pending 状态。"""
        ask_result = tool.execute({"action": "ask", "question": "状态测试"})
        status_result = tool.execute({
            "action": "status",
            "request_id": ask_result["request_id"],
        })
        assert status_result["status"] == "pending"
        assert status_result["question"] == "状态测试"

    def test_missing_action_error(self, tool):
        """缺少 action 报错。"""
        result = tool.execute({})
        assert result["status"] == "error"
        assert "缺少 action" in result["error"]

    def test_missing_question_error(self, tool):
        """ask 缺少 question 报错。"""
        result = tool.execute({"action": "ask"})
        assert result["status"] == "error"
        assert "question" in result["error"]

    def test_too_many_choices_error(self, tool):
        """choices 超限报错。"""
        result = tool.execute({
            "action": "ask",
            "question": "选",
            "choices": ["A", "B", "C", "D", "E"],
        })
        assert result["status"] == "error"
        assert "不能超过" in result["error"]

    def test_unknown_action_error(self, tool):
        """未知 action 报错。"""
        result = tool.execute({"action": "unknown"})
        assert result["status"] == "error"
        assert "未知操作" in result["error"]

    def test_status_after_response(self, tool):
        """响应后状态变为 answered。"""
        ask_result = tool.execute({"action": "ask", "question": "状态"})
        rid = ask_result["request_id"]
        tool.execute({
            "action": "respond",
            "request_id": rid,
            "answer": "已答",
        })
        status_result = tool.execute({
            "action": "status",
            "request_id": rid,
        })
        assert status_result["status"] == "answered"

    def test_list_returns_mode(self, tool):
        """list 返回包含模式信息。"""
        tool.execute({
            "action": "ask",
            "question": "模式测试",
            "choices": ["X"],
        })
        result = tool.execute({"action": "list"})
        assert result["pending"][0]["mode"] == "multiple_choice"

    def test_respond_missing_request_id(self, tool):
        """respond 缺少 request_id 报错。"""
        result = tool.execute({"action": "respond", "answer": "测试"})
        assert result["status"] == "error"
        assert "request_id" in result["error"]

    def test_wait_missing_request_id(self, tool):
        """wait 缺少 request_id 报错。"""
        result = tool.execute({"action": "wait"})
        assert result["status"] == "error"
        assert "request_id" in result["error"]


# ============================================================================
# 7. TestEdgeCases — 边界情况
# ============================================================================

class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_choices_list(self, engine):
        """空 choices 列表视为开放问题。"""
        req = engine.ask("测试", choices=[])
        assert req.mode() == MODE_OPEN_ENDED
        assert req.choices == []

    def test_special_characters_in_question(self, engine):
        """特殊字符问题文本。"""
        special = '问题: "你好" <script>alert(1)</script> & 测试\n\t'
        req = engine.ask(special)
        assert req.question == special

    def test_very_long_question(self, engine):
        """超长问题文本。"""
        long_question = "测" * 10000
        req = engine.ask(long_question)
        assert len(req.question) == 10000

    def test_concurrent_respond_race(self, engine):
        """并发 respond 竞态测试。"""
        req = engine.ask("竞态测试")
        request_id = req.request_id
        results = []
        errors = []

        def try_respond(index):
            try:
                r = engine.respond(request_id, f"回答 {index}")
                results.append(r)
            except ValueError:
                errors.append(index)

        threads = [threading.Thread(target=try_respond, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 只有一个成功响应,其余报错
        assert len(results) == 1
        assert results[0].status == STATUS_ANSWERED
        assert len(errors) == 9

    def test_zero_choices_select(self, engine):
        """零个选项时的选择。"""
        req = engine.ask("开放问题")
        response = engine.respond(req.request_id, "自由回答")
        assert response.choice_index == CUSTOM_CHOICE_INDEX
        assert response.answer == "自由回答"

    def test_choice_index_out_of_range(self, engine):
        """选择索引超出范围报错。"""
        req = engine.ask("选", choices=["A", "B"])
        with pytest.raises(ValueError, match="超出范围"):
            engine.respond(req.request_id, "选", choice_index=5)

    def test_unicode_choices(self, engine):
        """Unicode 选项。"""
        req = engine.ask("选择", choices=["日本語", "中文", "한국어", "🎉"])
        response = engine.respond(req.request_id, "", choice_index=3)
        assert response.answer == "🎉"

    def test_overwrite_handler(self, engine):
        """覆盖已有 handler。"""
        def handler1(q, c):
            return "v1", 0

        def handler2(q, c):
            return "v2", 0

        engine.register_input_handler("test", handler1)
        engine.register_input_handler("test", handler2)

        req = engine.ask("覆盖测试", choices=["X"])
        response = engine.auto_resolve(req.request_id, handler_name="test")
        assert response.answer == "v2"

    def test_wait_timeout_removes_from_pending(self, engine):
        """超时后请求从 pending 移除。"""
        req = engine.ask("超时移除", timeout=1)
        initial_count = engine.pending_count
        assert initial_count == 1

        engine.wait(req.request_id, timeout=1)
        assert engine.pending_count == 0
        assert engine.response_count == 1

    def test_multiple_waits_same_request(self, engine):
        """同一请求多次等待返回相同结果。"""
        req = engine.ask("多等待")
        engine.respond(req.request_id, "一次回答")

        r1 = engine.wait(req.request_id)
        r2 = engine.wait(req.request_id)
        assert r1 is not None
        assert r2 is not None
        assert r1.status == r2.status == STATUS_ANSWERED

    def test_auto_resolve_with_open_ended(self, engine):
        """auto_resolve 处理开放问题。"""
        def open_handler(question, choices):
            return "我的想法", None

        engine.register_input_handler("open", open_handler)
        req = engine.ask("请说说你的想法")
        response = engine.auto_resolve(req.request_id, handler_name="open")
        assert response.status == STATUS_ANSWERED
        assert response.answer == "我的想法"

    def test_engine_properties(self, engine):
        """引擎属性访问。"""
        assert engine.pending_count == 0
        assert engine.response_count == 0

        engine.ask("测试")
        assert engine.pending_count == 1

        engine.timeout_check()  # 不超时, pending 不变
        assert engine.pending_count == 1
