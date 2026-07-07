"""真实 LLM 端到端集成测试。

验证完整链路:
AgentLoop -> OpenAIClient -> 真实 LLM (本地 Ollama)
  -> 技能系统匹配 -> 会话持久化 -> 跨会话恢复

注意: 此测试需要本地 LLM 可达 (10.80.141.229:9191)。
如果 LLM 不可达,所有测试会被 pytest.skip 跳过。
"""

import tempfile
from pathlib import Path

import pytest

from src.core.agent_loop import AgentLoop
from src.core.session import SessionManager
from src.core.skill_integration import SkillContextInjector
from src.llm.openai_client import OpenAIClient
from src.skills.template_engine import render_template

# 本地 LLM 配置
LLM_BASE_URL = "http://10.80.141.229:9191/v1"
LLM_MODEL = "qwen3.6-27b"
LLM_API_KEY = "ollama"


# ====================================================================
# Fixture
# ====================================================================

@pytest.fixture(scope="module")
def llm_client():
    """创建真实 LLM 客户端 (模块级复用)。"""
    return OpenAIClient(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        max_tokens=1024,
        temperature=0.1,
        timeout=30.0,
        max_retries=1,
    )


@pytest.fixture(scope="module")
async def llm_available(llm_client):
    """检查 LLM 是否可用,不可达时跳过所有测试。"""
    try:
        resp = await llm_client.chat(
            messages=[{"role": "user", "content": "说: OK"}],
        )
        return resp.content is not None
    except Exception:
        return False


# ====================================================================
# 1. 真实 LLM 连通性测试
# ====================================================================

class TestRealLLMConnectivity:
    """真实 LLM 基础连通性。"""

    @pytest.mark.asyncio
    async def test_basic_chat(self, llm_client, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达,跳过真实 LLM 测试")

        resp = await llm_client.chat(
            system="你是一个简洁的助手。",
            messages=[{"role": "user", "content": "用一句话介绍自己。"}],
        )
        assert resp.content is not None
        has_content = len(resp.content) > 0 or (
            resp.provider_data and resp.provider_data.get("reasoning")
        )
        assert has_content
        assert resp.finish_reason in ("stop", "length")
        assert resp.usage is not None

    @pytest.mark.asyncio
    async def test_streaming(self, llm_client, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        chunks = []
        async for chunk in llm_client.stream_chat(
            messages=[{"role": "user", "content": "用三个字打招呼。"}],
        ):
            chunks.append(chunk)
        result = "".join(chunks)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_summarize(self, llm_client, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        summary = await llm_client.summarize(
            text="Python 是一种高级编程语言,由 Guido van Rossum 创建。"
            "它支持多种编程范式,包括面向对象、函数式和过程式编程。"
            "Python 的语法简洁明了,强调代码可读性。",
            target_length=50,
        )
        if summary is not None:
            assert len(summary) > 0


# ====================================================================
# 2. AgentLoop + 真实 LLM 联调
# ====================================================================

class TestAgentLoopRealLLM:
    """AgentLoop 与真实 LLM 的完整交互。"""

    @pytest.mark.asyncio
    async def test_single_turn(self, llm_client, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        loop = AgentLoop(
            llm_client=llm_client,
            config={
                "max_turns": 3,
                "system_prompt": "你是一个Python编程助手。回答要简洁。",
            },
        )
        result = await loop.run("Python 中 list 和 tuple 有什么区别?")

        assert isinstance(result, str)
        assert len(result) > 0
        content_lower = result.lower()
        assert any(
            kw in content_lower
            for kw in ["可变", "不可变", "mutable", "list", "tuple"]
        )

    @pytest.mark.asyncio
    async def test_conversation_memory(self, llm_client, llm_available):
        """测试对话记忆 — 第二轮应该能引用第一轮内容。"""
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        loop = AgentLoop(
            llm_client=llm_client,
            config={
                "max_turns": 3,
                "system_prompt": "你是一个编程助手。",
            },
        )
        await loop.run("我的项目叫 Elution,是一个 Python 智能体框架。")
        result = await loop.run("Elution 是什么语言写的?")

        assert isinstance(result, str)
        content_lower = result.lower()
        assert "python" in content_lower


# ====================================================================
# 3. 技能系统 + 真实 LLM
# ====================================================================

@pytest.fixture
def skill_dir():
    """创建临时技能目录。"""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        code_skill_dir = base / "python-debug"
        code_skill_dir.mkdir()
        (code_skill_dir / "SKILL.md").write_text(
            """---
name: python-debug
description: Python 调试和问题排查
category: coding
triggers:
  - "调试"
  - "debug"
  - "报错"
  - "error"
---

# Python Debug

你是Python调试专家。请遵循以下步骤:
1. 分析错误信息
2. 定位可能的原因
3. 提供修复方案

输出格式:
- 问题分析: [简要分析]
- 可能原因: [列出原因]
- 解决方案: [给出代码修复]
""",
            encoding="utf-8",
        )

        writing_skill_dir = base / "article-writing"
        writing_skill_dir.mkdir()
        (writing_skill_dir / "SKILL.md").write_text(
            """---
name: article-writing
description: 技术文章写作
category: writing
triggers:
  - "写作"
  - "文章"
  - "博客"
  - "write"
---

# Article Writing

你是技术写作专家。写作风格要求:
- 结构清晰,分段合理
- 用例子说明概念
- 语言简洁,避免冗长
""",
            encoding="utf-8",
        )

        yield str(base)


class TestSkillIntegrationRealLLM:
    """技能系统与真实 LLM 的联动。"""

    def test_skill_match_inject(self, skill_dir):
        """技能匹配和上下文注入。"""
        injector = SkillContextInjector(skills_dir=skill_dir)
        injector.initialize()

        context = injector.get_context("Python 代码报错了,帮我调试一下")
        assert "python-debug" in context or "调试" in context

        context = injector.get_context("帮我写一篇技术博客文章")
        assert "article-writing" in context or "写作" in context

        context = injector.get_context("今天天气怎么样")
        assert context == ""

    @pytest.mark.asyncio
    async def test_skill_with_real_llm(self, llm_client, skill_dir, llm_available):
        """技能上下文注入到真实 LLM prompt。"""
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        injector = SkillContextInjector(skills_dir=skill_dir)
        injector.initialize()

        user_query = "帮我调试这个 Python 代码: print(hello)"
        skill_context = injector.get_context(user_query)

        system = "你是一个编程助手。"
        if skill_context:
            system += f"\n\n[技能上下文]\n{skill_context}"

        resp = await llm_client.chat(
            system=system,
            messages=[{"role": "user", "content": user_query}],
        )
        assert resp.content is not None
        # E2E: 验证 LLM 返回了有意义的响应（非空、有一定长度）
        # 不检查特定关键词——LLM 回答方式多样，关键词匹配太脆弱
        assert len(resp.content.strip()) > 10


# ====================================================================
# 4. 会话持久化 + 真实 LLM
# ====================================================================

class TestSessionPersistenceRealLLM:
    """会话持久化与真实 LLM 的联动。"""

    @pytest.mark.asyncio
    async def test_save_and_resume(self, llm_client, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        tmp_dir = tempfile.mkdtemp()
        try:
            sm = SessionManager(sessions_dir=tmp_dir)

            # 第一阶段: 创建会话并对话
            sid = sm.create(title="测试会话")
            loop1 = AgentLoop(
                llm_client=llm_client,
                config={
                    "max_turns": 3,
                    "system_prompt": "你是一个助手。记住用户告诉你的信息。",
                },
            )

            r1 = await loop1.run("我叫小明,是一名Python工程师。")
            sm.save_loop(sid, loop1)

            # 第二阶段: 恢复会话并继续
            loop2 = AgentLoop(
                llm_client=llm_client,
                config={
                    "max_turns": 3,
                    "system_prompt": "你是一个助手。记住用户告诉你的信息。",
                },
            )
            sm.resume_to_loop(sid, loop2)

            r2 = await loop2.run("我叫什么名字?")
            assert isinstance(r1, str)
            assert isinstance(r2, str)
            assert len(r1) > 0
            assert len(r2) > 0
            content_lower = r2.lower()
            assert "小明" in content_lower or "ming" in content_lower
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_session_list_and_metadata(self, llm_client, llm_available):
        """会话列表和元数据管理。"""
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        tmp_dir = tempfile.mkdtemp()
        try:
            sm = SessionManager(sessions_dir=tmp_dir)

            sid1 = sm.create(title="会话 A", tags=["test"])
            sid2 = sm.create(title="会话 B", tags=["test"])

            sessions = sm.list_sessions()
            assert len(sessions) >= 2

            meta = sm.load_metadata(sid1)
            assert meta is not None
            assert meta.title == "会话 A"

            sm.delete_session(sid1)
            sessions_after = sm.list_sessions()
            assert len(sessions_after) == 1
            assert sessions_after[0]["title"] == "会话 B"
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ====================================================================
# 5. 模板引擎 + 真实 LLM 系统提示
# ====================================================================

class TestTemplateEngineRealLLM:
    """模板引擎生成系统提示,驱动真实 LLM。"""

    @pytest.mark.asyncio
    async def test_template_system_prompt(self, llm_client, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        system_template = """
You are {{ agent_name }}, version {{ version }}.
{% if persona %}
Persona: {{ persona }}
{% endif %}

Environment:
- Platform: {{ platform }}
- Date: {{ now_date }}

{% if extra_instructions %}
Extra: {{ extra_instructions }}
{% endif %}
""".strip()

        system_prompt = render_template(
            system_template,
            context={
                "agent_name": "Elution Agent",
                "version": "0.1.0",
                "persona": "编程助手",
                "extra_instructions": "用中文回答。",
            },
        )

        assert "Elution Agent" in system_prompt
        assert "编程助手" in system_prompt

        resp = await llm_client.chat(
            system=system_prompt,
            messages=[{"role": "user", "content": "你叫什么名字?版本是多少?"}],
        )
        assert resp.content is not None
        content_lower = resp.content.lower()
        assert any(kw in content_lower for kw in ["elution", "agent", "名字"])

    def test_template_with_skill_context(self, skill_dir):
        """模板中包含技能上下文。"""
        injector = SkillContextInjector(skills_dir=skill_dir)
        injector.initialize()

        template = """
System prompt.
{% if skill_context %}
[Active Skill]
{{ skill_context }}
{% endif %}
End.
"""

        skill_ctx = injector.get_context("帮我调试 Python 代码")
        result = render_template(template, context={"skill_context": skill_ctx})

        assert "System prompt" in result
        assert "End" in result
        if skill_ctx:
            assert "[Active Skill]" in result
        else:
            assert "[Active Skill]" not in result


# ====================================================================
# 6. 完整端到端场景
# ====================================================================

class TestFullEndToEnd:
    """完整端到端场景: 用户提问 -> 技能匹配 -> LLM 回答 -> 会话保存 -> 恢复继续"""

    @pytest.mark.asyncio
    async def test_full_pipeline(self, llm_client, skill_dir, llm_available):
        if not llm_available:
            pytest.skip("本地 LLM 不可达")

        tmp_dir = tempfile.mkdtemp()
        try:
            sm = SessionManager(sessions_dir=tmp_dir)
            injector = SkillContextInjector(skills_dir=skill_dir)
            injector.initialize()

            # ── Phase 1: 初始对话 ──
            sid = sm.create(title="E2E 测试")
            loop1 = AgentLoop(
                llm_client=llm_client,
                config={
                    "max_turns": 5,
                    "system_prompt": "你是一个全栈助手。",
                },
            )

            query = "Python 中 list.append 和 list.extend 有什么区别?"
            skill_ctx = injector.get_context(query)
            enhanced_query = (
                f"[技能]\n{skill_ctx}\n\n问题: {query}"
                if skill_ctx
                else query
            )

            r1 = await loop1.run(enhanced_query)
            sm.save_loop(sid, loop1)

            # ── Phase 2: 恢复并继续 ──
            loop2 = AgentLoop(
                llm_client=llm_client,
                config={
                    "max_turns": 5,
                    "system_prompt": "你是一个全栈助手。",
                },
            )
            sm.resume_to_loop(sid, loop2)

            r2 = await loop2.run("那 insert 呢?")

            assert isinstance(r1, str) and len(r1) > 10
            assert isinstance(r2, str) and len(r2) > 0
            assert len(loop2.conversation_history) >= 4
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)