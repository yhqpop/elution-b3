"""Elution 网络工具包装器 — Web Tool Wrappers.

对标 Hermes web_search/web_extract/web_summarize 工具,
作为 agent tool 包装器暴露给模型调用.

核心设计:
1. 统一入口: execute(params) 接收参数,路由到底层工具
2. 标准化返回: 统一的返回格式
3. 参数校验: 对各参数做完整性校验
4. 错误处理: 统一返回 {error, message} 格式
5. 兼容层: 复用 src/tools/web_search.py 和 src/tools/web_fetch.py 的底层实现

工具类:
    WebSearchTool — 网络搜索工具
    WebExtractTool — 网页内容提取工具
    WebSummarizeTool — 网页摘要工具
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ============================================================================
# WebSearchTool — 网络搜索工具包装器
# ============================================================================


class WebSearchTool:
    """网络搜索工具包装器.

    封装底层 Web 搜索引擎,提供标准化的 execute() 接口.

    Args:
        engine: 底层搜索引擎 (可选). 未提供时自动创建 WebSearchTool 实例.

    示例:
        tool = WebSearchTool()
        result = tool.execute({"query": "Python 教程"})

        # 自定义引擎
        from src.tools.web_search import WebSearchTool as SearchEngine
        engine = SearchEngine(timeout=30.0)
        tool = WebSearchTool(engine=engine)
    """

    def __init__(self, engine: Any = None):
        """初始化搜索工具包装器.

        Args:
            engine: 底层搜索引擎实例. 未提供时延迟创建.
        """
        self._engine = engine
        self._lazy_engine: Any = None

    def _get_engine(self) -> Any:
        """获取底层搜索引擎,延迟初始化.

        Returns:
            底层搜索引擎实例
        """
        if self._engine:
            return self._engine

        if self._lazy_engine is None:
            from src.tools.web_search import WebSearchTool as SearchEngine

            self._lazy_engine = SearchEngine()

        return self._lazy_engine

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行网络搜索.

        Args:
            params: 搜索参数字典
                   query: 搜索查询字符串 (必需)
                   max_results / limit / num_results: 返回结果数量 (可选,默认 5)

        Returns:
            搜索结果字典:
            成功: {"status": "completed", "query": "...", "results": [...], "count": N}
            错误: {"status": "error", "error": "..."}
        """
        query = params.get("query", params.get("q", ""))
        max_results = params.get("max_results", params.get("limit", params.get("num_results", 5)))

        # 参数校验
        if not query or not str(query).strip():
            return self._error("缺少必需参数: 'query' 不能为空")

        query = str(query).strip()
        max_results = max(1, min(int(max_results), 15))

        try:
            engine = self._get_engine()
            results = engine.search(query, num_results=max_results)

            # 标准化返回格式
            web_results = []
            for i, hit in enumerate(results):
                web_results.append(
                    {
                        "title": hit.get("title", ""),
                        "url": hit.get("url", ""),
                        "snippet": hit.get("snippet", hit.get("description", "")),
                        "position": i + 1,
                    }
                )

            return {
                "status": "completed",
                "query": query,
                "results": web_results,
                "count": len(web_results),
            }

        except ValueError as e:
            return self._error(str(e))
        except RuntimeError as e:
            return self._error(str(e))
        except Exception as e:
            logger.error("WebSearchTool 执行异常: %s", e, exc_info=True)
            return self._error(f"搜索执行失败: {e}")

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """直接调用搜索方法 (便捷接口).

        Args:
            query: 搜索查询字符串
            max_results: 返回结果数量 (默认 5, 最大 15)

        Returns:
            搜索结果列表
        """
        return self._get_engine().search(query, num_results=max_results)

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        return {
            "status": "error",
            "error": message,
        }


# ============================================================================
# WebExtractTool — 网页内容提取工具包装器
# ============================================================================


class WebExtractTool:
    """网页内容提取工具包装器.

    封装底层 Web 抓取引擎,提供标准化的 execute() 接口.
    支持批量提取多个 URL 的内容.

    Args:
        engine: 底层抓取引擎 (可选). 未提供时自动创建 WebFetchTool 实例.

    示例:
        tool = WebExtractTool()
        result = tool.execute({"urls": ["https://example.com"]})
    """

    def __init__(self, engine: Any = None):
        """初始化提取工具包装器.

        Args:
            engine: 底层抓取引擎实例. 未提供时延迟创建.
        """
        self._engine = engine
        self._lazy_engine: Any = None

    def _get_engine(self) -> Any:
        """获取底层抓取引擎,延迟初始化.

        Returns:
            底层抓取引擎实例
        """
        if self._engine:
            return self._engine

        if self._lazy_engine is None:
            from src.tools.web_fetch import WebFetchTool as FetchEngine

            self._lazy_engine = FetchEngine()

        return self._lazy_engine

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """提取网页内容.

        Args:
            params: 提取参数字典
                   urls: URL 列表或单个 URL 字符串 (必需)
                   max_length: 最大内容长度 (可选,默认 10000)
                   timeout: 超时秒数 (可选)

        Returns:
            提取结果字典:
            成功: {"status": "completed", "results": [...], "count": N}
            错误: {"status": "error", "error": "..."}
        """
        urls = params.get("urls", [])
        max_length = params.get("max_length", 10000)
        timeout = params.get("timeout")

        # 参数校验
        if not urls:
            return self._error("缺少必需参数: 'urls' 不能为空")

        # 统一为列表格式
        if isinstance(urls, str):
            urls = [urls]

        urls = [url.strip() for url in urls if url and str(url).strip()]

        if not urls:
            return self._error("'urls' 列表为空或全为空白")

        # 最多处理 5 个 URL
        if len(urls) > 5:
            logger.warning("URL 数量超过 5 个,仅处理前 5 个")
            urls = urls[:5]

        try:
            engine = self._get_engine()

            # 如果设置了超时,重新创建引擎
            if timeout:
                from src.tools.web_fetch import WebFetchTool as FetchEngine

                engine = FetchEngine(timeout=timeout, max_length=max_length)

            results = []
            for url in urls:
                try:
                    result = engine.fetch(url, max_length=max_length)
                    results.append(
                        {
                            "url": result.get("url", url),
                            "title": result.get("title", ""),
                            "content": result.get("content", ""),
                            "length": result.get("length", 0),
                        }
                    )
                except Exception as e:
                    results.append(
                        {
                            "url": url,
                            "error": str(e),
                        }
                    )

            return {
                "status": "completed",
                "results": results,
                "count": len(results),
            }

        except Exception as e:
            logger.error("WebExtractTool 执行异常: %s", e, exc_info=True)
            return self._error(f"提取执行失败: {e}")

    def extract(self, url: str) -> Dict[str, Any]:
        """提取单个 URL 内容 (便捷接口).

        Args:
            url: 要提取的 URL

        Returns:
            提取结果字典
        """
        return self._get_engine().fetch(url)

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        return {
            "status": "error",
            "error": message,
        }


# ============================================================================
# WebSummarizeTool — 网页摘要工具包装器
# ============================================================================


class WebSummarizeTool:
    """网页摘要工具包装器.

    先提取网页内容,然后生成摘要.
    目前使用启发式摘要算法,后续可对接 LLM 生成更高质量的摘要.

    Args:
        extract_tool: 网页提取工具 (可选). 未提供时自动创建.

    示例:
        tool = WebSummarizeTool()
        result = tool.execute({"urls": ["https://example.com"]})
    """

    # 摘要最大长度
    MAX_SUMMARY_LENGTH = 500

    # 摘要最小段落长度
    MIN_SENTENCE_LENGTH = 20

    def __init__(self, extract_tool: Optional[WebExtractTool] = None):
        """初始化摘要工具包装器.

        Args:
            extract_tool: 网页提取工具实例. 未提供时延迟创建.
        """
        self._extract_tool = extract_tool

    def _get_extract_tool(self) -> WebExtractTool:
        """获取提取工具,延迟初始化.

        Returns:
            WebExtractTool 实例
        """
        if self._extract_tool is None:
            self._extract_tool = WebExtractTool()
        return self._extract_tool

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """生成网页摘要.

        Args:
            params: 摘要参数字典
                   urls: URL 列表或单个 URL 字符串 (必需)
                   max_length: 提取内容的最大长度 (可选,默认 5000)
                   summary_length: 摘要最大长度 (可选,默认 500)

        Returns:
            摘要结果字典:
            成功: {"status": "completed", "results": [...], "count": N}
            错误: {"status": "error", "error": "..."}
        """
        urls = params.get("urls", [])
        max_length = params.get("max_length", 5000)
        summary_length = params.get("summary_length", self.MAX_SUMMARY_LENGTH)

        # 参数校验
        if not urls:
            return self._error("缺少必需参数: 'urls' 不能为空")

        # 统一为列表格式
        if isinstance(urls, str):
            urls = [urls]

        urls = [url.strip() for url in urls if url and str(url).strip()]

        if not urls:
            return self._error("'urls' 列表为空或全为空白")

        # 先提取内容
        extract_result = self._get_extract_tool().execute(
            {"urls": urls, "max_length": max_length}
        )

        if extract_result.get("status") == "error":
            return extract_result

        # 对每个提取结果生成摘要
        results = []
        for extracted in extract_result.get("results", []):
            url = extracted.get("url", "")
            title = extracted.get("title", "")
            content = extracted.get("content", "")

            if extracted.get("error"):
                results.append(
                    {
                        "url": url,
                        "title": title,
                        "summary": "",
                        "error": extracted["error"],
                    }
                )
                continue

            summary = self._summarize_text(content, summary_length)

            results.append(
                {
                    "url": url,
                    "title": title,
                    "summary": summary,
                    "original_length": extracted.get("length", len(content)),
                    "summary_length": len(summary),
                }
            )

        return {
            "status": "completed",
            "results": results,
            "count": len(results),
        }

    def _summarize_text(self, text: str, max_length: int) -> str:
        """对文本生成摘要.

        使用启发式方法:提取前几个完整句子作为摘要.

        Args:
            text: 原始文本
            max_length: 摘要最大长度

        Returns:
            摘要文本
        """
        if not text:
            return ""

        # 按句子分割
        sentences = self._split_sentences(text)

        if not sentences:
            return text[:max_length]

        # 累积句子直到达到最大长度
        summary_parts = []
        total_length = 0

        for sentence in sentences:
            # 跳过过短的"句子"
            if len(sentence.strip()) < self.MIN_SENTENCE_LENGTH:
                continue

            if total_length + len(sentence) > max_length:
                break

            summary_parts.append(sentence.strip())
            total_length += len(sentence)

        if not summary_parts:
            # 如果句子太短,直接截断
            return text[:max_length]

        summary = " ".join(summary_parts)

        if len(summary) > max_length:
            summary = summary[:max_length].rsplit(" ", 1)[0]

        return summary + "..." if len(text) > max_length else summary

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """将文本按句子分割.

        支持中英文句号、问号、感叹号等分隔符.

        Args:
            text: 原始文本

        Returns:
            句子列表
        """
        import re

        # 按句子结束符分割
        sentences = re.split(r'(?<=[.!?。！？\n])\s*', text)

        # 过滤空字符串
        return [s.strip() for s in sentences if s.strip()]

    def summarize(self, text: str, max_length: int = 500) -> str:
        """直接对文本生成摘要 (便捷接口).

        Args:
            text: 原始文本
            max_length: 摘要最大长度 (默认 500)

        Returns:
            摘要文本
        """
        return self._summarize_text(text, max_length)

    @staticmethod
    def _error(message: str) -> Dict[str, Any]:
        """构建错误结果.

        Args:
            message: 错误信息

        Returns:
            错误结果字典
        """
        return {
            "status": "error",
            "error": message,
        }
