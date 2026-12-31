"""Tests for the standalone Rsamachar MCP server tools."""

import asyncio
import json

from app.article_service import ArticleService, normalize_article
from app.config import Settings
from app.database_service import DatabaseService
from app.mcp_server import create_mcp_server
from app.web_search import WebSearchResult, WebSearchService


class _StubArticleService(ArticleService):
    def __init__(self, settings: Settings, remote=None):
        super().__init__(settings)
        self._remote = remote or []

    async def get_live_articles(self, force_refresh: bool = False):
        return self._remote

    async def search_remote(self, search: str, limit: int = 10, offset: int = 0):
        return self._remote


class _StubDatabaseService(DatabaseService):
    def __init__(self, settings: Settings, articles=None):
        super().__init__(settings)
        self._articles = articles or []

    @property
    def is_configured(self) -> bool:
        return True

    async def search_articles(self, query: str, **kwargs):
        return self._articles

    async def get_articles(self, **kwargs):
        return self._articles

    async def health_check(self):
        return {"configured": True, "connected": True, "error": None}


class _StubWebSearchService(WebSearchService):
    def __init__(self, settings: Settings, results=None):
        super().__init__(settings)
        self._results = results or []

    async def search(self, query: str, language: str = "en", max_results=None):
        return self._results


def _extract_tool_payload(call_result) -> dict:
    # FastMCP.call_tool returns (content_blocks, structured_dict) or list[TextContent]
    if isinstance(call_result, tuple) and len(call_result) == 2 and isinstance(call_result[1], dict):
        return call_result[1]
    blocks = call_result[0] if isinstance(call_result, tuple) else call_result
    return json.loads(blocks[0].text)


def test_mcp_server_registers_expected_tools():
    mcp = create_mcp_server(Settings(_env_file=None))
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert {
        "get_news_data",
        "call_rsamachar_api",
        "query_database",
        "google_search",
        "pipeline_status",
    } <= names


def test_mcp_get_news_data_follows_api_then_db_then_google():
    settings = Settings(_env_file=None, serper_api_key="serper-key")

    # 1. API miss -> Database hit
    db_art = normalize_article(
        {
            "id": 501,
            "title": "Budget Session Updates",
            "description": "<p>Finance Minister presented key budget updates in Parliament.</p>",
            "full_url": "https://rsamachar.com/business/news/budget-session",
            "category": {"name": "बिजनेस", "slug": "business"},
        }
    )
    mcp_db = create_mcp_server(
        settings=settings,
        article_service=_StubArticleService(settings, remote=[]),
        database_service=_StubDatabaseService(settings, articles=[db_art]),
        web_search_service=_StubWebSearchService(
            settings,
            results=[WebSearchResult(title="Web", url="https://example.com", snippet="Web")],
        ),
    )
    res_db = _extract_tool_payload(
        asyncio.run(mcp_db.call_tool("get_news_data", {"query": "budget session Parliament"}))
    )
    assert res_db["source_used"] == "database"
    assert res_db["count"] == 1
    assert res_db["results"][0]["id"] == 501

    # 2. API miss + Database miss -> Serper Google Search hit
    mcp_google = create_mcp_server(
        settings=settings,
        article_service=_StubArticleService(settings, remote=[]),
        database_service=_StubDatabaseService(settings, articles=[]),
        web_search_service=_StubWebSearchService(
            settings,
            results=[
                WebSearchResult(
                    title="Live Nifty 50 Index Today",
                    url="https://example.com/nifty",
                    snippet="Nifty 50 trading at 24,500 today.",
                    source="Google Search",
                )
            ],
        ),
    )
    res_google = _extract_tool_payload(
        asyncio.run(mcp_google.call_tool("get_news_data", {"query": "Nifty 50 index today"}))
    )
    assert res_google["source_used"] == "google_search"
    assert res_google["count"] == 1
    assert "24,500" in res_google["results"][0]["summary"]
    assert [a["tier"] for a in res_google["attempts"]] == ["api", "database", "google_search"]

    # 3. pipeline_status & individual tier tools
    status = _extract_tool_payload(asyncio.run(mcp_google.call_tool("pipeline_status", {})))
    assert status["order"] == ["api", "database", "google_search"]
    assert status["database"]["connected"] is True
    assert status["google_search"]["configured"] is True

    google_direct = _extract_tool_payload(
        asyncio.run(mcp_google.call_tool("google_search", {"query": "Nifty 50"}))
    )
    assert google_direct["source_used"] == "google_search"
    assert google_direct["count"] == 1
