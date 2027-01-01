"""Standalone Python MCP (Model Context Protocol) server for Rsamachar 3-tier data retrieval.

Execution order for `get_news_data`:
1. Rsamachar Live API (`RSAMACHAR_API_URL`)
2. MySQL / MariaDB Database (`MYSQL_*` / `MYSQL_URL`)
3. Serper.dev Google Search API (`SERPER_API_KEY`)
"""

from __future__ import annotations

import argparse
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.article_service import ArticleService
from app.config import Settings, get_settings
from app.data_pipeline import DataPipelineService
from app.database_service import DatabaseService
from app.models import Article
from app.search_engine import ArticleSearchEngine, LanguageCode, detect_intent, detect_language
from app.web_search import WebSearchService


def _serialize_article(article: Article, source_tier: str) -> dict[str, Any]:
    """Convert an Article object into a JSON-serializable MCP result dictionary."""
    return {
        "id": article.id,
        "title": article.title,
        "summary": article.summary,
        "content": article.clean_text or article.summary,
        "url": article.full_url,
        "category": {
            "name": article.category.name,
            "slug": article.category.slug,
        },
        "is_breaking": article.is_breaking,
        "is_live_blog": article.is_live_blog,
        "live_status": article.live_status,
        "source_tier": source_tier,
    }


def _normalize_language(language: str) -> LanguageCode:
    if language in {"hi", "en", "hinglish"}:
        return language  # type: ignore[return-value]
    return "en"


def create_mcp_server(
    settings: Settings | None = None,
    article_service: ArticleService | None = None,
    database_service: DatabaseService | None = None,
    web_search_service: WebSearchService | None = None,
    data_pipeline: DataPipelineService | None = None,
    host: str = "127.0.0.1",
    port: int = 8001,
) -> FastMCP:
    """Create and configure the Rsamachar MCP server with 3-tier fallback tools."""
    cfg = settings or get_settings()
    art_svc = article_service or ArticleService(cfg)
    db_svc = database_service or DatabaseService(cfg)
    web_svc = web_search_service or WebSearchService(cfg)
    search_engine = ArticleSearchEngine()
    pipeline = data_pipeline or DataPipelineService(
        settings=cfg,
        article_service=art_svc,
        database_service=db_svc,
        web_search_service=web_svc,
        search_engine=search_engine,
    )

    mcp = FastMCP(
        name="rsamachar-data-pipeline",
        instructions=(
            "Rsamachar data retrieval server. Use `get_news_data` to fetch news or factual data "
            "using the 3-step fallback chain: (1) Rsamachar API -> (2) MySQL Database -> (3) Serper Google Search API."
        ),
        host=host,
        port=port,
    )

    @mcp.tool()
    async def get_news_data(
        query: str,
        category: str | None = None,
        limit: int = 4,
        language: str = "auto",
    ) -> dict[str, Any]:
        """Fetch data using the 3-tier fallback: 1) Rsamachar API -> 2) MySQL Database -> 3) Serper Google Search API.

        Args:
            query: Topic, question, or search keywords (Hindi, English, or Hinglish).
            category: Optional category slug filter (e.g. 'national', 'politics', 'business', 'sports').
            limit: Maximum number of results to return (1 to 20).
            language: Language hint ('auto', 'hi', 'en', or 'hinglish').
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return {
                "query": query,
                "source_used": "none",
                "source_label": "none",
                "count": 0,
                "attempts": [],
                "results": [],
                "error": "Query must not be empty.",
            }

        clamped_limit = max(1, min(int(limit), 20))
        lang_override = language if language in {"auto", "hi", "en", "hinglish"} else "auto"
        detected_lang = detect_language(cleaned_query, override=lang_override)  # type: ignore[arg-type]
        intent, target_cat = detect_intent(cleaned_query, category_filter=category)
        if intent in {"greeting", "help"}:
            intent = "search"

        result = await pipeline.retrieve(
            query=cleaned_query,
            intent=intent,
            language=detected_lang,
            target_category=target_cat,
            top_k=clamped_limit,
            allow_sample_fallback=False,
            allow_google_search=True,
        )

        serialized = [_serialize_article(art, result.tier) for art in result.articles]
        return {
            "query": cleaned_query,
            "detected_language": detected_lang,
            "intent": intent,
            "source_used": result.tier,
            "source_label": result.source,
            "count": len(serialized),
            "attempts": [att.to_dict() for att in result.attempts],
            "results": serialized,
        }

    @mcp.tool()
    async def call_rsamachar_api(
        query: str = "",
        category: str | None = None,
        breaking: bool = False,
        live: bool = False,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1 tool: Fetch or search articles directly from the Rsamachar Live API."""
        clamped_limit = max(1, min(int(limit), 50))
        search_term = query.strip()

        if search_term:
            articles = await art_svc.search_remote(search=search_term, limit=clamped_limit, offset=0)
        else:
            articles = await art_svc.get_live_articles(force_refresh=True)

        filtered = [
            art
            for art in articles
            if (not category or art.category.slug.lower() == category.strip().lower())
            and (not breaking or art.is_breaking)
            and (not live or art.is_live_blog)
        ][:clamped_limit]

        return {
            "source_used": "api" if filtered else "none",
            "count": len(filtered),
            "results": [_serialize_article(art, "api") for art in filtered],
        }

    @mcp.tool()
    async def query_database(
        query: str = "",
        category: str | None = None,
        breaking: bool = False,
        live: bool = False,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 2 tool: Query articles directly from the configured MySQL/MariaDB database."""
        clamped_limit = max(1, min(int(limit), 50))
        if not db_svc.is_configured:
            return {
                "source_used": "none",
                "configured": False,
                "count": 0,
                "results": [],
                "error": "MySQL database is not configured in .env.",
            }

        search_term = query.strip()
        if search_term:
            articles = await db_svc.search_articles(
                query=search_term,
                category_slug=category,
                only_breaking=breaking,
                only_live=live,
                limit=clamped_limit,
            )
        else:
            articles = await db_svc.get_articles(
                limit=clamped_limit,
                category_slug=category,
                only_breaking=breaking,
                only_live=live,
            )

        return {
            "source_used": "database" if articles else "none",
            "configured": True,
            "count": len(articles),
            "error": db_svc.last_error,
            "results": [_serialize_article(art, "database") for art in articles],
        }

    @mcp.tool()
    async def google_search(
        query: str,
        language: str = "en",
        max_results: int = 4,
    ) -> dict[str, Any]:
        """Step 3 tool: Search Google directly using the Serper.dev Google Search API."""
        cleaned = query.strip()
        if not cleaned:
            return {"source_used": "none", "count": 0, "results": [], "error": "Query must not be empty."}
        if not web_svc.is_configured and type(web_svc) is WebSearchService:
            return {
                "source_used": "none",
                "configured": False,
                "count": 0,
                "results": [],
                "error": "TAVILY_API_KEY / SERPER_API_KEY is not configured in .env.",
            }

        clamped_limit = max(1, min(int(max_results), 10))
        lang = _normalize_language(language)
        web_results = await web_svc.search(query=cleaned, language=lang, max_results=clamped_limit)
        return {
            "source_used": "google_search" if web_results else "none",
            "configured": web_svc.is_configured,
            "count": len(web_results),
            "error": web_svc.last_error,
            "results": [
                {
                    "title": r.title,
                    "url": r.url,
                    "snippet": r.snippet,
                    "source": r.source,
                    "published_at": r.published_at,
                    "page_excerpt": r.page_excerpt,
                    "source_tier": "google_search",
                }
                for r in web_results
            ],
        }

    @mcp.tool()
    async def pipeline_status() -> dict[str, Any]:
        """Check configuration and connectivity status of API, MySQL Database, and Serper Google Search."""
        db_health = await db_svc.health_check()
        return {
            "order": ["api", "database", "google_search"],
            "api": {
                "url": cfg.rsamachar_api_url,
                "auth_configured": bool(cfg.rsamachar_api_token.strip() or cfg.rsamachar_api_header_name.strip()),
                "feed_source": art_svc.feed_source,
            },
            "database": db_health,
            "google_search": {
                "provider": "tavily" if cfg.tavily_api_key.strip() else "serper.dev",
                "enabled": cfg.effective_web_search_enabled,
                "configured": cfg.is_web_search_configured,
                "last_error": web_svc.last_error,
            },
        }

    return mcp


mcp = create_mcp_server()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running the Rsamachar MCP server."""
    parser = argparse.ArgumentParser(description="Run Rsamachar 3-tier fallback MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for HTTP/SSE transport.")
    parser.add_argument("--port", type=int, default=8001, help="Port for HTTP/SSE transport.")
    args = parser.parse_args(argv)

    server = create_mcp_server(host=args.host, port=args.port)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
