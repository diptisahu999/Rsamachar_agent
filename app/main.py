"""FastAPI application for the Rsamachar AI News Chatbot and Web UI."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.article_service import ArticleService
from app.config import Settings, get_settings
from app.data_pipeline import DataPipelineService
from app.database_service import DatabaseService
from app.llm_service import LLMService
from app.models import (
    ArticleCard,
    CategorySummary,
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.search_engine import (
    ArticleSearchEngine,
    detect_intent,
    detect_language,
)
from app.web_search import WebSearchService

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_chat_source_logger = logging.getLogger("rsamachar.chat_source")
if not _chat_source_logger.handlers:
    _chat_handler = logging.StreamHandler(sys.stderr)
    _chat_handler.setFormatter(logging.Formatter("INFO:     %(message)s"))
    _chat_source_logger.addHandler(_chat_handler)
    _chat_source_logger.setLevel(logging.INFO)
    _chat_source_logger.propagate = False


def _log_chat_source(endpoint: str, query: str, data_tier: str, mode: str, count: int) -> None:
    label = {
        "api": "API",
        "database": "DATABASE",
        "google_search": "GOOGLE SEARCH",
        "sample_fallback": "SAMPLE FALLBACK",
        "none": "NONE (LLM/FALLBACK)",
    }.get(data_tier, data_tier.upper())
    _chat_source_logger.info(
        "[%s] Query=%r -> Response from: %s (mode=%s, results=%d)",
        endpoint,
        query,
        label,
        mode,
        count,
    )


def create_app(
    settings: Settings | None = None,
    article_service: ArticleService | None = None,
    llm_service: LLMService | None = None,
    web_search_service: WebSearchService | None = None,
    database_service: DatabaseService | None = None,
    data_pipeline: DataPipelineService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    art_svc = article_service or ArticleService(cfg)
    search_engine = ArticleSearchEngine()
    llm_svc = llm_service or LLMService(cfg)
    web_svc = web_search_service or WebSearchService(cfg)
    db_svc = database_service or DatabaseService(cfg)
    pipeline = data_pipeline or DataPipelineService(
        settings=cfg,
        article_service=art_svc,
        database_service=db_svc,
        web_search_service=web_svc,
        search_engine=search_engine,
        llm_service=llm_svc,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Warm cache on startup using API -> Database -> sample fallback.
        await pipeline.get_feed(allow_sample_fallback=True)
        yield

    app = FastAPI(
        title="Rsamachar AI News Chatbot",
        description="Multilingual (Hindi, English, Hinglish) news assistant powered by Rsamachar API -> MySQL DB -> Serper Google Search.",
        version="1.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.article_service = art_svc
    app.state.database_service = db_svc
    app.state.data_pipeline = pipeline
    app.state.search_engine = search_engine
    app.state.llm_service = llm_svc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        articles, feed_source = await pipeline.get_feed(allow_sample_fallback=True)
        db_connected: bool | None = None
        if db_svc.is_configured:
            db_health = await db_svc.health_check()
            db_connected = bool(db_health.get("connected"))
        return HealthResponse(
            status="ok",
            article_count=len(articles),
            feed_source=feed_source,
            cache_age_seconds=art_svc.cache_age_seconds,
            llm_active_provider=llm_svc.active_provider(),
            llm_last_error=llm_svc.last_error,
            db_configured=db_svc.is_configured,
            db_connected=db_connected,
            serper_configured=cfg.is_web_search_configured,
        )

    @app.get("/api/articles", response_model=list[ArticleCard])
    async def list_articles(
        category: str | None = Query(default=None),
        breaking: bool = Query(default=False),
        live: bool = Query(default=False),
        q: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> list[ArticleCard]:
        search_term = (search or q or "").strip()

        if search_term:
            result = await pipeline.retrieve(
                query=search_term,
                intent="search",
                target_category=category,
                top_k=limit,
                allow_sample_fallback=True,
                allow_google_search=False,
            )
            cards = result.cards
            if breaking:
                cards = [c for c in cards if c.is_breaking]
            if live:
                cards = [c for c in cards if c.is_live_blog]
            return cards

        articles, _ = await pipeline.get_feed(
            limit=limit,
            offset=offset,
            category_slug=category,
            only_breaking=breaking,
            only_live=live,
            allow_sample_fallback=True,
        )
        filtered = [
            art
            for art in articles
            if (not category or art.category.slug.lower() == category.lower())
            and (not breaking or art.is_breaking)
            and (not live or art.is_live_blog)
        ]
        return [search_engine.to_card(art) for art in filtered[offset : offset + limit]]

    @app.get("/api/categories", response_model=list[CategorySummary])
    async def list_categories() -> list[CategorySummary]:
        articles, _ = await pipeline.get_feed(allow_sample_fallback=True)
        counts: Counter[tuple[str, str]] = Counter()
        for art in articles:
            counts[(art.category.name, art.category.slug)] += 1
        return [
            CategorySummary(name=name, slug=slug, count=count)
            for (name, slug), count in counts.most_common()
        ]

    @app.post("/api/refresh", response_model=HealthResponse)
    async def refresh_articles() -> HealthResponse:
        articles = await art_svc.get_articles(force_refresh=True)
        feed_source = art_svc.feed_source
        if feed_source != "live_api" and db_svc.is_configured:
            db_articles = await db_svc.get_articles()
            if db_articles:
                articles = db_articles
                feed_source = "mysql_db"
        db_connected: bool | None = None
        if db_svc.is_configured:
            db_health = await db_svc.health_check()
            db_connected = bool(db_health.get("connected"))
        return HealthResponse(
            status="ok",
            article_count=len(articles),
            feed_source=feed_source,
            cache_age_seconds=art_svc.cache_age_seconds,
            llm_active_provider=llm_svc.active_provider(),
            llm_last_error=llm_svc.last_error,
            db_configured=db_svc.is_configured,
            db_connected=db_connected,
            serper_configured=cfg.is_web_search_configured,
        )

    async def _prepare_chat_context(payload: ChatRequest) -> dict:
        """Shared 3-tier retrieval (API -> MySQL DB -> Serper Google Search) for chat endpoints."""
        query = payload.message.strip()
        language = detect_language(query, override=payload.language)
        intent, target_category = detect_intent(query, category_filter=payload.category)

        if intent in {"greeting", "help"}:
            articles, feed_source = await pipeline.get_feed(allow_sample_fallback=True)
            extractive_reply, suggestions = search_engine.build_extractive_reply(
                query=query,
                intent=intent,
                language=language,
                articles=articles,
                matched=[],
            )
            return {
                "query": query,
                "language": language,
                "intent": intent,
                "articles": [],
                "cards": [],
                "web_results": [],
                "suggestions": suggestions,
                "fallback_reply": extractive_reply,
                "fallback_mode": "hybrid-search",
                "source": feed_source,
                "data_tier": "none",
                "skip_llm": True,
            }

        result = await pipeline.retrieve(
            query=query,
            intent=intent,
            language=language,
            target_category=target_category,
            top_k=4,
            allow_sample_fallback=True,
            allow_google_search=True,
        )

        corpus = result.corpus_articles
        if not corpus:
            corpus, _ = await pipeline.get_feed(allow_sample_fallback=True)

        extractive_reply, suggestions = search_engine.build_extractive_reply(
            query=query,
            intent=intent,
            language=language,
            articles=corpus,
            matched=result.matched,
            category_slug=target_category,
        )

        should_use_llm = result.tier == "google_search" or not result.articles
        if (
            not should_use_llm
            and payload.language != "auto"
            and result.articles
            and llm_svc.active_provider()
        ):
            top_art_lang = detect_language(result.articles[0].title, override="auto")
            if top_art_lang != language:
                should_use_llm = True
        if result.web_results:
            fallback_reply = web_svc.format_fallback_reply(query, result.web_results, language)
            fallback_mode = "web-search"
        elif result.tier == "database":
            fallback_reply = extractive_reply
            fallback_mode = "mysql-db"
        else:
            fallback_reply = extractive_reply
            fallback_mode = "rsamachar-api"

        return {
            "query": query,
            "language": language,
            "intent": intent,
            "articles": result.articles,
            "cards": result.cards,
            "web_results": result.web_results,
            "suggestions": suggestions,
            "fallback_reply": fallback_reply,
            "fallback_mode": fallback_mode,
            "source": result.source,
            "data_tier": result.tier,
            "skip_llm": not should_use_llm,
        }

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        ctx = await _prepare_chat_context(payload)
        mode = ctx["fallback_mode"]
        reply: str | None = None

        if payload.use_llm and not ctx["skip_llm"]:
            llm_result = await llm_svc.generate_answer(
                query=ctx["query"],
                articles=ctx["articles"],
                language=ctx["language"],
                history=payload.history,
            )
            if llm_result is not None:
                reply, llm_provider = llm_result
                mode = f"{llm_provider}+web" if ctx["web_results"] else llm_provider

        _log_chat_source("POST /api/chat", ctx["query"], ctx["data_tier"], mode, len(ctx["cards"]))

        return ChatResponse(
            reply=reply or ctx["fallback_reply"],
            articles=ctx["cards"],
            suggestions=ctx["suggestions"],
            mode=mode,
            intent=ctx["intent"],
            detected_language=ctx["language"],
            source=ctx["source"],
            data_tier=ctx["data_tier"],
        )

    @app.post("/api/chat/stream")
    async def chat_stream(payload: ChatRequest) -> StreamingResponse:
        """Stream chat responses incrementally over Server-Sent Events (SSE)."""
        ctx = await _prepare_chat_context(payload)

        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def event_generator():
            cards_payload = [card.model_dump() for card in ctx["cards"]]
            yield sse(
                "start",
                {
                    "intent": ctx["intent"],
                    "detected_language": ctx["language"],
                    "source": ctx["source"],
                    "data_tier": ctx["data_tier"],
                    "articles": cards_payload,
                },
            )

            mode = ctx["fallback_mode"]
            streamed_any = False

            if payload.use_llm and not ctx["skip_llm"] and llm_svc.active_provider():
                provider = llm_svc.active_provider()
                try:
                    async for chunk in llm_svc.stream_answer(
                        query=ctx["query"],
                        articles=ctx["articles"],
                        language=ctx["language"],
                        history=payload.history,
                    ):
                        if chunk:
                            streamed_any = True
                            yield sse("delta", {"text": chunk})
                    if streamed_any and provider:
                        mode = f"{provider}+web" if ctx["web_results"] else provider
                except Exception:
                    streamed_any = False

            if not streamed_any:
                fallback_text = ctx["fallback_reply"]
                words = fallback_text.split(" ")
                chunk_size = 2
                for idx in range(0, len(words), chunk_size):
                    piece = " ".join(words[idx : idx + chunk_size])
                    if idx + chunk_size < len(words):
                        piece += " "
                    yield sse("delta", {"text": piece})
                    await asyncio.sleep(0.025)

            _log_chat_source("POST /api/chat/stream", ctx["query"], ctx["data_tier"], mode, len(ctx["cards"]))

            yield sse(
                "done",
                {
                    "mode": mode,
                    "intent": ctx["intent"],
                    "detected_language": ctx["language"],
                    "source": ctx["source"],
                    "data_tier": ctx["data_tier"],
                    "articles": cards_payload,
                    "suggestions": ctx["suggestions"],
                },
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, reload=True)
