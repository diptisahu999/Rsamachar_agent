"""Three-tier data retrieval pipeline: 1. Rsamachar API -> 2. MySQL Database -> 3. Serper Google Search API."""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal

from app.article_service import ArticleService
from app.config import Settings, get_settings
from app.database_service import DatabaseService
from app.models import Article, ArticleCard
from app.search_engine import (
    CATEGORY_DISPLAY_NAMES,
    ArticleSearchEngine,
    LanguageCode,
    _extract_keywords,
    extract_remote_search_term,
    strip_date_phrases,
)
from app.web_search import WebSearchResult, WebSearchService

if TYPE_CHECKING:
    from app.llm_service import LLMService

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("INFO:     %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

TierName = Literal["api", "database", "google_search", "sample_fallback", "none"]


def _format_tier_label(tier: str) -> str:
    return {
        "api": "API",
        "database": "DATABASE",
        "google_search": "GOOGLE SEARCH",
        "sample_fallback": "SAMPLE FALLBACK",
        "none": "NONE",
    }.get(tier, tier.upper())


def _log_tier_selected(action: str, tier: str, count: int, query: str = "") -> None:
    label = _format_tier_label(tier)
    msg = (
        f"[DataPipeline] {action} -> Served by: {label} (count={count}, query={query!r})"
        if query
        else f"[DataPipeline] {action} -> Served by: {label} (count={count})"
    )
    logger.info(msg)


_TODAY_QUERY_RE = re.compile(r"\b(today|aaj)\b|आज", re.IGNORECASE)
_RECENT_QUERY_RE = re.compile(
    r"\b(today|latest|lateast|recent|current|now|aaj|taaza|taza|taja|breaking|live)\b|(आज|ताजा|ताज़ा|ब्रेकिंग|लाइव)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_DMY_NUM_DATE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b")
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DMY_TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+(20\d{2}))?\b",
    re.IGNORECASE,
)
_MDY_TEXT_DATE_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})(?:,?\s+(20\d{2}))?\b",
    re.IGNORECASE,
)


def _extract_requested_date(query: str) -> tuple[int, int, int] | None:
    """Extract an explicit or relative (yesterday/kal, parso/paso) (year, month, day) date from the query."""
    now = datetime.now()
    if re.search(r"\b(parso|parson|paso)\b|परसों|day\s+before\s+yesterday", query, re.IGNORECASE):
        target = now - timedelta(days=2)
        return target.year, target.month, target.day
    if re.search(r"\b(yesterday|kal)\b|कल", query, re.IGNORECASE):
        target = now - timedelta(days=1)
        return target.year, target.month, target.day
    if m := _ISO_DATE_RE.search(query):
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m := _DMY_NUM_DATE_RE.search(query):
        return int(m.group(3)), int(m.group(2)), int(m.group(1))
    if m := _DMY_TEXT_DATE_RE.search(query):
        month = _MONTH_MAP[m.group(2).lower()]
        day = int(m.group(1))
        if m.group(3):
            year = int(m.group(3))
        else:
            year = now.year
            try:
                if datetime(year, month, day).date() > now.date():
                    year -= 1
            except ValueError:
                pass
        return year, month, day
    if m := _MDY_TEXT_DATE_RE.search(query):
        month = _MONTH_MAP[m.group(1).lower()]
        day = int(m.group(2))
        if m.group(3):
            year = int(m.group(3))
        else:
            year = now.year
            try:
                if datetime(year, month, day).date() > now.date():
                    year -= 1
            except ValueError:
                pass
        return year, month, day
    return None


def _is_stale_for_recent_query(articles: list[Article], query: str, intent: str, max_age_days: int) -> bool:
    """Return True if query asks for today's/a specific date/latest news and DB articles don't match."""
    if not articles:
        return False

    requested_date = _extract_requested_date(query)
    is_today_query = bool(_TODAY_QUERY_RE.search(query))
    is_recent_query = is_today_query or intent in {"latest", "breaking", "live"} or bool(_RECENT_QUERY_RE.search(query))
    if not requested_date and not is_recent_query:
        return False
    if not requested_date and not is_today_query and max_age_days <= 0:
        return False

    parsed_dates: list[datetime] = []
    for art in articles:
        if not art.published_at:
            continue
        raw = art.published_at.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        parsed_dates.append(dt)

    if not parsed_dates:
        return False

    if requested_date:
        return not any((dt.year, dt.month, dt.day) == requested_date for dt in parsed_dates)

    if is_today_query:
        cutoff = datetime.now(timezone.utc) - timedelta(days=1)
        return max(parsed_dates) < cutoff

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    return max(parsed_dates) < cutoff


def _filter_matched_by_date(
    matched: list[tuple[Article, float]],
    requested_date: tuple[int, int, int] | None,
) -> list[tuple[Article, float]]:
    """Keep only matched articles whose published_at matches requested_date (if available)."""
    if requested_date is None or not matched:
        return matched
    target_prefix = f"{requested_date[0]:04d}-{requested_date[1]:02d}-{requested_date[2]:02d}"
    filtered: list[tuple[Article, float]] = []
    has_any_date = False
    for art, score in matched:
        if not art.published_at:
            continue
        has_any_date = True
        if art.published_at.strip()[:10] == target_prefix:
            filtered.append((art, score))
    return filtered if has_any_date else matched


@dataclass
class TierAttempt:
    """Audit record for a single tier in the 3-step pipeline."""

    tier: str
    status: Literal["hit", "miss", "error", "skipped"]
    count: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "status": self.status,
            "count": self.count,
            "detail": self.detail,
        }


@dataclass
class PipelineResult:
    """Output of running the 3-tier retrieval pipeline."""

    tier: TierName
    source: str
    articles: list[Article] = field(default_factory=list)
    cards: list[ArticleCard] = field(default_factory=list)
    matched: list[tuple[Article, float]] = field(default_factory=list)
    web_results: list[WebSearchResult] = field(default_factory=list)
    attempts: list[TierAttempt] = field(default_factory=list)
    corpus_articles: list[Article] = field(default_factory=list)


class DataPipelineService:
    """Orchestrates data retrieval: API first -> MySQL Database second -> Serper Google Search third."""

    def __init__(
        self,
        settings: Settings | None = None,
        article_service: ArticleService | None = None,
        database_service: DatabaseService | None = None,
        web_search_service: WebSearchService | None = None,
        search_engine: ArticleSearchEngine | None = None,
        llm_service: LLMService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.article_service = article_service or ArticleService(self.settings)
        self.database_service = database_service or DatabaseService(self.settings)
        self.web_search_service = web_search_service or WebSearchService(self.settings)
        self.search_engine = search_engine or ArticleSearchEngine()
        self.llm_service = llm_service

    async def get_feed(
        self,
        limit: int = 20,
        offset: int = 0,
        category_slug: str | None = None,
        only_breaking: bool = False,
        only_live: bool = False,
        allow_sample_fallback: bool = True,
    ) -> tuple[list[Article], str]:
        """Fetch an article feed following API -> MySQL Database -> optional sample fallback."""
        live_articles = await self.article_service.get_live_articles()
        if live_articles:
            _log_tier_selected("get_feed", "api", len(live_articles))
            return live_articles, "live_api"

        if self.database_service.is_configured:
            db_articles = await self.database_service.get_articles(
                limit=limit,
                offset=offset,
                category_slug=category_slug,
                only_breaking=only_breaking,
                only_live=only_live,
            )
            if db_articles:
                _log_tier_selected("get_feed", "database", len(db_articles))
                return db_articles, "mysql_db"

        if allow_sample_fallback:
            sample = await self.article_service.get_articles()
            _log_tier_selected("get_feed", "sample_fallback" if sample else "none", len(sample))
            return sample, self.article_service.feed_source

        _log_tier_selected("get_feed", "none", 0)
        return [], "none"

    async def _try_api_tier(
        self,
        query: str,
        intent: str,
        target_category: str | None,
        top_k: int,
        requested_date: tuple[int, int, int] | None = None,
    ) -> tuple[list[tuple[Article, float]], list[Article], TierAttempt]:
        """Step 1: Fetch and match data from the Rsamachar API."""
        live_articles = await self.article_service.get_live_articles()
        matched: list[tuple[Article, float]] = []

        if intent == "breaking":
            if live_articles:
                matched_arts = [a for a in live_articles if a.is_breaking] or live_articles[:top_k]
                matched = [(a, 1.0) for a in matched_arts[:top_k]]
        elif intent == "live":
            if live_articles:
                matched_arts = [
                    a
                    for a in live_articles
                    if a.is_live_blog
                    and (not target_category or a.category.slug.lower() == target_category.lower())
                ]
                if not matched_arts and target_category:
                    matched_arts = [a for a in live_articles if a.is_live_blog]
                matched = [(a, 1.0) for a in matched_arts[:top_k]]
        elif intent == "category" and target_category:
            matched_arts = [
                a for a in live_articles if a.category.slug.lower() == target_category.lower()
            ]
            if not matched_arts:
                cat_hi = CATEGORY_DISPLAY_NAMES.get(target_category.lower(), target_category)
                remote_hits = await self.article_service.search_remote(
                    search=target_category, limit=10, offset=0
                )
                if not remote_hits and cat_hi != target_category:
                    remote_hits = await self.article_service.search_remote(
                        search=cat_hi, limit=10, offset=0
                    )
                if remote_hits:
                    cat_filtered = [
                        a for a in remote_hits if a.category.slug.lower() == target_category.lower()
                    ]
                    matched_arts = cat_filtered or remote_hits
            matched = [(a, 1.0) for a in matched_arts[:top_k]]
            if not matched and live_articles:
                matched = self.search_engine.search(
                    live_articles, query=query, category_slug=None, top_k=top_k
                )
        elif intent == "latest":
            if live_articles:
                matched_arts = live_articles[:top_k]
                if target_category:
                    matched_arts = [
                        a for a in live_articles if a.category.slug.lower() == target_category.lower()
                    ][:top_k]
                matched = [(a, 1.0) for a in matched_arts]
        else:
            if live_articles:
                matched = self.search_engine.search(
                    live_articles,
                    query=query,
                    category_slug=target_category,
                    top_k=top_k,
                )
                if not matched and target_category:
                    matched = self.search_engine.search(
                        live_articles,
                        query=query,
                        category_slug=None,
                        top_k=top_k,
                    )
            if not matched or matched[0][1] < 1.0:
                remote_term = extract_remote_search_term(query)
                remote_hits = await self.article_service.search_remote(
                    search=remote_term, limit=10, offset=0
                )
                if not remote_hits:
                    hindi_terms = [kw for kw in _extract_keywords(query) if not kw.isascii()]
                    if hindi_terms:
                        remote_hits = await self.article_service.search_remote(
                            search=hindi_terms[0], limit=10, offset=0
                        )
                if remote_hits:
                    cat_hits = (
                        [a for a in remote_hits if a.category.slug.lower() == target_category.lower()]
                        if target_category
                        else remote_hits
                    )
                    final_hits = cat_hits or remote_hits
                    if final_hits:
                        matched = [(a, 2.0) for a in final_hits[:top_k]]

        if requested_date is not None and matched:
            matched = _filter_matched_by_date(matched, requested_date)

        if matched:
            return (
                matched,
                live_articles,
                TierAttempt(
                    tier="api",
                    status="hit",
                    count=len(matched),
                    detail="Matched from Rsamachar live API",
                ),
            )

        detail = (
            "Live API returned no matching records"
            if live_articles
            else "Live API unreachable or returned empty data"
        )
        return [], live_articles, TierAttempt(tier="api", status="miss", count=0, detail=detail)

    async def _try_database_tier(
        self,
        query: str,
        intent: str,
        target_category: str | None,
        top_k: int,
        requested_date: tuple[int, int, int] | None = None,
    ) -> tuple[list[tuple[Article, float]], list[Article], TierAttempt]:
        """Step 2: Query MySQL/MariaDB database when API returns no data."""
        if not self.database_service.is_configured:
            return (
                [],
                [],
                TierAttempt(
                    tier="database",
                    status="skipped",
                    count=0,
                    detail="MySQL database is not configured",
                ),
            )

        matched: list[tuple[Article, float]] = []
        db_corpus: list[Article] = []
        date_kwargs = {"published_date": requested_date} if requested_date is not None else {}

        if intent == "breaking":
            db_arts = await self.database_service.get_articles(
                limit=top_k, category_slug=target_category, only_breaking=True, **date_kwargs
            )
            if not db_arts and requested_date is None:
                db_arts = await self.database_service.get_articles(
                    limit=top_k, category_slug=target_category
                )
            db_corpus = db_arts
            matched = [(a, 1.0) for a in db_arts[:top_k]]
        elif intent == "live":
            db_arts = await self.database_service.get_articles(
                limit=top_k, category_slug=target_category, only_live=True, **date_kwargs
            )
            if not db_arts and target_category:
                db_arts = await self.database_service.get_articles(
                    limit=top_k, category_slug=None, only_live=True, **date_kwargs
                )
            db_corpus = db_arts
            matched = [(a, 1.0) for a in db_arts[:top_k]]
        elif intent == "category" and target_category:
            db_arts = await self.database_service.get_articles(
                limit=top_k, category_slug=target_category, **date_kwargs
            )
            db_corpus = db_arts
            matched = [(a, 1.0) for a in db_arts[:top_k]]
            if not matched:
                # If DB lacks a dedicated category slug (e.g. 'education'), search articles by topic keywords.
                kw_arts = await self.database_service.search_articles(
                    query=target_category, category_slug=None, limit=max(12, top_k * 3), **date_kwargs
                )
                if kw_arts:
                    matched = self.search_engine.search(
                        kw_arts, query=target_category, category_slug=None, top_k=top_k
                    )
                    db_corpus = kw_arts
        elif intent == "latest":
            db_arts = await self.database_service.get_articles(
                limit=top_k, category_slug=target_category, **date_kwargs
            )
            db_corpus = db_arts
            matched = [(a, 1.0) for a in db_arts[:top_k]]
        else:
            search_text = strip_date_phrases(query) if requested_date is not None else query
            if not extract_remote_search_term(search_text):
                db_arts = await self.database_service.get_articles(
                    limit=top_k, category_slug=target_category, **date_kwargs
                )
                db_corpus = db_arts
                matched = [(a, 1.0) for a in db_arts[:top_k]]
            else:
                db_arts = await self.database_service.search_articles(
                    query=search_text, category_slug=target_category, limit=max(12, top_k * 3), **date_kwargs
                )
                if db_arts:
                    matched = self.search_engine.search(
                        db_arts,
                        query=search_text,
                        category_slug=target_category,
                        top_k=top_k,
                    )
                if not matched and target_category:
                    db_arts = await self.database_service.search_articles(
                        query=search_text, category_slug=None, limit=max(12, top_k * 3), **date_kwargs
                    )
                    if db_arts:
                        matched = self.search_engine.search(
                            db_arts,
                            query=search_text,
                            category_slug=None,
                            top_k=top_k,
                        )
                if not matched and self.llm_service is not None and self.llm_service.active_provider():
                    rewritten = await self.llm_service.extract_search_keywords(search_text)
                    cleaned_rw = extract_remote_search_term(rewritten or "")
                    if cleaned_rw:
                        rw_arts = await self.database_service.search_articles(
                            query=cleaned_rw, category_slug=None, limit=max(12, top_k * 3), **date_kwargs
                        )
                        if rw_arts:
                            matched = self.search_engine.search(
                                rw_arts,
                                query=search_text,
                                category_slug=None,
                                top_k=top_k,
                            )
                            if not matched and len(extract_remote_search_term(search_text).split()) <= 2:
                                matched = self.search_engine.search(
                                    rw_arts,
                                    query=cleaned_rw,
                                    category_slug=None,
                                    top_k=top_k,
                                )
                            db_arts = rw_arts
                db_corpus = db_arts

        if requested_date is not None and matched:
            matched = _filter_matched_by_date(matched, requested_date)

        if requested_date is not None and matched:
            matched = _filter_matched_by_date(matched, requested_date)

        if matched:
            return (
                matched,
                db_corpus,
                TierAttempt(
                    tier="database",
                    status="hit",
                    count=len(matched),
                    detail="Matched from MySQL database",
                ),
            )

        if self.database_service.last_error:
            return (
                [],
                db_corpus,
                TierAttempt(
                    tier="database",
                    status="error",
                    count=0,
                    detail=f"MySQL error: {self.database_service.last_error}",
                ),
            )

        return (
            [],
            db_corpus,
            TierAttempt(
                tier="database",
                status="miss",
                count=0,
                detail="No matching records found in MySQL database",
            ),
        )

    async def _try_google_search_tier(
        self,
        query: str,
        intent: str,
        target_category: str | None,
        language: LanguageCode,
        top_k: int,
    ) -> tuple[list[WebSearchResult], TierAttempt]:
        """Step 3: Query Serper.dev Google Search API when API & Database return no data."""
        if not self.settings.effective_web_search_enabled:
            return (
                [],
                TierAttempt(
                    tier="google_search",
                    status="skipped",
                    count=0,
                    detail="Web search disabled via ENABLE_WEB_SEARCH / WEB_SEARCH_ENABLED",
                ),
            )

        if not self.web_search_service.is_configured:
            # Allow stubbed WebSearchService subclasses in tests to run even without an API key.
            if type(self.web_search_service) is WebSearchService:
                return (
                    [],
                    TierAttempt(
                        tier="google_search",
                        status="skipped",
                        count=0,
                        detail="TAVILY_API_KEY / SERPER_API_KEY is not configured",
                    ),
                )

        web_query = query
        if intent == "category" and target_category:
            cat_hi = CATEGORY_DISPLAY_NAMES.get(target_category.lower(), target_category)
            web_query = f"{target_category} {cat_hi} news"
        requested_date = _extract_requested_date(query)
        if requested_date is not None:
            date_iso = f"{requested_date[0]:04d}-{requested_date[1]:02d}-{requested_date[2]:02d}"
            if re.search(r"\b(parso|parson|paso|kal|yesterday)\b|कल|परसों", web_query, re.IGNORECASE):
                web_query = re.sub(
                    r"\b(parso|parson|paso|kal|yesterday)\b|कल|परसों",
                    date_iso,
                    web_query,
                    flags=re.IGNORECASE,
                )
            elif date_iso not in web_query:
                web_query = f"{web_query} {date_iso}"

        if (
            self.llm_service is not None
            and type(self.llm_service).__name__ == "LLMService"
            and type(self.web_search_service) is WebSearchService
            and self.llm_service.active_provider()
        ):
            rewritten_web = await self.llm_service.rewrite_web_search_query(web_query)
            if rewritten_web:
                web_query = rewritten_web

        results = await self.web_search_service.search(
            query=web_query,
            language=language,
            max_results=top_k,
        )
        if results:
            return (
                results,
                TierAttempt(
                    tier="google_search",
                    status="hit",
                    count=len(results),
                    detail="Matched from Serper Google Search API",
                ),
            )

        if self.web_search_service.last_error:
            return (
                [],
                TierAttempt(
                    tier="google_search",
                    status="error",
                    count=0,
                    detail=f"Serper error: {self.web_search_service.last_error}",
                ),
            )

        return (
            [],
            TierAttempt(
                tier="google_search",
                status="miss",
                count=0,
                detail="No results returned from Serper Google Search API",
            ),
        )

    async def retrieve(
        self,
        query: str,
        intent: str = "search",
        language: LanguageCode = "en",
        target_category: str | None = None,
        top_k: int = 4,
        allow_sample_fallback: bool = False,
        allow_google_search: bool = True,
    ) -> PipelineResult:
        """Execute strict 3-tier retrieval: API -> MySQL Database -> Serper Google Search API."""
        attempts: list[TierAttempt] = []

        requested_date = _extract_requested_date(query)

        # Step 1: Call Rsamachar API
        api_matched, live_corpus, api_attempt = await self._try_api_tier(
            query=query,
            intent=intent,
            target_category=target_category,
            top_k=top_k,
            requested_date=requested_date,
        )
        attempts.append(api_attempt)
        if api_matched:
            articles = [art for art, _ in api_matched]
            cards = [self.search_engine.to_card(art, score) for art, score in api_matched]
            _log_tier_selected("retrieve", "api", len(articles), query)
            return PipelineResult(
                tier="api",
                source="live_api",
                articles=articles,
                cards=cards,
                matched=api_matched,
                attempts=attempts,
                corpus_articles=live_corpus or articles,
            )

        # Step 2: Call MySQL Database if API returned no data
        db_matched, db_corpus, db_attempt = await self._try_database_tier(
            query=query,
            intent=intent,
            target_category=target_category,
            top_k=top_k,
            requested_date=requested_date,
        )
        if db_matched:
            articles = [art for art, _ in db_matched]
            cards = [self.search_engine.to_card(art, score) for art, score in db_matched]
            is_stale = _is_stale_for_recent_query(
                articles,
                query=query,
                intent=intent,
                max_age_days=self.settings.db_latest_max_age_days,
            )
            can_try_google = (
                allow_google_search
                and self.settings.effective_web_search_enabled
                and (
                    self.web_search_service.is_configured
                    or type(self.web_search_service) is not WebSearchService
                )
            )
            if is_stale and can_try_google:
                web_results, google_attempt = await self._try_google_search_tier(
                    query=query,
                    intent=intent,
                    target_category=target_category,
                    language=language,
                    top_k=top_k,
                )
                if web_results:
                    attempts.append(
                        TierAttempt(
                            tier="database",
                            status="miss",
                            count=0,
                            detail="Database has no articles for today/requested date",
                        )
                    )
                    attempts.append(google_attempt)
                    _log_tier_selected("retrieve", "google_search", len(web_results), query)
                    return PipelineResult(
                        tier="google_search",
                        source="web_search",
                        articles=self.web_search_service.to_articles(web_results),
                        cards=self.web_search_service.to_cards(web_results),
                        web_results=web_results,
                        attempts=attempts,
                        corpus_articles=db_corpus or articles,
                    )

            attempts.append(db_attempt)
            _log_tier_selected("retrieve", "database", len(articles), query)
            return PipelineResult(
                tier="database",
                source="mysql_db",
                articles=articles,
                cards=cards,
                matched=db_matched,
                attempts=attempts,
                corpus_articles=db_corpus or articles,
            )
        else:
            attempts.append(db_attempt)

        # Optional offline sample fallback for local FastAPI demos/tests when MySQL is not configured
        sample_corpus: list[Article] = []
        if allow_sample_fallback and not self.database_service.is_configured:
            sample_corpus = await self.article_service.get_articles()
            sample_matched = self._match_sample_corpus(
                sample_corpus, query=query, intent=intent, target_category=target_category, top_k=top_k
            )
            if sample_matched:
                articles = [art for art, _ in sample_matched]
                cards = [self.search_engine.to_card(art, score) for art, score in sample_matched]
                attempts.append(
                    TierAttempt(
                        tier="sample_fallback",
                        status="hit",
                        count=len(sample_matched),
                        detail="Matched from offline sample_articles.json",
                    )
                )
                _log_tier_selected("retrieve", "sample_fallback", len(articles), query)
                return PipelineResult(
                    tier="sample_fallback",
                    source=self.article_service.feed_source,
                    articles=articles,
                    cards=cards,
                    matched=sample_matched,
                    attempts=attempts,
                    corpus_articles=sample_corpus,
                )

        # Step 3: Call Google Search API (Serper.dev) if neither API nor Database had the data
        if allow_google_search:
            web_results, google_attempt = await self._try_google_search_tier(
                query=query,
                intent=intent,
                target_category=target_category,
                language=language,
                top_k=top_k,
            )
            attempts.append(google_attempt)
            if web_results:
                _log_tier_selected("retrieve", "google_search", len(web_results), query)
                return PipelineResult(
                    tier="google_search",
                    source="web_search",
                    articles=self.web_search_service.to_articles(web_results),
                    cards=self.web_search_service.to_cards(web_results),
                    web_results=web_results,
                    attempts=attempts,
                    corpus_articles=sample_corpus,
                )

        # If MySQL connection failed and sidebar is showing sample_articles.json, still answer from sample fallback
        if allow_sample_fallback and db_attempt.status == "error":
            sample_corpus = await self.article_service.get_articles()
            sample_matched = self._match_sample_corpus(
                sample_corpus, query=query, intent=intent, target_category=target_category, top_k=top_k
            )
            if sample_matched:
                articles = [art for art, _ in sample_matched]
                cards = [self.search_engine.to_card(art, score) for art, score in sample_matched]
                attempts.append(
                    TierAttempt(
                        tier="sample_fallback",
                        status="hit",
                        count=len(sample_matched),
                        detail="Matched from offline sample_articles.json after DB connection error",
                    )
                )
                _log_tier_selected("retrieve", "sample_fallback", len(articles), query)
                return PipelineResult(
                    tier="sample_fallback",
                    source=self.article_service.feed_source,
                    articles=articles,
                    cards=cards,
                    matched=sample_matched,
                    attempts=attempts,
                    corpus_articles=sample_corpus,
                )

        _log_tier_selected("retrieve", "none", 0, query)
        return PipelineResult(
            tier="none",
            source=self.article_service.feed_source if sample_corpus else "none",
            attempts=attempts,
            corpus_articles=sample_corpus,
        )

    def _match_sample_corpus(
        self,
        sample_corpus: list[Article],
        query: str,
        intent: str,
        target_category: str | None,
        top_k: int,
    ) -> list[tuple[Article, float]]:
        if not sample_corpus:
            return []
        if intent == "breaking":
            sample_arts = [a for a in sample_corpus if a.is_breaking] or sample_corpus[:top_k]
            return [(a, 1.0) for a in sample_arts[:top_k]]
        if intent == "live":
            sample_arts = [a for a in sample_corpus if a.is_live_blog]
            return [(a, 1.0) for a in sample_arts[:top_k]]
        if intent == "category" and target_category:
            sample_arts = [a for a in sample_corpus if a.category.slug.lower() == target_category.lower()]
            return [(a, 1.0) for a in sample_arts[:top_k]]
        if intent == "latest":
            sample_arts = sample_corpus[:top_k]
            if target_category:
                sample_arts = [
                    a for a in sample_corpus if a.category.slug.lower() == target_category.lower()
                ][:top_k]
            return [(a, 1.0) for a in sample_arts]
        return self.search_engine.search(
            sample_corpus,
            query=query,
            category_slug=target_category,
            top_k=top_k,
        )
