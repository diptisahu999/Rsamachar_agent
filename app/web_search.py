"""Google Search fallback using Serper.dev Google Search API only."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.models import Article, ArticleCard, CategoryInfo
from app.search_engine import LanguageCode

logger = logging.getLogger(__name__)

_MULTI_SPACE_RE = re.compile(r"\s+")
_PRICE_TYPO_RE = re.compile(r"\b(gold|silver|petrol|diesel|cng|lpg|share|stock|market)\s+prize\b", re.IGNORECASE)
_RATE_SIGNAL_RE = re.compile(r"(₹|rs\.?\s*\d|inr|\d[\d,]*\s*(?:per\s*10|gram|24k|22k|18k|%))", re.IGNORECASE)
_BOT_GATE_MARKERS = ("captcha", "cf-turnstile", "hcaptcha", "recaptcha", "verify you are human")


@dataclass
class WebSearchResult:
    """Single live Google Search result."""

    title: str
    url: str
    snippet: str
    source: str = "Google Search"
    published_at: str = ""
    page_excerpt: str = ""


def _unwrap_bing_url(url: str) -> str:
    """Extract the real publisher URL if an aggregator wrapped it."""
    try:
        parsed = urlparse(url)
        if "bing.com" in parsed.netloc and "apiclick" in parsed.path:
            target = parse_qs(parsed.query).get("url", [None])[0]
            if target:
                return target
    except Exception:
        pass
    return url


def _clean_snippet(raw: str | None) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(html.unescape(raw), "html.parser").get_text(" ", strip=True)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def parse_rss_items(xml_text: str, default_source: str = "Google News", max_results: int = 4) -> list[WebSearchResult]:
    """Parse RSS 2.0 XML feed items into WebSearchResult objects."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Failed to parse RSS XML: %s", exc)
        return []

    results: list[WebSearchResult] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = _unwrap_bing_url((item.findtext("link") or "").strip())
        desc = _clean_snippet(item.findtext("description"))
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None and source_el.text else default_source

        if not title or not link:
            continue
        snippet = desc or ""
        if snippet.lower().startswith(title.lower()):
            snippet = snippet[len(title) :].strip(" -:|,")
        if not snippet:
            snippet = title
        if len(snippet) > 260:
            snippet = snippet[:257].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."

        results.append(
            WebSearchResult(
                title=title,
                url=link,
                snippet=snippet,
                source=source,
                published_at=pub_date,
            )
        )
        if len(results) >= max_results:
            break

    return results


class WebSearchService:
    """Searches the web via Tavily Search API or Serper.dev Google Search API when API and Database have no data."""

    TAVILY_ENDPOINT = "https://api.tavily.com/search"
    SERPER_ENDPOINT = "https://google.serper.dev/search"

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport
        self.last_error: str | None = None

    @property
    def is_configured(self) -> bool:
        """Return True when Tavily or Serper.dev API key is present."""
        return bool(self.settings.tavily_api_key.strip() or self.settings.serper_api_key.strip())

    @staticmethod
    def _normalize_web_query(query: str) -> str:
        """Fix common typos, resolve relative month/year phrases, and expand Hinglish terms for web search."""
        cleaned = _PRICE_TYPO_RE.sub(r"\1 price", query.strip())
        cleaned = re.sub(r"\brela?ised\b|\brelesed\b", "released", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\blateast\b", "latest", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(brenking|breking|braking)\b", "breaking", cleaned, flags=re.IGNORECASE)

        now = datetime.now()
        first_of_this_month = now.replace(day=1)
        last_month_dt = first_of_this_month - timedelta(days=1)
        this_month_str = now.strftime("%B %Y")
        last_month_str = last_month_dt.strftime("%B %Y")
        cleaned = re.sub(
            r"\b(last\s+month|pichle\s+mahine)\b|पिछले\s+महीने",
            last_month_str,
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(this\s+month|is\s+mahine)\b|इस\s+महीने",
            this_month_str,
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(last\s+year|pichle\s+saal)\b|पिछले\s+साल",
            str(now.year - 1),
            cleaned,
            flags=re.IGNORECASE,
        )

        low = cleaned.lower()
        hinglish_web_map = {
            "khel": "India sports cricket news",
            "खेल": "खेल समाचार क्रिकेट",
            "siyasat": "India politics news",
            "manoranjan": "Bollywood entertainment news",
            "rashtriya": "India national news",
            "antarrashtriya": "world international news",
        }
        return hinglish_web_map.get(low, cleaned)

    async def search(
        self,
        query: str,
        language: LanguageCode = "en",
        max_results: int | None = None,
    ) -> list[WebSearchResult]:
        """Search web using Tavily (if configured) or Serper.dev Google Search API."""
        limit = max_results or self.settings.web_search_max_results
        cleaned = self._normalize_web_query(query)
        if not cleaned:
            return []

        if not self.is_configured:
            self.last_error = "TAVILY_API_KEY / SERPER_API_KEY is not configured"
            logger.warning("Web search skipped: neither TAVILY_API_KEY nor SERPER_API_KEY is set.")
            return []

        results: list[WebSearchResult] = []
        if self.settings.tavily_api_key.strip():
            results = await self._search_tavily(cleaned, max_results=limit)
        if not results and self.settings.serper_api_key.strip():
            results = await self._search_serper(cleaned, language=language, max_results=limit)

        if results and not any(_RATE_SIGNAL_RE.search(r.snippet) for r in results):
            await self._enrich_with_page_excerpts(results[:2], cleaned)

        return results

    async def _search_tavily(self, query: str, max_results: int = 4) -> list[WebSearchResult]:
        """Query live web/news search via Tavily Search API."""
        try:
            async with httpx.AsyncClient(
                timeout=max(15.0, self.settings.request_timeout_seconds),
                transport=self._transport,
            ) as client:
                resp = await client.post(
                    self.TAVILY_ENDPOINT,
                    headers={"Content-Type": "application/json"},
                    json={
                        "api_key": self.settings.tavily_api_key.strip(),
                        "query": query,
                        "search_depth": "basic",
                        "include_answer": False,
                        "max_results": max_results,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            err_msg = str(exc) or repr(exc)
            self.last_error = err_msg
            logger.warning("Tavily web search failed: %s", err_msg)
            return []

        self.last_error = None
        results: list[WebSearchResult] = []
        raw_items = data.get("results") or []
        answer_text = str(data.get("answer") or "").strip()
        if answer_text:
            first_url = (
                str(raw_items[0].get("url") or "").strip()
                if raw_items and isinstance(raw_items[0], dict)
                else ""
            ) or "https://www.google.com/search?q=" + query
            results.append(
                WebSearchResult(
                    title=f"{query} — Web Answer",
                    url=first_url,
                    snippet=answer_text,
                    source="Web Search",
                )
            )

        for item in raw_items:
            if len(results) >= max_results:
                break
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            snippet = _clean_snippet(item.get("content") or item.get("snippet") or "")
            pub_date = str(item.get("published_date") or "").strip()
            if title and url:
                results.append(
                    WebSearchResult(
                        title=title,
                        url=url,
                        snippet=snippet or title,
                        source="Web Search",
                        published_at=pub_date,
                    )
                )
        return results[:max_results]

    async def _enrich_with_page_excerpts(self, results: list[WebSearchResult], query: str) -> None:
        """Fetch top direct publisher pages briefly to extract figures/prices if snippets lacked them."""
        query_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", query) if len(w) >= 3}

        async def fetch_one(res: WebSearchResult) -> None:
            if not res.url or "news.google.com" in res.url:
                return
            try:
                async with httpx.AsyncClient(
                    timeout=3.0,
                    follow_redirects=True,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; RsamacharChatbot/1.0)"},
                ) as client:
                    resp = await client.get(res.url)
                    if resp.status_code >= 400 or "html" not in resp.headers.get("content-type", ""):
                        return
                    raw_html = resp.text[:250_000]
            except Exception:
                return

            low_html = raw_html.lower()
            if any(marker in low_html for marker in _BOT_GATE_MARKERS):
                return

            soup = BeautifulSoup(raw_html, "html.parser")
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                tag.decompose()

            chosen: list[str] = []
            for p in soup.find_all(["p", "li", "td"]):
                txt = _MULTI_SPACE_RE.sub(" ", html.unescape(p.get_text(" ", strip=True))).strip()
                if len(txt) < 25 or len(txt) > 450:
                    continue
                low_txt = txt.lower()
                if _RATE_SIGNAL_RE.search(txt) or sum(1 for w in query_words if w in low_txt) >= 2:
                    if txt not in chosen:
                        chosen.append(txt)
                    if len(" ".join(chosen)) >= 900:
                        break

            if chosen:
                res.page_excerpt = "\n".join(chosen)

        await asyncio.gather(*(fetch_one(r) for r in results), return_exceptions=True)

    async def _search_serper(
        self,
        query: str,
        language: LanguageCode = "en",
        max_results: int = 4,
    ) -> list[WebSearchResult]:
        """Query Google Search via Serper.dev using SERPER_API_KEY."""
        hl = "hi" if language == "hi" else "en"
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.request_timeout_seconds,
                transport=self._transport,
            ) as client:
                resp = await client.post(
                    self.SERPER_ENDPOINT,
                    headers={
                        "X-API-KEY": self.settings.serper_api_key.strip(),
                        "Content-Type": "application/json",
                    },
                    json={"q": query, "gl": "in", "hl": hl, "num": max_results},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Serper Google Search failed: %s", exc)
            return []

        self.last_error = None
        results: list[WebSearchResult] = []

        answer_box = data.get("answerBox") or {}
        if isinstance(answer_box, dict) and (answer_box.get("answer") or answer_box.get("snippet")):
            results.append(
                WebSearchResult(
                    title=str(answer_box.get("title") or query),
                    url=str(answer_box.get("link") or "https://www.google.com/search?q=" + query),
                    snippet=str(answer_box.get("answer") or answer_box.get("snippet")),
                    source="Google Answer",
                )
            )

        knowledge_graph = data.get("knowledgeGraph") or {}
        if isinstance(knowledge_graph, dict) and knowledge_graph.get("description") and len(results) < max_results:
            kg_title = str(knowledge_graph.get("title") or query)
            kg_desc = str(knowledge_graph.get("description") or "").strip()
            kg_url = str(knowledge_graph.get("website") or knowledge_graph.get("descriptionLink") or "")
            if kg_desc and kg_url:
                results.append(
                    WebSearchResult(
                        title=kg_title,
                        url=kg_url,
                        snippet=kg_desc,
                        source="Google Knowledge Graph",
                    )
                )

        for item in data.get("organic", []):
            if len(results) >= max_results:
                break
            title = str(item.get("title") or "").strip()
            link = str(item.get("link") or "").strip()
            snippet = str(item.get("snippet") or "").strip()
            pub_date = str(item.get("date") or "").strip()
            if title and link:
                results.append(
                    WebSearchResult(
                        title=title,
                        url=link,
                        snippet=snippet or title,
                        source="Google Search",
                        published_at=pub_date,
                    )
                )

        return results[:max_results]

    @staticmethod
    def to_articles(results: list[WebSearchResult]) -> list[Article]:
        """Convert WebSearchResult items into Article objects for LLM context."""
        articles: list[Article] = []
        for idx, res in enumerate(results, start=1):
            extra = f"\n{res.page_excerpt}" if res.page_excerpt else ""
            body = (
                f"{res.snippet}{extra}\n(Source: {res.source}"
                + (f", Published: {res.published_at}" if res.published_at else "")
                + ")"
            )
            articles.append(
                Article(
                    id=-idx,
                    title=res.title,
                    clean_text=body,
                    paragraphs=[body],
                    summary=res.snippet,
                    full_url=res.url,
                    category=CategoryInfo(name=res.source, slug="web-search"),
                )
            )
        return articles

    @staticmethod
    def to_cards(results: list[WebSearchResult]) -> list[ArticleCard]:
        """Convert WebSearchResult items into ArticleCard objects for the chat UI."""
        return [
            ArticleCard(
                id=-idx,
                title=res.title,
                summary=res.snippet,
                category_name=res.source,
                category_slug="web-search",
                full_url=res.url,
                score=1.0,
            )
            for idx, res in enumerate(results, start=1)
        ]

    @staticmethod
    def format_fallback_reply(query: str, results: list[WebSearchResult], language: LanguageCode) -> str:
        """Format live Google Search results cleanly."""
        header = {
            "hi": f"'{query}' से जुड़ी ताज़ा जानकारी:",
            "hinglish": f"'{query}' se judi taaza jaankari:",
            "en": f"Here are the latest updates for '{query}':",
        }[language]
        lines = [header]
        for idx, res in enumerate(results, start=1):
            pub = f" ({res.published_at})" if res.published_at else ""
            snippet_line = f"\n   {res.snippet}" if res.snippet and res.snippet.lower() != res.title.lower() else ""
            lines.append(f"{idx}. **{res.title}** — {res.source}{pub}{snippet_line}")
        return "\n\n".join(lines)
