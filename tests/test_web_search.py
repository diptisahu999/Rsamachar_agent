"""Tests for Serper-only Google Search fallback and RSS parsing."""

import asyncio
import json

import httpx

from app.config import Settings
from app.web_search import WebSearchResult, WebSearchService, parse_rss_items


def test_parse_rss_items():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Gold Rate Today: 24K Gold at Rs 78,500 per 10g - Goodreturns</title>
          <link>https://example.com/gold-rate</link>
          <pubDate>Mon, 21 Dec 2026 08:00:00 GMT</pubDate>
          <description><![CDATA[<a href="https://example.com">24K gold rate today in India is Rs 78,500 per 10 grams</a>]]></description>
          <source url="https://example.com">Goodreturns</source>
        </item>
      </channel>
    </rss>
    """
    items = parse_rss_items(xml)
    assert len(items) == 1
    assert items[0].source == "Goodreturns"
    assert "78,500" in items[0].snippet
    assert items[0].url == "https://example.com/gold-rate"


def test_web_search_conversions_and_fallback_reply():
    results = [
        WebSearchResult(
            title="Gold Price Today India",
            url="https://example.com/gold",
            snippet="24K gold is Rs 78,500 per 10g.",
            source="Google Search",
        )
    ]
    articles = WebSearchService.to_articles(results)
    cards = WebSearchService.to_cards(results)
    assert len(articles) == 1
    assert articles[0].id == -1
    assert cards[0].category_name == "Google Search"

    reply = WebSearchService.format_fallback_reply("gold price", results, "en")
    assert "78,500" in reply
    assert "No matching Rsamachar article" not in reply


def test_serper_only_requires_key_and_parses_google_results():
    # Without SERPER_API_KEY, search returns [] without hitting RSS/other endpoints.
    no_key_svc = WebSearchService(Settings(_env_file=None, serper_api_key=""))
    assert asyncio.run(no_key_svc.search("today gold price")) == []
    assert "SERPER_API_KEY" in (no_key_svc.last_error or "")

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "answerBox": {
                    "title": "Gold Rate Today",
                    "answer": "₹78,500 per 10 grams (24K)",
                    "link": "https://example.com/gold-answer",
                },
                "organic": [
                    {
                        "title": "Gold Price in India Today",
                        "link": "https://example.com/gold-organic",
                        "snippet": "24K gold stands at ₹78,500 per 10g.",
                        "date": "1 hour ago",
                    }
                ],
            },
        )

    svc = WebSearchService(
        Settings(_env_file=None, serper_api_key="serper-secret-key"),
        transport=httpx.MockTransport(handler),
    )
    results = asyncio.run(svc.search("today gold prize", language="en", max_results=3))
    assert captured["url"] == "https://google.serper.dev/search"
    assert captured["api_key"] == "serper-secret-key"
    assert captured["body"]["q"] == "today gold price"
    assert len(results) == 2
    assert results[0].source == "Google Answer"
    assert "78,500" in results[0].snippet
    assert results[1].published_at == "1 hour ago"


def test_tavily_search_parses_answer_and_results():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "answer": "Claude Whiteboards is an interactive drawing and diagramming canvas feature.",
                "results": [
                    {
                        "title": "Introducing Claude Whiteboards",
                        "url": "https://example.com/claude-whiteboards",
                        "content": "Create diagrams and sketches collaboratively.",
                        "published_date": "2026-12-20",
                    }
                ],
            },
        )

    svc = WebSearchService(
        Settings(_env_file=None, web_search_enabled=True, tavily_api_key="tvly-test-key"),
        transport=httpx.MockTransport(handler),
    )
    assert svc.is_configured is True
    results = asyncio.run(svc.search("Claude Whiteboards", language="en", max_results=3))
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["body"]["api_key"] == "tvly-test-key"
    assert len(results) == 2
    assert "canvas feature" in results[0].snippet
    assert results[1].published_at == "2026-12-20"


def test_normalize_web_query_fixes_typos_and_relative_month():
    from datetime import datetime, timedelta

    last_month = (datetime.now().replace(day=1) - timedelta(days=1)).strftime("%B %Y")
    norm = WebSearchService._normalize_web_query("in which movie is relaised in last month")
    assert "released" in norm
    assert last_month in norm


