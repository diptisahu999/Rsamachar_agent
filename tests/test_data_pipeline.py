"""Tests for 3-tier DataPipelineService: 1. API -> 2. MySQL Database -> 3. Serper Google Search API."""

import asyncio

from app.article_service import ArticleService, normalize_article
from app.config import Settings
from app.data_pipeline import DataPipelineService
from app.database_service import DatabaseService
from app.web_search import WebSearchResult, WebSearchService


def _make_article(art_id: int, title: str, body: str, cat_slug: str = "national"):
    return normalize_article(
        {
            "id": art_id,
            "title": title,
            "description": f"<p>{body}</p>",
            "full_url": f"https://rsamachar.com/{cat_slug}/news/{art_id}",
            "category": {"name": "राष्ट्रीय", "slug": cat_slug},
        }
    )


class _StubArticleService(ArticleService):
    def __init__(self, settings: Settings, live=None, remote=None):
        super().__init__(settings)
        self._live = live or []
        self._remote = remote or []
        self.called = False

    async def get_live_articles(self, force_refresh: bool = False):
        self.called = True
        return self._live

    async def search_remote(self, search: str, limit: int = 10, offset: int = 0):
        self.called = True
        return self._remote


class _StubDatabaseService(DatabaseService):
    def __init__(self, settings: Settings, articles=None, configured: bool = True):
        super().__init__(settings)
        self._articles = articles or []
        self._configured = configured
        self.called = False

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def search_articles(self, query: str, **kwargs):
        self.called = True
        return self._articles

    async def get_articles(self, **kwargs):
        self.called = True
        return self._articles


class _StubWebSearchService(WebSearchService):
    def __init__(self, settings: Settings, results=None):
        super().__init__(settings)
        self._results = results or []
        self.called = False

    async def search(self, query: str, language: str = "en", max_results=None):
        self.called = True
        return self._results


def test_pipeline_step1_api_hit_skips_db_and_google():
    settings = Settings(_env_file=None, serper_api_key="serper-key")
    api_art = _make_article(101, "Bihar Railway Expansion", "Indian Railways approved two new trains in Bihar.")
    art_svc = _StubArticleService(settings, remote=[api_art])
    db_svc = _StubDatabaseService(settings, articles=[_make_article(202, "DB Article", "DB body")])
    web_svc = _StubWebSearchService(
        settings,
        results=[WebSearchResult(title="Web", url="https://example.com", snippet="Web snippet")],
    )

    pipeline = DataPipelineService(
        settings=settings,
        article_service=art_svc,
        database_service=db_svc,
        web_search_service=web_svc,
    )
    res = asyncio.run(pipeline.retrieve("Bihar train"))

    assert res.tier == "api"
    assert res.source == "live_api"
    assert res.articles[0].id == 101
    assert art_svc.called is True
    assert db_svc.called is False
    assert web_svc.called is False
    assert [a.tier for a in res.attempts] == ["api"]


def test_pipeline_step2_database_hit_when_api_misses_skips_google():
    settings = Settings(_env_file=None, serper_api_key="serper-key")
    db_art = _make_article(202, "Bihar Railway Update from MySQL", "Two new Bihar Express trains started.")
    art_svc = _StubArticleService(settings, live=[], remote=[])
    db_svc = _StubDatabaseService(settings, articles=[db_art])
    web_svc = _StubWebSearchService(
        settings,
        results=[WebSearchResult(title="Web", url="https://example.com", snippet="Web snippet")],
    )

    pipeline = DataPipelineService(
        settings=settings,
        article_service=art_svc,
        database_service=db_svc,
        web_search_service=web_svc,
    )
    res = asyncio.run(pipeline.retrieve("Bihar train"))

    assert res.tier == "database"
    assert res.source == "mysql_db"
    assert res.articles[0].id == 202
    assert art_svc.called is True
    assert db_svc.called is True
    assert web_svc.called is False
    assert [(a.tier, a.status) for a in res.attempts] == [("api", "miss"), ("database", "hit")]


def test_pipeline_step3_google_search_hit_when_api_and_db_miss():
    settings = Settings(_env_file=None, serper_api_key="serper-key")
    art_svc = _StubArticleService(settings, live=[], remote=[])
    db_svc = _StubDatabaseService(settings, articles=[])
    web_svc = _StubWebSearchService(
        settings,
        results=[
            WebSearchResult(
                title="Gold Rate Today India",
                url="https://example.com/gold",
                snippet="24K gold is Rs 79,000 per 10g.",
                source="Google Search",
            )
        ],
    )

    pipeline = DataPipelineService(
        settings=settings,
        article_service=art_svc,
        database_service=db_svc,
        web_search_service=web_svc,
    )
    res = asyncio.run(pipeline.retrieve("gold rate today"))

    assert res.tier == "google_search"
    assert res.source == "web_search"
    assert len(res.web_results) == 1
    assert "79,000" in res.articles[0].summary
    assert art_svc.called is True
    assert db_svc.called is True
    assert web_svc.called is True
    assert [(a.tier, a.status) for a in res.attempts] == [
        ("api", "miss"),
        ("database", "miss"),
        ("google_search", "hit"),
    ]


def test_pipeline_all_three_miss_returns_none_with_trace():
    settings = Settings(_env_file=None, serper_api_key="serper-key")
    art_svc = _StubArticleService(settings, live=[], remote=[])
    db_svc = _StubDatabaseService(settings, articles=[])
    web_svc = _StubWebSearchService(settings, results=[])

    pipeline = DataPipelineService(
        settings=settings,
        article_service=art_svc,
        database_service=db_svc,
        web_search_service=web_svc,
    )
    res = asyncio.run(pipeline.retrieve("unknown obscure topic"))

    assert res.tier == "none"
    assert res.articles == []
    assert [(a.tier, a.status) for a in res.attempts] == [
        ("api", "miss"),
        ("database", "miss"),
        ("google_search", "miss"),
    ]


def test_pipeline_live_intent_falls_back_to_global_live_db_articles():
    settings = Settings(_env_file=None)
    live_art = normalize_article(
        {
            "id": 4847,
            "title": "Live Update Headline",
            "description": "<p>Live coverage details.</p>",
            "full_url": "https://rsamachar.com/life-style/news/4847",
            "is_live_blog": True,
            "category": {"name": "लाइफस्टाइल", "slug": "life-style"},
        }
    )

    class CategoryFilteredStubDB(DatabaseService):
        @property
        def is_configured(self) -> bool:
            return True

        async def get_articles(self, category_slug=None, only_live=False, **kwargs):
            if only_live and category_slug in (None, "life-style"):
                return [live_art]
            return []

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=CategoryFilteredStubDB(settings),
        web_search_service=_StubWebSearchService(settings),
    )
    res = asyncio.run(pipeline.retrieve("लाइव अपडेट क्या है?", intent="live", target_category="international"))
    assert res.tier == "database"
    assert res.articles[0].id == 4847


def test_pipeline_search_falls_back_across_categories_when_active_category_has_no_match():
    settings = Settings(_env_file=None)
    odisha_art = _make_article(
        3946,
        "Odisha Development News",
        "Major infrastructure project announced in Odisha today.",
        cat_slug="national",
    )

    class CatDB(DatabaseService):
        @property
        def is_configured(self) -> bool:
            return True

        async def search_articles(self, query: str, category_slug=None, **kwargs):
            if category_slug == "international":
                return []
            return [odisha_art]

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=CatDB(settings),
        web_search_service=_StubWebSearchService(settings),
    )
    res = asyncio.run(
        pipeline.retrieve(
            "what is the lateast news of odisha today?",
            intent="search",
            target_category="international",
        )
    )
    assert res.tier == "database"
    assert res.articles[0].id == 3946


def test_pipeline_stale_db_for_today_query_uses_google_search_when_available():
    settings = Settings(_env_file=None, serper_api_key="serper-key", db_latest_max_age_days=7)
    old_odisha = normalize_article(
        {
            "id": 3946,
            "title": "Old Odisha Article",
            "description": "<p>Odisha news from July.</p>",
            "full_url": "https://rsamachar.com/national/news/3946",
            "published_at": "2026-07-28T17:20:00",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=_StubDatabaseService(settings, articles=[old_odisha]),
        web_search_service=_StubWebSearchService(
            settings,
            results=[
                WebSearchResult(
                    title="Odisha Today News Dec 2026",
                    url="https://example.com/odisha-today",
                    snippet="Latest Odisha updates today.",
                    source="Google Search",
                )
            ],
        ),
    )
    res = asyncio.run(pipeline.retrieve("what is the lateast news of odisha today?"))
    assert res.tier == "google_search"
    assert res.articles[0].title == "Odisha Today News Dec 2026"
    assert [(a.tier, a.status) for a in res.attempts] == [
        ("api", "miss"),
        ("database", "miss"),
        ("google_search", "hit"),
    ]


def test_pipeline_explicit_date_mismatch_in_db_uses_google_search():
    settings = Settings(_env_file=None, serper_api_key="serper-key", db_latest_max_age_days=7)
    nov_art = normalize_article(
        {
            "id": 4847,
            "title": "Odisha News November",
            "description": "<p>Odisha news from November.</p>",
            "full_url": "https://rsamachar.com/national/news/4847",
            "published_at": "2026-11-25T06:05:52",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=_StubDatabaseService(settings, articles=[nov_art]),
        web_search_service=_StubWebSearchService(
            settings,
            results=[
                WebSearchResult(
                    title="Odisha News 23 Dec 2026",
                    url="https://example.com/odisha-23-dec",
                    snippet="Odisha news for 23 December 2026.",
                    source="Google Search",
                )
            ],
        ),
    )
    res = asyncio.run(pipeline.retrieve("Odisha news 23 Dec 2026"))
    assert res.tier == "google_search"
    assert res.articles[0].title == "Odisha News 23 Dec 2026"


def test_pipeline_stale_db_for_today_query_without_serper_returns_most_recent_db_news():
    settings = Settings(_env_file=None, serper_api_key="", db_latest_max_age_days=7)
    recent_db_art = normalize_article(
        {
            "id": 4847,
            "title": "Most Recent DB Article",
            "description": "<p>Recent news stored in database.</p>",
            "full_url": "https://rsamachar.com/life-style/news/4847",
            "published_at": "2026-11-25T06:11:47",
            "category": {"name": "लाइफस्टाइल", "slug": "life-style"},
        }
    )

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=_StubDatabaseService(settings, articles=[recent_db_art]),
        web_search_service=WebSearchService(settings),
    )
    res = asyncio.run(pipeline.retrieve("aaj ka taja khabar kiya he", intent="latest"))
    assert res.tier == "database"
    assert res.articles[0].id == 4847
    assert [(a.tier, a.status) for a in res.attempts] == [
        ("api", "miss"),
        ("database", "hit"),
    ]


def test_pipeline_parso_query_filters_api_and_queries_db_for_two_days_ago():
    from datetime import datetime, timedelta

    settings = Settings(_env_file=None)
    today = datetime.now()
    parso = today - timedelta(days=2)
    today_str = today.strftime("%Y-%m-%dT10:00:00")
    parso_str = parso.strftime("%Y-%m-%dT10:00:00")
    expected_tuple = (parso.year, parso.month, parso.day)

    today_art = normalize_article(
        {
            "id": 9991,
            "title": "Today News",
            "description": "<p>Published today.</p>",
            "full_url": "https://rsamachar.com/national/news/9991",
            "published_at": today_str,
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )
    parso_art = normalize_article(
        {
            "id": 9980,
            "title": "Parso News",
            "description": "<p>Published two days ago.</p>",
            "full_url": "https://rsamachar.com/national/news/9980",
            "published_at": parso_str,
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )

    class DateStubDB(DatabaseService):
        @property
        def is_configured(self) -> bool:
            return True

        async def get_articles(self, published_date=None, **kwargs):
            assert published_date == expected_tuple
            return [parso_art]

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[today_art], remote=[]),
        database_service=DateStubDB(settings),
        web_search_service=_StubWebSearchService(settings),
    )
    res = asyncio.run(pipeline.retrieve("mujhe parso ka news chahiye", intent="latest"))
    assert res.tier == "database"
    assert res.articles[0].id == 9980
    assert [(a.tier, a.status) for a in res.attempts] == [("api", "miss"), ("database", "hit")]


def test_pipeline_explicit_date_query_fetches_db_by_date_and_llm_rewrites_unknown_topic():
    from app.llm_service import LLMService

    settings = Settings(_env_file=None, llm_provider="anthropic", anthropic_auth_token="sk-test")
    dec12_art = normalize_article(
        {
            "id": 8801,
            "title": "12 December Headline",
            "description": "<p>Important event on 12 December.</p>",
            "full_url": "https://rsamachar.com/national/news/8801",
            "published_at": "2026-12-12T09:00:00",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )
    kisan_art = normalize_article(
        {
            "id": 8802,
            "title": "किसान आंदोलन और कृषि नीति पर बड़ी बैठक",
            "description": "<p>किसानों के मुद्दों पर सरकार ने बैठक की।</p>",
            "full_url": "https://rsamachar.com/national/news/8802",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )

    class StubDB(DatabaseService):
        @property
        def is_configured(self) -> bool:
            return True

        async def get_articles(self, published_date=None, **kwargs):
            if published_date == (2026, 12, 12):
                return [dec12_art]
            return []

        async def search_articles(self, query: str, **kwargs):
            if "किसान" in query:
                return [kisan_art]
            return []

    class StubLLM(LLMService):
        async def extract_search_keywords(self, query: str):
            return "किसान आंदोलन कृषि"

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=StubDB(settings),
        web_search_service=_StubWebSearchService(settings),
        llm_service=StubLLM(settings),
    )

    # 1. Explicit date query ("mujhe 12 dec ka news chahiye") -> intent="latest" + published_date=(2026, 12, 12)
    from app.search_engine import detect_intent

    intent_12, cat_12 = detect_intent("mujhe 12 dec ka news chahiye")
    assert intent_12 == "latest"
    res_12 = asyncio.run(pipeline.retrieve("mujhe 12 dec ka news chahiye", intent=intent_12, target_category=cat_12))
    assert res_12.tier == "database"
    assert res_12.articles[0].id == 8801

    # 2. Natural question needing keyword rewrite -> LLM extracts Hindi keywords -> DB returns kisan_art
    res_kisan = asyncio.run(pipeline.retrieve("what is happening with agriculture agitation?", intent="search"))
    assert res_kisan.tier == "database"
    assert res_kisan.articles[0].id == 8802


def test_pipeline_education_date_and_state_search_across_api_db_and_web():
    settings = Settings(_env_file=None, tavily_api_key="tvly-test-key", web_search_enabled=True)
    edu_art = normalize_article(
        {
            "id": 8850,
            "title": "यूपी बोर्ड परीक्षा 2026 के लिए नई गाइडलाइन जारी",
            "description": "<p>उत्तर प्रदेश में छात्रों और स्कूलों के लिए शिक्षा विभाग का आदेश।</p>",
            "full_url": "https://rsamachar.com/national/news/8850",
            "published_at": "2026-12-30T10:00:00",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )

    class EduDB(DatabaseService):
        @property
        def is_configured(self) -> bool:
            return True

        async def get_articles(self, category_slug=None, published_date=None, **kwargs):
            return []

        async def search_articles(self, query: str, published_date=None, **kwargs):
            if published_date == (2026, 12, 30) and ("education" in query.lower() or "शिक्षा" in query):
                return [edu_art]
            return []

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=EduDB(settings),
        web_search_service=_StubWebSearchService(settings),
    )
    from app.search_engine import detect_intent

    intent_edu, cat_edu = detect_intent("30 dec education news")
    assert intent_edu == "category"
    assert cat_edu == "education"
    res_db = asyncio.run(pipeline.retrieve("30 dec education news", intent=intent_edu, target_category=cat_edu))
    assert res_db.tier == "database"
    assert res_db.articles[0].id == 8850

    # If DB has no match for another date (31 dec), falls through to Step 3 Web Search with resolved date
    captured_queries = []

    class CapturingWeb(WebSearchService):
        async def search(self, query: str, language="en", max_results=None):
            captured_queries.append(query)
            return [WebSearchResult(title="31 Dec Education News", url="https://example.com/edu", snippet="Exam update")]

    pipeline2 = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=EduDB(settings),
        web_search_service=CapturingWeb(settings),
    )
    res_web = asyncio.run(pipeline2.retrieve("31 dec education news", intent="category", target_category="education"))
    assert res_web.tier == "google_search"
    assert "2026-12-31" in captured_queries[0]


def test_pipeline_google_gemini_query_skips_unrelated_db_update_articles_and_uses_web_search():
    from app.llm_service import LLMService

    settings = Settings(
        _env_file=None,
        tavily_api_key="tvly-test-key",
        web_search_enabled=True,
        llm_provider="anthropic",
        anthropic_auth_token="sk-test",
    )
    unrelated_pm_art = normalize_article(
        {
            "id": 9200,
            "title": "PM मोदी का बड़ा तोहफा, एक करोड़ महिलाओं के खाते में पहुंचे ₹10-10 हजार",
            "description": "<p>उत्तर प्रदेश की महिलाओं के लिए योजना।</p><p>खबर अपडेट</p>",
            "full_url": "https://rsamachar.com/national/news/9200",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )

    class StubDB(DatabaseService):
        @property
        def is_configured(self) -> bool:
            return True

        async def search_articles(self, query: str, **kwargs):
            return [unrelated_pm_art]

    class StubLLM(LLMService):
        async def extract_search_keywords(self, query: str):
            return "गूगल जेमिनी अपडेट न्यूज़ Google Gemini update"

    pipeline = DataPipelineService(
        settings=settings,
        article_service=_StubArticleService(settings, live=[], remote=[]),
        database_service=StubDB(settings),
        web_search_service=_StubWebSearchService(
            settings,
            results=[
                WebSearchResult(
                    title="Google Gemini Latest Updates",
                    url="https://example.com/gemini",
                    snippet="Latest Google Gemini release highlights.",
                    source="Web Search",
                )
            ],
        ),
        llm_service=StubLLM(settings),
    )
    res = asyncio.run(pipeline.retrieve("what is the google gemini latest news??", intent="search"))
    assert res.tier == "google_search"
    assert res.articles[0].title == "Google Gemini Latest Updates"









