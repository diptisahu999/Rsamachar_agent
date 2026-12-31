"""Tests for MySQL/MariaDB fallback DatabaseService."""

import asyncio
from typing import Any

from app.config import Settings
from app.database_service import DatabaseService, parse_mysql_url


class _FakeCursor:
    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self._responses = responses
        self.executed: list[tuple[str, Any]] = []
        self._last_rows: list[dict[str, Any]] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        if sql.startswith("SHOW COLUMNS FROM `articles`"):
            self._last_rows = self._responses.get("articles_cols", [])
        elif sql.startswith("SHOW COLUMNS FROM `categories`"):
            self._last_rows = self._responses.get("categories_cols", [])
        elif sql.strip().upper() == "SELECT 1":
            self._last_rows = [{"1": 1}]
        else:
            self._last_rows = self._responses.get("rows", [])

    def fetchall(self) -> list[dict[str, Any]]:
        return self._last_rows

    def fetchone(self) -> dict[str, Any] | None:
        return self._last_rows[0] if self._last_rows else None


class _FakeConnection:
    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self.cursor_obj = _FakeCursor(responses)
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def close(self) -> None:
        self.closed = True


def test_parse_mysql_url():
    parsed = parse_mysql_url("mysql+pymysql://dbuser:p%40ss@127.0.0.1:3307/rsamachar_db")
    assert parsed == {
        "host": "127.0.0.1",
        "port": 3307,
        "user": "dbuser",
        "password": "p@ss",
        "database": "rsamachar_db",
    }


def test_database_service_unconfigured_returns_empty():
    svc = DatabaseService(Settings(_env_file=None))
    assert svc.is_configured is False
    assert asyncio.run(svc.search_articles("Bihar train")) == []
    health = asyncio.run(svc.health_check())
    assert health == {"configured": False, "connected": False, "error": None}


def test_database_service_supports_laravel_db_env_aliases():
    settings = Settings(
        _env_file=None,
        db_connection="mysql",
        db_host="localhost",
        db_port=3306,
        db_database="lv_rsamachar",
        db_username="lv_rsamachar",
        db_password="e70]:599M1Y3",
    )
    svc = DatabaseService(settings)
    assert svc.is_configured is True
    params = svc._get_connection_params()
    assert params["host"] == "localhost"
    assert params["port"] == 3306
    assert params["database"] == "lv_rsamachar"
    assert params["user"] == "lv_rsamachar"
    assert params["password"] == "e70]:599M1Y3"


def test_database_service_queries_and_normalizes_articles():
    responses = {
        "articles_cols": [
            {"Field": "id"},
            {"Field": "title"},
            {"Field": "description"},
            {"Field": "slug"},
            {"Field": "is_breaking"},
            {"Field": "category_id"},
            {"Field": "deleted_at"},
        ],
        "categories_cols": [
            {"Field": "id"},
            {"Field": "name"},
            {"Field": "slug"},
        ],
        "rows": [
            {
                "id": 7001,
                "title": "बिहार में नई रेल सेवा शुरू",
                "description": "<p>बिहार और गुजरात के बीच नई ट्रेन शुरू हो गई है।</p>",
                "slug": "bihar-new-rail-service",
                "thumbnail": "articles/thumbnails/thumb_7001.jpg",
                "is_breaking": 1,
                "category_name": "राष्ट्रीय",
                "category_slug": "national",
            }
        ],
    }
    conns: list[_FakeConnection] = []

    def factory() -> _FakeConnection:
        c = _FakeConnection(responses)
        conns.append(c)
        return c

    settings = Settings(
        _env_file=None,
        mysql_host="127.0.0.1",
        mysql_user="root",
        mysql_database="rsamachar",
    )
    svc = DatabaseService(settings, connection_factory=factory)
    assert svc.is_configured is True

    results = asyncio.run(svc.search_articles("Bihar rail", category_slug="national", limit=5))
    assert len(results) == 1
    art = results[0]
    assert art.id == 7001
    assert art.is_breaking is True
    assert art.category.slug == "national"
    assert art.full_url == "https://rsamachar.com/national/news/bihar-new-rail-service"
    assert art.thumbnail_url == "https://test-admin.rsamachar.com/storage/articles/thumbnails/thumb_7001.jpg"
    assert "बिहार और गुजरात" in art.clean_text

    # Verify SQL joined categories, checked deleted_at IS NULL, and closed connection
    select_sql, params = conns[0].cursor_obj.executed[-1]
    assert "LEFT JOIN `categories` c ON a.`category_id` = c.`id`" in select_sql
    assert "a.`deleted_at` IS NULL" in select_sql
    assert "LOWER(c.`slug`) = LOWER(%s)" in select_sql
    assert "LIKE %s" in select_sql
    assert params[-2:] == (5, 0)
    assert conns[0].closed is True


def test_database_service_handles_connection_failure_gracefully():
    def failing_factory():
        raise RuntimeError("MySQL server unreachable")

    settings = Settings(_env_file=None, mysql_url="mysql://user:pass@127.0.0.1:3306/rsamachar")
    svc = DatabaseService(settings, connection_factory=failing_factory)

    assert asyncio.run(svc.get_articles()) == []
    assert svc.last_error == "MySQL server unreachable"
    health = asyncio.run(svc.health_check())
    assert health["configured"] is True
    assert health["connected"] is False
    assert "unreachable" in health["error"]


def test_database_service_filters_by_published_date():
    responses = {
        "articles_cols": [
            {"Field": "id"},
            {"Field": "title"},
            {"Field": "description"},
            {"Field": "published_at"},
            {"Field": "created_at"},
        ],
        "rows": [],
    }
    conns: list[_FakeConnection] = []

    def factory() -> _FakeConnection:
        c = _FakeConnection(responses)
        conns.append(c)
        return c

    settings = Settings(_env_file=None, mysql_host="127.0.0.1", mysql_user="u", mysql_database="db")
    svc = DatabaseService(settings, connection_factory=factory)
    asyncio.run(svc.get_articles(limit=4, published_date=(2026, 12, 29)))

    select_sql, params = conns[0].cursor_obj.executed[-1]
    assert "DATE(COALESCE(a.`published_at`, a.`created_at`)) = %s" in select_sql
    assert "2026-12-29" in params

