"""MySQL / MariaDB fallback database service (Step 2 in API -> DB -> Google Search pipeline)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urlparse

from app.article_service import normalize_article
from app.config import Settings, get_settings
from app.models import Article
from app.search_engine import _extract_keywords, extract_remote_search_term

logger = logging.getLogger(__name__)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(name: str, label: str) -> str:
    cleaned = name.strip()
    if not _SAFE_IDENT_RE.match(cleaned):
        raise ValueError(f"Invalid SQL {label} identifier: {name!r}")
    return cleaned


def parse_mysql_url(url: str) -> dict[str, Any]:
    """Parse mysql:// or mysql+pymysql:// connection URL into pymysql kwargs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"mysql", "mysql+pymysql", "mariadb", "mariadb+pymysql"}:
        raise ValueError(f"Unsupported MySQL URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError("MYSQL_URL is missing a hostname")
    database = parsed.path.lstrip("/")
    if not database:
        raise ValueError("MYSQL_URL is missing a database name")
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": unquote(database),
    }


class DatabaseService:
    """Queries an external MySQL/MariaDB database when the Rsamachar API returns no data."""

    def __init__(
        self,
        settings: Settings | None = None,
        connection_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._connection_factory = connection_factory
        self._schema_cache: dict[str, Any] | None = None
        self.last_error: str | None = None

    @property
    def is_configured(self) -> bool:
        """Return True if a connection factory or MySQL credentials are configured."""
        return self._connection_factory is not None or self.settings.is_mysql_configured

    def _get_connection_params(self) -> dict[str, Any]:
        if self.settings.mysql_url.strip():
            params = parse_mysql_url(self.settings.mysql_url)
        else:
            params = {
                "host": self.settings.effective_mysql_host,
                "port": self.settings.effective_mysql_port,
                "user": self.settings.effective_mysql_user,
                "password": self.settings.effective_mysql_password,
                "database": self.settings.effective_mysql_database,
            }
        timeout = max(1, int(self.settings.request_timeout_seconds))
        params.update(
            {
                "charset": "utf8mb4",
                "connect_timeout": timeout,
                "read_timeout": timeout,
            }
        )
        return params

    def _connect(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory()

        import pymysql
        import pymysql.cursors

        params = self._get_connection_params()
        params["cursorclass"] = pymysql.cursors.DictCursor
        return pymysql.connect(**params)

    def _inspect_schema(self, cursor: Any) -> dict[str, Any]:
        """Inspect articles and optional categories table columns once and cache them."""
        if self._schema_cache is not None:
            return self._schema_cache

        articles_table = _validate_identifier(self.settings.mysql_articles_table, "articles table")
        categories_table = _validate_identifier(self.settings.mysql_categories_table, "categories table")

        cursor.execute(f"SHOW COLUMNS FROM `{articles_table}`")
        art_cols = {str(row.get("Field") or row.get("field") or "").lower() for row in cursor.fetchall()}

        cat_cols: set[str] = set()
        if "category_id" in art_cols:
            try:
                cursor.execute(f"SHOW COLUMNS FROM `{categories_table}`")
                cat_cols = {str(row.get("Field") or row.get("field") or "").lower() for row in cursor.fetchall()}
            except Exception:
                cat_cols = set()

        self._schema_cache = {
            "articles_table": articles_table,
            "categories_table": categories_table,
            "art_cols": art_cols,
            "cat_cols": cat_cols,
        }
        return self._schema_cache

    def _resolve_media_url(self, value: Any) -> str | None:
        """Convert relative DB storage paths (e.g. articles/thumbnails/...) into full URLs."""
        if not value:
            return None
        text = str(value).strip()
        if not text:
            return None
        if text.startswith(("http://", "https://", "//")):
            return text
        storage_base = self.settings.mysql_storage_base_url.strip().rstrip("/")
        if not storage_base:
            parsed = urlparse(self.settings.rsamachar_api_url)
            if parsed.scheme and parsed.netloc:
                storage_base = f"{parsed.scheme}://{parsed.netloc}/storage"
        if storage_base:
            cleaned = text.lstrip("/")
            if cleaned.startswith("storage/"):
                cleaned = cleaned[len("storage/") :]
            return f"{storage_base}/{cleaned}"
        return text

    def _row_to_article(self, row: dict[str, Any]) -> Article:
        """Normalize a MySQL row dictionary into an Article model."""
        # Lowercase key access helper while preserving original values.
        norm_row = {str(k).lower(): v for k, v in row.items()}

        cat_name = (
            norm_row.get("category_name")
            or norm_row.get("cat_name")
            or norm_row.get("category")
            or "समाचार"
        )
        cat_slug = (
            norm_row.get("category_slug")
            or norm_row.get("cat_slug")
            or "news"
        )
        if isinstance(cat_name, dict):
            cat_slug = cat_name.get("slug", cat_slug)
            cat_name = cat_name.get("name", "समाचार")

        base_url = self.settings.mysql_base_article_url.rstrip("/") or "https://rsamachar.com"
        full_url = str(norm_row.get("full_url") or norm_row.get("url") or "").strip()
        if not full_url and norm_row.get("slug"):
            slug = str(norm_row["slug"]).lstrip("/")
            full_url = f"{base_url}/{cat_slug}/news/{slug}"
        elif full_url.startswith("/"):
            full_url = f"{base_url}{full_url}"
        elif not full_url:
            full_url = f"{base_url}/"

        thumbnail_url = self._resolve_media_url(norm_row.get("thumbnail_url") or norm_row.get("thumbnail"))
        image_url = self._resolve_media_url(norm_row.get("image_url") or norm_row.get("image"))

        raw_payload = {
            "id": norm_row["id"],
            "title": norm_row.get("title") or "",
            "color_title": norm_row.get("color_title"),
            "sub_title": norm_row.get("sub_title"),
            "is_breaking": norm_row.get("is_breaking", False),
            "brief_description": (
                norm_row.get("brief_description")
                or norm_row.get("short_description")
                or norm_row.get("summary")
            ),
            "description": (
                norm_row.get("description")
                or norm_row.get("content")
                or norm_row.get("body")
                or ""
            ),
            "full_url": full_url,
            "index": norm_row.get("index") or norm_row.get("sort_order") or 0,
            "thumbnail_url": thumbnail_url,
            "image_url": image_url,
            "is_live_blog": norm_row.get("is_live_blog", False),
            "live_status": norm_row.get("live_status"),
            "published_at": norm_row.get("published_at") or norm_row.get("created_at"),
            "category": {
                "name": str(cat_name or "समाचार"),
                "slug": str(cat_slug or "news"),
            },
        }
        return normalize_article(raw_payload)

    def _query_articles_sync(
        self,
        search: str | None = None,
        category_slug: str | None = None,
        only_breaking: bool = False,
        only_live: bool = False,
        limit: int = 20,
        offset: int = 0,
        published_date: tuple[int, int, int] | None = None,
    ) -> list[Article]:
        if not self.is_configured:
            return []

        conn = None
        try:
            conn = self._connect()
            with conn.cursor() as cursor:
                custom_sql = self.settings.mysql_custom_query.strip()
                if custom_sql:
                    params: dict[str, Any] = {
                        "search": f"%{(search or '').strip()}%",
                        "category": (category_slug or "").strip(),
                        "limit": int(limit),
                        "offset": int(offset),
                    }
                    if "%(" in custom_sql:
                        cursor.execute(custom_sql, params)
                    else:
                        cursor.execute(custom_sql)
                    rows = cursor.fetchall()
                else:
                    schema = self._inspect_schema(cursor)
                    art_table = schema["articles_table"]
                    cat_table = schema["categories_table"]
                    art_cols: set[str] = schema["art_cols"]
                    cat_cols: set[str] = schema["cat_cols"]

                    has_cat_join = bool("category_id" in art_cols and cat_cols)
                    select_parts = ["a.*"]
                    join_clause = ""
                    if has_cat_join:
                        join_clause = f" LEFT JOIN `{cat_table}` c ON a.`category_id` = c.`id`"
                        if "name" in cat_cols:
                            select_parts.append("c.`name` AS `category_name`")
                        if "slug" in cat_cols:
                            select_parts.append("c.`slug` AS `category_slug`")

                    where_clauses: list[str] = []
                    sql_params: list[Any] = []

                    if "deleted_at" in art_cols:
                        where_clauses.append("a.`deleted_at` IS NULL")

                    status_val = self.settings.mysql_status_filter.strip()
                    if status_val and "status" in art_cols:
                        where_clauses.append("CAST(a.`status` AS CHAR) = %s")
                        sql_params.append(status_val)

                    if only_breaking and "is_breaking" in art_cols:
                        where_clauses.append("LOWER(CAST(a.`is_breaking` AS CHAR)) IN ('1', 'true', 'yes')")

                    if only_live and "is_live_blog" in art_cols:
                        where_clauses.append("LOWER(CAST(a.`is_live_blog` AS CHAR)) IN ('1', 'true', 'yes')")

                    if published_date is not None:
                        date_str = f"{published_date[0]:04d}-{published_date[1]:02d}-{published_date[2]:02d}"
                        if "published_at" in art_cols and "created_at" in art_cols:
                            where_clauses.append("DATE(COALESCE(a.`published_at`, a.`created_at`)) = %s")
                            sql_params.append(date_str)
                        elif "published_at" in art_cols:
                            where_clauses.append("DATE(a.`published_at`) = %s")
                            sql_params.append(date_str)
                        elif "created_at" in art_cols:
                            where_clauses.append("DATE(a.`created_at`) = %s")
                            sql_params.append(date_str)

                    if category_slug:
                        cat_clean = category_slug.strip()
                        if has_cat_join and "slug" in cat_cols:
                            where_clauses.append(
                                "(LOWER(c.`slug`) = LOWER(%s) OR REPLACE(LOWER(c.`slug`), '-', '') = REPLACE(LOWER(%s), '-', ''))"
                            )
                            sql_params.extend([cat_clean, cat_clean])
                        elif "category_slug" in art_cols:
                            where_clauses.append(
                                "(LOWER(a.`category_slug`) = LOWER(%s) OR REPLACE(LOWER(a.`category_slug`), '-', '') = REPLACE(LOWER(%s), '-', ''))"
                            )
                            sql_params.extend([cat_clean, cat_clean])

                    if search and search.strip():
                        searchable = [
                            col
                            for col in (
                                "title",
                                "sub_title",
                                "brief_description",
                                "short_description",
                                "summary",
                                "description",
                                "content",
                                "body",
                                "slug",
                                "state",
                                "city",
                            )
                            if col in art_cols
                        ]
                        terms: list[str] = []
                        core = extract_remote_search_term(search.strip())
                        if core:
                            terms.append(core)
                        for tok in core.split():
                            if len(tok) >= 2 and tok not in terms:
                                terms.append(tok)
                        for kw in _extract_keywords(search.strip()):
                            if len(kw) >= 2 and kw not in terms:
                                terms.append(kw)
                        if not terms:
                            terms = [search.strip()]

                        if searchable and terms:
                            term_groups: list[str] = []
                            for term in terms[:8]:
                                like_val = f"%{term}%"
                                col_ors = " OR ".join(f"a.`{col}` LIKE %s" for col in searchable)
                                term_groups.append(f"({col_ors})")
                                sql_params.extend([like_val] * len(searchable))
                            where_clauses.append("(" + " OR ".join(term_groups) + ")")

                    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                    if "published_at" in art_cols and "created_at" in art_cols:
                        order_col = "COALESCE(a.`published_at`, a.`created_at`) DESC, a.`id` DESC"
                    elif "published_at" in art_cols:
                        order_col = "a.`published_at` DESC, a.`id` DESC"
                    elif "created_at" in art_cols:
                        order_col = "a.`created_at` DESC, a.`id` DESC"
                    else:
                        order_col = "a.`id` DESC"
                    sql = (
                        f"SELECT {', '.join(select_parts)} FROM `{art_table}` a"
                        f"{join_clause}{where_sql} ORDER BY {order_col} LIMIT %s OFFSET %s"
                    )
                    sql_params.extend([int(limit), int(offset)])
                    cursor.execute(sql, tuple(sql_params))
                    rows = cursor.fetchall()

            articles: list[Article] = []
            for row in rows:
                if not isinstance(row, dict) or "id" not in {str(k).lower() for k in row}:
                    continue
                try:
                    articles.append(self._row_to_article(row))
                except Exception as exc:
                    logger.warning("Skipping malformed MySQL row %s: %s", row.get("id"), exc)

            self.last_error = None
            return articles
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("MySQL query failed: %s", exc)
            return []
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    async def get_articles(
        self,
        limit: int = 20,
        offset: int = 0,
        category_slug: str | None = None,
        only_breaking: bool = False,
        only_live: bool = False,
        published_date: tuple[int, int, int] | None = None,
    ) -> list[Article]:
        """Fetch recent articles from MySQL/MariaDB asynchronously."""
        return await asyncio.to_thread(
            self._query_articles_sync,
            None,
            category_slug,
            only_breaking,
            only_live,
            limit,
            offset,
            published_date,
        )

    async def search_articles(
        self,
        query: str,
        category_slug: str | None = None,
        only_breaking: bool = False,
        only_live: bool = False,
        limit: int = 10,
        published_date: tuple[int, int, int] | None = None,
    ) -> list[Article]:
        """Search matching articles in MySQL/MariaDB asynchronously."""
        if not query.strip():
            return []
        return await asyncio.to_thread(
            self._query_articles_sync,
            query.strip(),
            category_slug,
            only_breaking,
            only_live,
            limit,
            0,
            published_date,
        )

    def _health_check_sync(self) -> dict[str, Any]:
        if not self.is_configured:
            return {"configured": False, "connected": False, "error": None}
        conn = None
        try:
            conn = self._connect()
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
            self.last_error = None
            return {"configured": True, "connected": True, "error": None}
        except Exception as exc:
            self.last_error = str(exc)
            return {"configured": True, "connected": False, "error": str(exc)}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    async def health_check(self) -> dict[str, Any]:
        """Check whether MySQL/MariaDB is configured and reachable."""
        return await asyncio.to_thread(self._health_check_sync)
