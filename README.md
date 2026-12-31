# Rsamachar AI News Chatbot

A multilingual (**Hindi, English, and Hinglish**) news chatbot built on top of the Rsamachar articles API (`https://test-admin.rsamachar.com/api/v1/py-articles-list`), featuring a **FastAPI** backend, a modern **Web Chat UI**, an **embeddable Shadow-DOM chat widget** (`widget.js`), and a hybrid search + optional LLM (Gemini / OpenAI) RAG engine.

## Features

- **3-Tier Data Pipeline (API -> MySQL DB -> Serper Google Search)** + **MCP Server**:
  1. **Rsamachar Live API** (`RSAMACHAR_API_URL`) is queried first (with optional Bearer/custom header auth and TTL caching).
  2. **MySQL / MariaDB Database** (`MYSQL_URL` or `MYSQL_HOST`/`MYSQL_USER`/`MYSQL_PASSWORD`/`MYSQL_DATABASE`) is queried automatically when the live API fails or returns no matching data.
  3. **Serper.dev Google Search API** (`SERPER_API_KEY`) is called when neither the API nor the database has matching data.
  Exposed both inside the FastAPI chatbot and as a standalone **Model Context Protocol (MCP)** server (`mcp_server.py`).
- **Clean HTML Extraction**: Strips raw HTML tags, `&nbsp;`, social embed URLs, and `"यह भी पढ़ें-"` promo links using BeautifulSoup.
- **Hindi, English & Hinglish Search Out-of-the-Box**: Pure-Python Devanagari-to-Latin phonetic romanization, bilingual concept expansion, char n-gram TF-IDF, and fuzzy matching — works with **zero LLM API keys** and no compiled ML DLLs.
- **Optional LLM RAG**: Supports **Anthropic Claude** (including custom `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` routers), **Google Gemini** (`GEMINI_API_KEY`), or **OpenAI** (`OPENAI_API_KEY`) via `.env` for natural translated/summarized answers grounded strictly in Rsamachar articles or live Google Search results.
- **Web UI + Embeddable Widget**: Full-page news assistant at `/` and a one-line `<script>` widget at `/static/widget.js`.

## Quick Start

1. Create a `.env` file from `.env.example` (optional — works without any API keys):
   ```powershell
   Copy-Item .env.example .env
   ```

2. Install dependencies (if not already installed):
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Run the FastAPI server:
   ```powershell
   python -m uvicorn app.main:app --reload --port 8000
   ```

4. Open in browser:
   - **Web Chat UI**: `http://localhost:8000/`
   - **API Docs (Swagger)**: `http://localhost:8000/docs`

## Embed Widget on `rsamachar.com`

Paste before `</body>` on your site:

```html
<script
  src="http://localhost:8000/static/widget.js"
  data-api="http://localhost:8000"
  data-title="Rsamachar AI"
  defer
></script>
```

## API Endpoints

- `GET /health` — Service status, article count, feed source (`live_api` / `sample_fallback`), active LLM provider
- `GET /api/articles` — List/filter articles (`?category=`, `?breaking=true`, `?live=true`, `?search=` / `?q=`, `?limit=`, `?offset=`)
- `GET /api/categories` — Category list with article counts
- `POST /api/refresh` — Force-refresh articles from the Rsamachar API
- `POST /api/chat` — Multilingual chat endpoint (`message`, `history`, `language`, `category`, `use_llm`)
- `POST /api/chat/stream` — Server-Sent Events (`text/event-stream`) streaming chat endpoint (`start`, `delta`, `done`)

## Run MCP Server (API -> MySQL DB -> Serper Google Search)

Run as a standard `stdio` MCP server (for Claude Desktop, Cursor, Antigravity, VS Code, etc.):

```powershell
python mcp_server.py
```

Or run over Streamable HTTP / SSE:

```powershell
python mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8001
```

Example MCP client config:

```json
{
  "mcpServers": {
    "rsamachar-data-pipeline": {
      "command": "python",
      "args": ["C:/Project/Python/Rsamachar_chatbot/mcp_server.py"]
    }
  }
}
```

Exposed MCP tools:
- `get_news_data` — Runs the 3-step pipeline (`1. Rsamachar API -> 2. MySQL Database -> 3. Serper Google Search API`) and returns the matched records plus an `attempts` audit trace.
- `call_rsamachar_api` — Query Step 1 (Rsamachar Live API) directly.
- `query_database` — Query Step 2 (MySQL/MariaDB database) directly.
- `google_search` — Query Step 3 (Serper.dev Google Search API) directly.
- `pipeline_status` — Check configuration and connectivity for all 3 tiers.

## Run Tests

```powershell
python -m pytest -v
```
