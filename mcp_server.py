"""Convenience entrypoint to run the Rsamachar MCP server (`python mcp_server.py`)."""

from app.mcp_server import main, mcp

__all__ = ["mcp", "main"]

if __name__ == "__main__":
    main()
