from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .app import build_session_choices, create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claude-code-viewer",
        description="Render Claude Code session JSONL files as a web app (from files or directories).",
    )
    parser.add_argument(
        "sessions",
        nargs="+",
        help="Path(s) to session JSONL files or directories containing top-level session JSONL files",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--title", default="Claude Code Sessions", help="Page title")
    parser.add_argument(
        "--no-open-browser",
        action="store_true",
        help="Do not open a browser tab automatically.",
    )
    parser.add_argument(
        "--top-level-only",
        action="store_true",
        help="Do not load nested subagent sessions or tool-result text files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    session_sources = [Path(path).expanduser() for path in args.sessions]
    missing = [path for path in session_sources if not path.exists()]
    if missing:
        parser.error("Missing path(s): " + ", ".join(str(path) for path in missing))

    choices, discovery_errors = build_session_choices(session_sources)
    if not choices:
        parser.error(
            "No loadable conversations were found. "
            + (" ".join(discovery_errors) if discovery_errors else "")
        )

    app = create_app(
        session_sources,
        title=args.title,
        include_related=not args.top_level_only,
    )

    if not args.no_open_browser:
        url = f"http://{args.host}:{args.port}/"
        threading.Timer(0.5, lambda: webbrowser.open(url, new=2)).start()

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
