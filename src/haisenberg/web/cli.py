"""Try the web evidence plug-in from the command line: one search with the configured provider, mode and limits.

    uv run haisenberg-web search "boiling point of ethanol" [-k 4] [--json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from haisenberg.config import ConfigError, load_config
from haisenberg.web.plugin import WebEvidence, WebResult


def _at_least_one(text: str) -> int:
    if not text.strip().isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return int(text)


async def _search(web: WebEvidence, query: str, k: int | None) -> WebResult:
    try:
        return await web.search(query, k)
    finally:
        await web.aclose()


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="haisenberg-web", description="Search the web for evidence passages.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("search", help="passages from the pages a web search finds (web.provider, web.mode)")
    p.add_argument("query")
    p.add_argument("-k", type=_at_least_one, help="maximum number of passages, at least 1 (default: web.passages)")
    p.add_argument("--json", action="store_true", help="print the passages and the notes as JSON")
    args = parser.parse_args(argv)

    try:
        web = WebEvidence(load_config())
    except ConfigError as e:
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 1
    result = asyncio.run(_search(web, args.query, args.k))

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if not result.passages:
        print("no results")
    for r in result.passages:
        print(f"{r.label()}  [share {r.score:.2f}]")
        print(f"    {r.citation.url}")
        print("    " + r.text.replace("\n", "\n    "))
    for note in result.notes:
        print(f"note: {note}")
    if result.misses:
        print(f"misses: {result.misses}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
