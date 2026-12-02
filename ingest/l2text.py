"""The literature store's HTML walker under its old name. It lives in haisenberg.l2.text, where the app can import
it too (the web evidence plug-in reads pages with it)."""

from haisenberg.l2.text import (
    BOUNDARY,
    MIN_CHARS,
    SKIP_CLASSES,
    SKIP_TAGS,
    STOP_HEADINGS,
    VOID,
    Block,
    blocks,
    chunks,
)

__all__ = ["BOUNDARY", "MIN_CHARS", "SKIP_CLASSES", "SKIP_TAGS", "STOP_HEADINGS", "VOID", "Block", "blocks", "chunks"]
