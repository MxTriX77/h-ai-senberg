"""Web evidence: search through a configured provider, fetch result pages, passages marked as web sources, a cache
with a replay mode. Answers use it through the search_web tool on the web route only (haisenberg.tools.Knowledge)."""

from haisenberg.web.passages import WebPassageRecord
from haisenberg.web.plugin import WebEvidence, WebResult

__all__ = ["WebEvidence", "WebPassageRecord", "WebResult"]
