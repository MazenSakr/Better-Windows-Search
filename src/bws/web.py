"""Turning a search that found nothing on this PC into a web address."""

from __future__ import annotations

import re
from urllib.parse import quote_plus

DEFAULT_WEB_SEARCH = "https://www.google.com/search?q={query}"

# Endings that make "something.xyz" a website rather than a file name. Kept short on
# purpose: "notes.txt" or "report.pdf" with no matches should be searched for, not
# opened as https://report.pdf.
_TLDS = {
    "com", "org", "net", "edu", "gov", "io", "dev", "app", "ai", "co", "me", "info",
    "uk", "us", "ca", "de", "fr", "eg", "sa", "ae", "in", "au", "nl", "eu", "tv", "gg",
}
_HOST = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+([a-z]{2,})(?::\d{1,5})?(?:[/?#]\S*)?$", re.I)


def as_address(text: str) -> str | None:
    """The page to open if the text is already a web address, such as "github.com",
    "www.example.org/page" or "https://anything"; otherwise None."""
    text = text.strip()
    if not text or any(ch.isspace() for ch in text):
        return None
    if re.match(r"^https?://\S+$", text, re.I):
        return text
    m = _HOST.match(text)
    if not m:
        return None
    if text.lower().startswith("www.") or m.group(1).lower() in _TLDS:
        return "https://" + text
    return None


def web_url(text: str, template: str = DEFAULT_WEB_SEARCH) -> str | None:
    """Where to send a search: the address itself if one was typed, otherwise the search
    page from `template` with "{query}" replaced. None if there is nothing to search for
    or web search is turned off (an empty template)."""
    text = " ".join(text.split())
    template = template.strip()
    if not text or not template:
        return None
    address = as_address(text)
    if address:
        return address
    q = quote_plus(text)
    return template.replace("{query}", q) if "{query}" in template else template + q
