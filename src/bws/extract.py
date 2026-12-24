"""Turns documents into chunks of plain text."""

from __future__ import annotations

import html
import json
import os
import re
import threading
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from xml.etree import ElementTree

from bws.kinds import DATA_TEXT_EXT

CHUNK_CHARS = 1500
CHUNK_OVERLAP = 150
MAX_CHUNKS = 300
MAX_TEXT_BYTES = 2_000_000
DATA_HEAD_BYTES = 3_000
# A "text" file bigger than this is a dump or a log, whatever its extension says.
PROSE_MAX_BYTES = 1_000_000
MAX_PDF_PAGES = 400

# pypdfium2 is not thread-safe.
_pdf_lock = threading.Lock()


@dataclass
class TextChunk:
    text: str
    page: int | None = None


class NoText(Exception):
    """The file has no extractable text (for example a scanned PDF)."""


# --- chunking ----------------------------------------------------------------

_WS = re.compile(r"[ \t\r\f\v]+")
_BLANKS = re.compile(r"\n\s*\n+")
_SENT = re.compile(r"(?<=[.!?。])\s+")


def clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = _WS.sub(" ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return _BLANKS.sub("\n\n", text).strip()


def _split_long(part: str, size: int) -> list[str]:
    if len(part) <= size:
        return [part]
    out, cur = [], ""
    for sent in _SENT.split(part):
        while len(sent) > size:
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            if cur:
                out.append(cur)
                cur = ""
            out.append(sent[:cut])
            sent = sent[cut:].lstrip()
        if len(cur) + len(sent) + 1 > size and cur:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}" if cur else sent
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str, page: int | None = None, size: int = CHUNK_CHARS) -> list[TextChunk]:
    """Splits on paragraph boundaries where possible, with a little overlap so a
    thought that straddles two chunks is still found."""
    text = clean(text)
    if not text:
        return []
    parts: list[str] = []
    for para in text.split("\n\n"):
        parts.extend(_split_long(para, size))

    chunks: list[str] = []
    cur = ""
    for part in parts:
        if cur and len(cur) + len(part) + 2 > size:
            chunks.append(cur)
            tail = cur[-CHUNK_OVERLAP:]
            sp = tail.find(" ")
            carry = tail[sp + 1 :] if sp >= 0 else ""
            cur = f"{carry}\n\n{part}" if carry and len(carry) + len(part) + 2 <= size else part
        else:
            cur = f"{cur}\n\n{part}" if cur else part
    if cur:
        chunks.append(cur)
    return [TextChunk(c.strip(), page) for c in chunks if _readable(c)]


def _readable(chunk: str) -> bool:
    """Filters out fragments and chunks that are mostly numbers or symbols (hex
    tables, coordinate dumps), which match every query a little and none well."""
    letters = sum(ch.isalpha() for ch in chunk)
    return letters >= 12 and letters >= 0.4 * len(chunk)


# --- plain text --------------------------------------------------------------


def decode_bytes(data: bytes) -> str | None:
    """Decodes text of unknown encoding. Returns None for binary data."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", "replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace")
    head = data[:4096]
    if b"\x00" in head:
        # UTF-16 without a BOM has a NUL in every other byte; anything else is binary.
        if head[1::2].count(0) > len(head) // 3:
            return data.decode("utf-16-le", "replace")
        if head[0::2].count(0) > len(head) // 3:
            return data.decode("utf-16-be", "replace")
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    text = data.decode("cp1252", "replace")
    bad = sum(1 for ch in text[:4096] if ord(ch) < 9 or 13 < ord(ch) < 32)
    return None if bad > 8 else text


def read_text_file(path: str, ext: str) -> str:
    limit = DATA_HEAD_BYTES if ext in DATA_TEXT_EXT else MAX_TEXT_BYTES
    if ext in ("txt", "text") and os.path.getsize(path) > PROSE_MAX_BYTES:
        limit = DATA_HEAD_BYTES
    with open(path, "rb") as f:
        data = f.read(limit)
    text = decode_bytes(data)
    if text is None:
        raise NoText("binary content")
    return text


class _HTMLText(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head"}
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


def html_to_text(markup: str) -> str:
    p = _HTMLText()
    try:
        p.feed(markup)
    except Exception:  # malformed markup: fall back to stripping tags
        return html.unescape(re.sub(r"<[^>]+>", " ", markup))
    return "".join(p.out)


def notebook_to_text(raw: str) -> str:
    try:
        nb = json.loads(raw)
        cells = nb.get("cells", [])
        return "\n\n".join("".join(c.get("source", [])) for c in cells if isinstance(c, dict))
    except (ValueError, AttributeError, TypeError):
        return raw


_RTF_CTRL = re.compile(r"\\'[0-9a-f]{2}|\\[a-z]+-?\d* ?|[{}]|\\[^a-z]", re.I)


def rtf_to_text(raw: str) -> str:
    raw = re.sub(r"\{\\(?:fonttbl|colortbl|stylesheet|info|pict|\*)[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", raw)
    raw = raw.replace("\\par", "\n\n")
    return _RTF_CTRL.sub("", raw)


# --- Office and OpenDocument (zip of XML) ------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_paragraphs(data: bytes, text_tag: str, para_tag: str) -> str:
    """Joins every `text_tag` element's text, breaking at each `para_tag`."""
    out: list[str] = []
    for event, el in ElementTree.iterparse(_Bytes(data), events=("end",)):
        name = _local(el.tag)
        if name == text_tag and el.text:
            out.append(el.text)
        elif name == para_tag:
            out.append("\n\n")
            el.clear()
    return "".join(out)


class _Bytes:
    """Minimal file object so iterparse can stream from memory."""

    def __init__(self, data: bytes):
        self._d, self._i = data, 0

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = len(self._d) - self._i
        chunk = self._d[self._i : self._i + n]
        self._i += len(chunk)
        return chunk


def _zip_read(z: zipfile.ZipFile, name: str, cap: int = 30_000_000) -> bytes:
    info = z.getinfo(name)
    if info.file_size > cap:
        raise NoText(f"{name} too large")
    return z.read(info)


def _numbered(names: list[str], pattern: str) -> list[tuple[int, str]]:
    rx = re.compile(pattern)
    found = [(int(m.group(1)), n) for n in names if (m := rx.fullmatch(n))]
    return sorted(found)


def docx_chunks(path: str) -> list[TextChunk]:
    with zipfile.ZipFile(path) as z:
        text = _xml_paragraphs(_zip_read(z, "word/document.xml"), "t", "p")
    return chunk_text(text)


def pptx_chunks(path: str) -> list[TextChunk]:
    out: list[TextChunk] = []
    with zipfile.ZipFile(path) as z:
        for num, name in _numbered(z.namelist(), r"ppt/slides/slide(\d+)\.xml"):
            out.extend(chunk_text(_xml_paragraphs(_zip_read(z, name), "t", "p"), page=num))
    return out


def xlsx_chunks(path: str) -> list[TextChunk]:
    """Spreadsheets are mostly numbers; the words live in the shared string table."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        parts = []
        if "xl/workbook.xml" in names:
            for _, el in ElementTree.iterparse(_Bytes(_zip_read(z, "xl/workbook.xml")), events=("end",)):
                if _local(el.tag) == "sheet" and el.get("name"):
                    parts.append(el.get("name"))
        if "xl/sharedStrings.xml" in names:
            parts.append(_xml_paragraphs(_zip_read(z, "xl/sharedStrings.xml"), "t", "si")[:200_000])
    return chunk_text("\n\n".join(parts))


def odf_chunks(path: str) -> list[TextChunk]:
    with zipfile.ZipFile(path) as z:
        data = _zip_read(z, "content.xml")
    out: list[str] = []
    for _, el in ElementTree.iterparse(_Bytes(data), events=("end",)):
        if _local(el.tag) in ("p", "h"):
            out.append("".join(el.itertext()))
            out.append("\n\n")
            el.clear()
    return chunk_text("".join(out))


def epub_chunks(path: str) -> list[TextChunk]:
    out: list[TextChunk] = []
    with zipfile.ZipFile(path) as z:
        pages = [n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
        for name in pages:
            raw = decode_bytes(_zip_read(z, name)) or ""
            out.extend(chunk_text(html_to_text(raw)))
            if len(out) >= MAX_CHUNKS:
                break
    return out


# --- PDF ---------------------------------------------------------------------


def pdf_chunks(path: str) -> list[TextChunk]:
    import pypdfium2 as pdfium

    out: list[TextChunk] = []
    with _pdf_lock:
        pdf = pdfium.PdfDocument(path)
        try:
            for i in range(min(len(pdf), MAX_PDF_PAGES)):
                page = pdf[i]
                tp = page.get_textpage()
                try:
                    text = tp.get_text_bounded()
                finally:
                    tp.close()
                    page.close()
                out.extend(chunk_text(text, page=i + 1))
                if len(out) >= MAX_CHUNKS:
                    break
        finally:
            pdf.close()
    if not out:
        raise NoText("no text layer")
    return out


def pdf_page_images(path: str, max_pages: int = 3, side: int = 1024):
    """Renders the first pages of a PDF that has no text, so a scan can still be
    found by what it looks like. Returns [(page number, PIL image)]."""
    import pypdfium2 as pdfium

    out = []
    with _pdf_lock:
        pdf = pdfium.PdfDocument(path)
        try:
            for i in range(min(len(pdf), max_pages)):
                page = pdf[i]
                try:
                    w, h = page.get_size()
                    scale = side / max(w, h, 1)
                    out.append((i + 1, page.render(scale=scale).to_pil().convert("RGB")))
                finally:
                    page.close()
        finally:
            pdf.close()
    return out


# --- dispatch ----------------------------------------------------------------


def extract_chunks(path: str, ext: str) -> list[TextChunk]:
    """Text chunks for any supported document. Raises NoText when there is none."""
    if ext == "pdf":
        chunks = pdf_chunks(path)
    elif ext in ("docx", "docm"):
        chunks = docx_chunks(path)
    elif ext in ("pptx", "pptm"):
        chunks = pptx_chunks(path)
    elif ext in ("xlsx", "xlsm"):
        chunks = xlsx_chunks(path)
    elif ext in ("odt", "odp", "ods"):
        chunks = odf_chunks(path)
    elif ext == "epub":
        chunks = epub_chunks(path)
    else:
        raw = read_text_file(path, ext)
        if ext in ("html", "htm"):
            raw = html_to_text(raw)
        elif ext == "ipynb":
            raw = notebook_to_text(raw)
        elif ext == "rtf":
            raw = rtf_to_text(raw)
        chunks = chunk_text(raw)
    if not chunks:
        raise NoText("empty")
    return chunks[:MAX_CHUNKS]
