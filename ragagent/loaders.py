"""Turn a document into (section label, text) pairs. Labels are used in citations."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

Sections = list[tuple[str, str]]


def _pdf(path: Path) -> Sections:
    from pypdf import PdfReader

    return [(f"p.{i}", p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages, 1)]


def _group(items: list[tuple[bool, str]]) -> Sections:
    """Start a new section at every heading. Items are (is_heading, text)."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for is_heading, text in items:
        if is_heading and text.strip():
            sections.append((" ".join(text.split()), [text]))
        else:
            sections[-1][1].append(text)
    return [(label, "\n".join(lines)) for label, lines in sections]


def _markdown(path: Path) -> Sections:
    items, fence = [], None
    for line in _read_text(path).splitlines():
        marker = re.match(r"\s*(```|~~~)", line)
        if marker and fence in (None, marker[1]):
            fence = None if fence else marker[1]
        heading = None if fence else re.match(r"#{1,6}\s+(.+?)\s*#*$", line)
        items.append((True, heading[1]) if heading else (False, line))
    return _group(items)


def _html(path: Path) -> Sections:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript", "template"]):
        tag.decompose()
    headings = {}
    for i, tag in enumerate(soup.find_all(["h1", "h2", "h3", "h4"])):
        marker = f"\x00{i}\x00"
        headings[marker] = tag.get_text(" ", strip=True)
        tag.replace_with(f"\n{marker}\n")
    lines = [line.strip() for line in (soup.body or soup).get_text("\n").splitlines()]
    return _group([(line in headings, headings.get(line, line)) for line in lines if line])


def _docx(path: Path) -> Sections:
    from docx import Document
    from docx.table import Table

    items = []
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            items += [(False, " | ".join(c.text.strip() for c in r.cells)) for r in block.rows]
        else:
            style = (block.style.name if block.style else "") or ""
            items.append((style.startswith(("Heading", "Title")), block.text))
    return _group(items)


def _text(path: Path) -> Sections:
    return [("Text", _read_text(path))]


def _read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8-sig", errors="replace")


LOADERS = {
    ".pdf": _pdf, ".docx": _docx, ".txt": _text,
    ".md": _markdown, ".markdown": _markdown, ".html": _html, ".htm": _html,
}


def load_sections(path: Path) -> dict[str, str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.MAX_SECTION_CHARS, chunk_overlap=0)
    result: dict[str, str] = {}
    for label, text in LOADERS[path.suffix.lower()](path):
        if not text.strip():
            continue
        parts = splitter.split_text(text)
        for number, part in enumerate(parts, 1):
            name = f"{label} (part {number})" if len(parts) > 1 else label
            unique, copy = name, 2
            while unique in result:  # repeated headings such as "Overview"
                unique, copy = f"{name} #{copy}", copy + 1
            result[unique] = part
    return result
