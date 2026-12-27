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


def source_marker(url: str) -> bytes:
    return f"<!-- rager-source: {url} -->\n".encode()


def link_file(path: Path) -> Path:
    """Beside an imported file, holds the address it came from."""
    return path.with_name(path.name + ".url")


def source_url(path: Path) -> str | None:
    """The address an imported document came from."""
    if link_file(path).exists():
        return link_file(path).read_text().strip()
    if path.suffix.lower() not in (".html", ".htm"):
        return None
    with path.open("rb") as file:
        found = re.match(rb"<!-- rager-source: (\S+) -->", file.readline(4096))
    return found[1].decode() if found else None


def _html(path: Path) -> Sections:
    from bs4 import BeautifulSoup, NavigableString

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript", "template"]):
        tag.decompose()
    # Prefer the article itself over menus and page furniture.
    page = soup.body or soup
    for candidate in (soup.find("article"), soup.find("main"), soup.find(attrs={"role": "main"})):
        if candidate and len(candidate.get_text(strip=True)) >= 200:
            page = candidate
            break
    main_heading = soup.find("h1") or soup.title
    if main_heading and not page.find("h1"):  # the title often sits outside the article
        heading = soup.new_tag("h1")
        heading.string = main_heading.get_text(" ", strip=True)
        page.insert(0, heading)

    headings = {}
    for i, tag in enumerate(page.find_all(["h1", "h2", "h3", "h4"])):
        marker = f"\x00{i}\x00"
        headings[marker] = " ".join(tag.get_text(" ").split())
        tag.replace_with(f"\n{marker}\n")
    # Break lines only at block elements, so "run <code>x</code> now" stays one line.
    for text in page.find_all(string=True):
        if "\x00" not in text and not text.find_parent("pre"):
            text.replace_with(NavigableString(re.sub(r"\s+", " ", text)))
    for cell in page.find_all(["td", "th"]):
        cell.append(" | ")
    for block in page.find_all(["p", "div", "li", "tr", "pre", "br", "dt", "dd", "section", "table"]):
        if block.name == "br":
            block.replace_with("\n")
        elif not (block.name in ("p", "div") and block.find_parent(["td", "th"])):
            block.insert(0, "\n")
            block.append("\n")
    lines = [line.strip() for line in page.get_text().splitlines()]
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


def title_of(name: str, sections: dict[str, str]) -> str:
    """The first heading, or the file name for formats without headings."""
    first = next((s for s in sections if s != "Introduction"), "")
    if not first or re.match(r"p\.\d+|Text\b", first):
        return Path(name).stem
    return first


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
