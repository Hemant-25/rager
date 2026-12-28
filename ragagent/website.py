"""Import documentation pages from a website into docs/web/.

Run `python -m ragagent.website URL --topic "words" --limit 50`, or use admin.py.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup

from . import config
from .loaders import link_file, load_sections, source_marker

USER_AGENT = "rager-docs-importer"
DELAY_SECONDS = 0.2          # pause between requests, to be polite to the site
MAX_BYTES = 30_000_000       # per response
MIN_PAGE_CHARS = 200         # less text than this usually means a JavaScript-only page
MAX_CHILD_SITEMAPS = 20


class Site:
    """Fetches pages from one host, respecting its robots.txt."""

    def __init__(self, start_url: str):
        parts = urlsplit(start_url.strip())
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("Enter a full address starting with https://")
        self.start = urldefrag(start_url.strip()).url
        self.origin = f"{parts.scheme}://{parts.netloc}"
        self.folder = self.origin + (parts.path.rsplit("/", 1)[0] or "") + "/"
        self.http = requests.Session()
        self.http.headers["User-Agent"] = USER_AGENT
        self.robots = RobotFileParser()
        rules = self.get(f"{self.origin}/robots.txt", check_robots=False)
        self.robots.parse(rules.decode("utf-8", "replace").splitlines() if rules else [])

    def allowed(self, url: str) -> bool:
        return self.robots.can_fetch(USER_AGENT, url)

    def get(self, url: str, check_robots: bool = True, html_only: bool = False) -> bytes | None:
        """The body, or None if the page is missing, forbidden, too big or on another host."""
        if check_robots and not self.allowed(url):
            return None
        time.sleep(DELAY_SECONDS)
        try:
            with self.http.get(url, timeout=30, stream=True) as response:
                if response.status_code != 200 or urlsplit(response.url).netloc != urlsplit(self.origin).netloc:
                    return None
                if html_only and "html" not in response.headers.get("content-type", ""):
                    return None
                body = bytearray()
                for block in response.iter_content(65536):
                    body += block
                    if len(body) > MAX_BYTES:
                        return None
                return bytes(body)
        except requests.RequestException:
            return None


def _read_sitemap(site: Site, url: str) -> tuple[dict[str, str], list[str]]:
    """(page URL -> title or "", child sitemap URLs)"""
    body = site.get(url)
    try:
        root = ElementTree.fromstring(body) if body else None
    except ElementTree.ParseError:
        root = None
    if root is None:
        return {}, []
    pages, children = {}, []
    for entry in root:
        values = {e.tag.rsplit("}", 1)[-1]: (e.text or "").strip() for e in entry.iter()}
        if values.get("loc"):
            if entry.tag.endswith("sitemap"):
                children.append(values["loc"])
            else:
                pages[values["loc"]] = values.get("title", "")
    return pages, children


def _from_sitemaps(site: Site) -> dict[str, str]:
    """Look for a sitemap beside the start page, then in each parent folder."""
    folder = site.folder
    while True:
        pages, children = _read_sitemap(site, folder + "sitemap.xml")
        # In an index, prefer the sitemaps for this part of the site.
        near = [c for c in children if c.startswith(site.folder)] or children
        for child in near[:MAX_CHILD_SITEMAPS]:
            pages.update(_read_sitemap(site, child)[0])
        pages = {u: t for u, t in pages.items() if u.startswith(site.folder)}
        if pages or folder == site.origin + "/":
            return pages
        folder = folder.rstrip("/").rsplit("/", 1)[0] + "/"


def _from_links(site: Site, max_visits: int) -> dict[str, str]:
    """No sitemap: follow links breadth-first, staying inside the start page's folder."""
    queue, seen, pages = [site.start], {site.start}, {}
    while queue and max_visits > 0:
        url = queue.pop(0)
        max_visits -= 1
        body = site.get(url, html_only=True)
        if not body:
            continue
        soup = BeautifulSoup(body, "html.parser")
        pages[url] = soup.title.get_text(" ", strip=True) if soup.title else ""
        for link in soup.find_all("a", href=True):
            target = urldefrag(urljoin(url, link["href"])).url
            if target.startswith(site.folder) and "?" not in target and target not in seen:
                seen.add(target)
                queue.append(target)
    return pages


def matching(pages: dict[str, str], topic: str) -> list[str]:
    """Pages whose address or title has every topic word; failing that, any of them."""
    words = re.findall(r"\w+", topic.lower())
    text = {url: re.sub(r"[\W_]+", " ", f"{urlsplit(url).path} {title}".lower()) for url, title in pages.items()}
    return [u for u in pages if all(w in text[u] for w in words)] or [
        u for u in pages if any(w in text[u] for w in words)
    ]


def find_pages(url: str, topic: str = "", limit: int = 50) -> tuple[list[str], int]:
    """(up to `limit` page URLs, how many matched in total)"""
    site = Site(url)
    pages = _from_sitemaps(site) or _from_links(site, max_visits=limit * 3)
    found = [u for u in matching(pages, topic) if site.allowed(u)]
    if site.start in found:  # the page the user named comes first
        found.sort(key=lambda u: u != site.start)
    return found[:limit], len(found)


def _file_for(url: str, docs_dir: Path) -> Path:
    parts = urlsplit(url)
    name = re.sub(r"[^A-Za-z0-9.-]+", "_", parts.path.strip("/")).strip("._") or "index"
    host = re.sub(r"[^A-Za-z0-9.-]+", "_", parts.netloc)
    return docs_dir / "web" / host / (re.sub(r"\.html?$", "", name)[-180:] + ".html")


def import_pages(
    urls: list[str],
    docs_dir: Path = config.DOCS_DIR,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> tuple[int, list[str]]:
    """Save each page. Returns (number saved, URLs that were skipped)."""
    saved, skipped = 0, []
    site = Site(urls[0]) if urls else None
    for number, url in enumerate(urls, 1):
        body = site.get(url, html_only=True)
        path = _file_for(url, Path(docs_dir))
        if body:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Remember the address, so answers can link to the original page.
            candidate = path.with_suffix(".tmp.html")
            candidate.write_bytes(source_marker(quote(url, safe=":/%~._-")) + body)
            if sum(map(len, load_sections(candidate).values())) >= MIN_PAGE_CHARS:
                candidate.replace(path)
                saved += 1
            else:
                candidate.unlink()
                body = None
        if not body:
            skipped.append(url)
        progress(number, len(urls))
    return saved, skipped


def import_one(url: str, docs_dir: Path = config.DOCS_DIR) -> bool:
    """Import a single web page, or a PDF that the address points to."""
    site = Site(url)
    body = site.get(site.start)
    if body and body.startswith(b"%PDF-"):
        path = _file_for(site.start, Path(docs_dir))
        path = path.with_name(re.sub(r"(?i)\.pdf$", "", path.stem) + ".pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        link_file(path).write_text(site.start)
        return True
    return import_pages([site.start], docs_dir)[0] == 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Import documentation pages from a website.")
    parser.add_argument("url")
    parser.add_argument("--topic", default="", help="only pages with these words in the title or address")
    parser.add_argument("--limit", type=int, default=50)
    options = parser.parse_args()
    urls, total = find_pages(options.url, options.topic, options.limit)
    print(f"{total} pages match; importing {len(urls)}.")
    saved, skipped = import_pages(urls)
    print(f"Saved {saved} to {config.DOCS_DIR / 'web'}")
    for url in skipped:
        print(f"Skipped (unavailable or almost no text): {url}")


if __name__ == "__main__":
    main()
