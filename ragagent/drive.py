"""Read Google Drive files and folders shared as "Anyone with the link". No login needed."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, unquote, urlsplit

import requests
from bs4 import BeautifulSoup

from .loaders import LOADERS

MAX_FILES = 200
MAX_DEPTH = 5
PARALLEL_DOWNLOADS = 6
MAX_BYTES = 100_000_000
EXPORTS = {"document": "docx", "spreadsheets": "pdf", "presentation": "pdf"}
NOT_SHARED = 'Google Drive did not allow access. Set sharing to "Anyone with the link", or add the files from your computer.'


@dataclass(frozen=True)
class Item:
    kind: str  # folder, file, document, spreadsheets or presentation
    id: str
    title: str = ""

    @property
    def link(self) -> str:
        if self.kind == "folder":
            return f"https://drive.google.com/drive/folders/{self.id}"
        if self.kind == "file":
            return f"https://drive.google.com/file/d/{self.id}/view"
        return f"https://docs.google.com/{self.kind}/d/{self.id}/edit"


def parse_link(url: str) -> Item | None:
    """The Drive item a link points to, or None if it is not a Drive link."""
    parts = urlsplit(url.strip())
    if parts.hostname not in ("drive.google.com", "docs.google.com"):
        return None
    for pattern, kind in ((r"/folders/([\w-]{10,})", "folder"), (r"/file/d/([\w-]{10,})", "file")):
        if found := re.search(pattern, parts.path):
            return Item(kind, found[1])
    if found := re.search(r"/(document|spreadsheets|presentation)/(?:u/\d+/)?d/([\w-]{10,})", parts.path):
        return Item(found[1], found[2])
    if (ids := parse_qs(parts.query).get("id")) and re.fullmatch(r"[\w-]{10,}", ids[0]):
        return Item("file", ids[0])
    raise ValueError("This Google Drive link does not point to a file or folder.")


def fetch(url: str) -> tuple[bytes, str, str]:
    """(body, content type, file name)"""
    with requests.get(url, timeout=60, stream=True) as response:
        if response.status_code in (401, 403, 404) or "accounts.google.com" in response.url:
            raise PermissionError(NOT_SHARED)
        response.raise_for_status()
        body = bytearray()
        for block in response.iter_content(1 << 16):
            body += block
            if len(body) > MAX_BYTES:
                raise ValueError("The file is larger than 100 MB.")
        header = Message()
        header["content-disposition"] = response.headers.get("content-disposition", "")
        # filename*=UTF-8''... is the reliable form; the plain one can be garbled.
        star = re.search(r"filename\*=UTF-8''([^;]+)", header["content-disposition"], re.I)
        name = unquote(star[1]) if star else (header.get_filename() or "")
        return bytes(body), response.headers.get("content-type", ""), name


def list_folder(folder: Item) -> tuple[str, list[Item]]:
    body, _, _ = fetch(f"https://drive.google.com/embeddedfolderview?id={folder.id}")
    soup = BeautifulSoup(body, "html.parser")
    items = []
    for entry in soup.select(".flip-entry"):
        link, title = entry.find("a", href=True), entry.select_one(".flip-entry-title")
        try:
            item = parse_link(link["href"]) if link else None
        except ValueError:
            continue  # forms, maps and other things with no text to read
        if item:
            items.append(Item(item.kind, item.id, title.get_text(strip=True) if title else item.id))
    return (soup.title.get_text(strip=True) if soup.title else folder.id), items


def download(item: Item) -> tuple[str, bytes]:
    if extension := EXPORTS.get(item.kind):
        url = f"https://docs.google.com/{item.kind}/d/{item.id}/export?format={extension}"
    else:
        url = f"https://drive.usercontent.google.com/download?id={item.id}&export=download&confirm=t"
    body, content_type, name = fetch(url)
    if "text/html" in content_type and not name:  # a sign-in or warning page, not the file
        raise PermissionError(NOT_SHARED)
    name = name or item.title or item.id
    if extension and not name.lower().endswith(f".{extension}"):
        name += f".{extension}"
    return name, body


def collect(
    item: Item, save: Callable[[str, str, bytes, str], None], progress: Callable[[int, str], None]
) -> tuple[int, list[str]]:
    """Call save(folder name, file name, content, link) per file. Returns (saved, skipped)."""
    if item.kind != "folder":
        name, body = download(item)
        if Path(name).suffix.lower() not in LOADERS:
            raise ValueError(f"{name} is not a supported file type.")
        save("", name, body, item.link)
        return 1, []

    root, entries = list_folder(item)
    queue = [(entry, "", 1) for entry in entries]
    seen, files, skipped = {item.id}, [], []
    while queue:
        entry, folder, depth = queue.pop(0)
        if entry.id in seen:
            continue
        seen.add(entry.id)
        path = f"{folder}{entry.title}"
        if entry.kind == "folder":
            try:
                children = list_folder(entry)[1] if depth < MAX_DEPTH else []
            except (requests.RequestException, PermissionError) as error:
                skipped.append(f"{path} ({error})")
                continue
            queue += [(child, f"{path}/", depth + 1) for child in children]
        elif entry.kind == "file" and Path(entry.title).suffix.lower() not in LOADERS:
            skipped.append(f"{path} (file type not supported)")
        elif len(files) >= MAX_FILES:
            skipped.append(f"{path} (over the {MAX_FILES}-file limit)")
        else:
            files.append((entry, folder))

    saved = 0
    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        jobs = {pool.submit(download, entry): (entry, folder) for entry, folder in files}
        for job in as_completed(jobs):  # saving and progress stay on this thread
            entry, folder = jobs[job]
            try:
                name, body = job.result()
            except (requests.RequestException, PermissionError, ValueError) as error:
                skipped.append(f"{folder}{entry.title} ({error})")
                continue
            save(root, f"{folder}{name}", body, entry.link)
            saved += 1
            progress(saved, name)
    return saved, skipped
