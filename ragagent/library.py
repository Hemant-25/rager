"""Add documentation from files, folders and links, and remove it again."""
from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from . import config, drive, website
from .loaders import LOADERS, link_file

GROUPED = ("web", "drive", "folders", "uploads")  # listed one level down


def _clean(name: str) -> Path:
    """A relative path that cannot leave the documents folder."""
    parts = [re.sub(r'[\x00-\x1f<>:"|?*\\]', "_", p).strip() for p in name.replace("\\", "/").split("/")]
    return Path(*[p.lstrip(".") for p in parts if p.strip(". ")] or ["unnamed"])


def save(group: str, name: str, content: bytes, link: str = "", docs_dir: Path = config.DOCS_DIR) -> Path:
    path = Path(docs_dir) / group / _clean(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if link:
        link_file(path).write_text(link)
    return path


def add_files(files: Iterable[tuple[str, bytes]], folder: bool, docs_dir: Path = config.DOCS_DIR) -> int:
    """Files are (name, content); from a folder upload, names include the folder path."""
    count = 0
    for name, content in files:
        path = _clean(name)
        if path.suffix.lower() not in LOADERS or path.name.startswith("~$"):
            continue
        if folder and len(path.parts) == 1:
            path = Path("My folder") / path
        save("folders" if folder else "uploads", path.as_posix(), content, docs_dir=docs_dir)
        count += 1
    return count


def add_link(
    url: str,
    whole_section: bool = False,
    topic: str = "",
    limit: int = 50,
    progress: Callable[[str], None] = lambda message: None,
    docs_dir: Path = config.DOCS_DIR,
) -> tuple[int, list[str]]:
    """Import a Google Drive link, a web page, a PDF link or a section of a website."""
    if item := drive.parse_link(url):
        return drive.collect(
            item,
            lambda root, name, body, link: save(f"drive/{_clean(root).name}" if root else "drive", name, body, link, docs_dir),
            lambda count, name: progress(f"{count}: {name}"),
        )
    if whole_section:
        progress("Looking for pages...")
        pages, _ = website.find_pages(url, topic, limit)
        if not pages:
            raise ValueError("No matching pages found. Try other topic words, or check the address.")
        return website.import_pages(pages, docs_dir, lambda done, total: progress(f"{done} of {total} pages"))
    if website.import_one(url, docs_dir):
        return 1, []
    raise ValueError(
        "That page could not be read. It may need a login, block importers, or only show its text "
        "with JavaScript. Save it as a PDF and add the file instead."
    )


def groups(docs_dir: Path = config.DOCS_DIR) -> dict[str, int]:
    """Where the documents came from: {path relative to docs_dir: number of files}"""
    found: dict[str, int] = {}
    for path in sorted(Path(docs_dir).rglob("*")):
        if path.is_file() and path.suffix.lower() in LOADERS:
            parts = path.relative_to(docs_dir).parts
            key = "/".join(parts[:2] if parts[0] in GROUPED else parts[:1])
            found[key] = found.get(key, 0) + 1
    return found


def remove(group: str, docs_dir: Path = config.DOCS_DIR, bin_dir: Path = config.REMOVED_DIR) -> None:
    """Move documents out of the library. They stay in .removed/ in case it was a mistake."""
    if group not in groups(docs_dir):
        raise ValueError(f"Unknown document {group!r}")
    path = Path(docs_dir) / group
    target = Path(bin_dir) / datetime.now().strftime("%Y%m%d-%H%M%S-%f") / group
    target.parent.mkdir(parents=True, exist_ok=True)
    if link_file(path).exists():
        shutil.move(link_file(path), link_file(target))
    shutil.move(path, target)
