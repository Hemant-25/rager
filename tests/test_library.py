import pytest

from ragagent import drive, library
from ragagent.loaders import source_url

FOLDER = "https://drive.google.com/drive/folders/ROOT123456789?usp=sharing"


def entry(href, title):
    return f'<div class="flip-entry"><a href="{href}"><div class="flip-entry-title">{title}</div></a></div>'


@pytest.fixture
def fake_drive(monkeypatch):
    root = "<title>Handbook</title>" + "".join([
        entry("https://drive.google.com/drive/folders/SUB1234567890", "Policies"),
        entry("https://docs.google.com/document/d/DOC1234567890/edit", "Returns"),
        entry("https://drive.google.com/file/d/IMG1234567890/view", "logo.png"),
        entry("https://drive.google.com/file/d/PRIVATE123456/view", "secret.txt"),
    ])
    sub = "<title>Policies</title>" + entry("https://drive.google.com/file/d/TXT1234567890/view", "leave.txt") + \
        entry("https://drive.google.com/drive/folders/ROOT123456789", "loop back")

    def fetch(url):
        if "PRIVATE" in url:
            raise PermissionError("not shared")
        for key, reply in {
            "id=ROOT": (root.encode(), "text/html", ""),
            "id=SUB": (sub.encode(), "text/html", ""),
            "DOC1234567890/export?format=docx": (b"docx bytes", "application/x", "Returns.docx"),
            "id=TXT": (b"24 days", "text/plain", "leave.txt"),
            "id=LOGIN": (b"<html>sign in</html>", "text/html", ""),
        }.items():
            if key in url:
                return reply
        raise AssertionError(url)

    monkeypatch.setattr(drive, "fetch", fetch)


def test_drive_folder_is_imported_with_subfolders_and_links(fake_drive, tmp_path):
    saved, skipped = library.add_link(FOLDER, docs_dir=tmp_path)
    assert saved == 2 and len(skipped) == 2
    policy = tmp_path / "drive/Handbook/Policies/leave.txt"
    assert policy.read_bytes() == b"24 days"
    assert source_url(policy) == "https://drive.google.com/file/d/TXT1234567890/view"
    assert library.groups(tmp_path) == {"drive/Handbook": 2}


def test_private_drive_file_explains_sharing(fake_drive, tmp_path):
    with pytest.raises(PermissionError, match="Anyone with the link"):
        library.add_link("https://drive.google.com/file/d/LOGIN1234567890/view", docs_dir=tmp_path)


@pytest.mark.parametrize("url, kind", [
    ("https://docs.google.com/spreadsheets/d/abcdefghij123/edit#gid=0", "spreadsheets"),
    ("https://docs.google.com/document/u/0/d/abcdefghij123/edit", "document"),
    ("https://drive.google.com/drive/u/1/folders/abcdefghij123", "folder"),
    ("https://drive.google.com/open?id=abcdefghij123", "file"),
])
def test_drive_link_formats(url, kind):
    assert drive.parse_link(url) == drive.Item(kind, "abcdefghij123")
    assert drive.parse_link("https://example.com/folders/abcdefghij123") is None


def test_folder_upload_keeps_structure_but_cannot_escape(tmp_path):
    files = [("Guides/setup/a.md", b"# A"), ("../../evil.md", b"# E"), ("Guides/photo.png", b""), ("b.md", b"# B")]
    assert library.add_files(files, folder=True, docs_dir=tmp_path / "docs") == 3
    saved = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert saved == ["docs/folders/Guides/setup/a.md", "docs/folders/My folder/b.md", "docs/folders/My folder/evil.md"]


def test_removed_documents_are_kept_aside(tmp_path):
    docs, removed = tmp_path / "docs", tmp_path / "removed"
    library.save("uploads", "a.md", b"# A", "https://example.com/a", docs)
    library.remove("uploads/a.md", docs, removed)
    assert library.groups(docs) == {}
    assert sorted(p.name for p in removed.rglob("*") if p.is_file()) == ["a.md", "a.md.url"]
    with pytest.raises(ValueError):
        library.remove("../secrets", docs, removed)


def test_single_drive_files_are_listed_separately(fake_drive, tmp_path):
    library.add_link("https://drive.google.com/file/d/TXT1234567890/view", docs_dir=tmp_path)
    assert library.groups(tmp_path) == {"drive/leave.txt": 1}
