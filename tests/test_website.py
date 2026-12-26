import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ragagent import website
from ragagent.loaders import load_sections, source_url, title_of

FILLER = "This sentence gives the page enough text to count as real content. " * 5


def page(title, body=FILLER, links=()):
    anchors = "".join(f'<a href="{link}">x</a>' for link in links)
    return (f"<html><title>{title}</title><body><div>MENU</div><article><h1>{title}</h1>"
            f"<p>{body}</p></article>{anchors}</body></html>")


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(website, "DELAY_SECONDS", 0)
    root = tmp_path / "site"
    (root / "docs").mkdir(parents=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    files = {
        "robots.txt": "User-agent: *\nDisallow: /docs/secret",
        "docs/index.html": page("Home", links=["backup.html", "secret.html", "/other.html", "https://example.com/"]),
        "docs/backup.html": page("Backup schedule"),
        "docs/restore.html": page("Restore"),
        "docs/secret.html": page("Secret"),
        "docs/empty.html": "<html><body><script>render()</script>Loading</body></html>",
        "other.html": page("Other"),
    }
    for name, text in files.items():
        (root / name).write_text(text)
    yield base, root
    server.shutdown()
    server.server_close()


def add_sitemap(base, root):
    names = ["docs/index.html", "docs/backup.html", "docs/restore.html", "docs/secret.html", "docs/empty.html", "other.html"]
    urls = "".join(f"<url><loc>{base}/{n}</loc></url>" for n in names)
    ns = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'
    (root / "pages.xml").write_text(f"<urlset {ns}>{urls}</urlset>")
    (root / "sitemap.xml").write_text(
        f"<sitemapindex {ns}><sitemap><loc>{base}/pages.xml</loc></sitemap></sitemapindex>")


def test_sitemap_stays_in_folder_and_obeys_robots(site):
    base, root = site
    add_sitemap(base, root)
    urls, total = website.find_pages(f"{base}/docs/index.html")
    assert total == 4 and all("/docs/" in u and "secret" not in u for u in urls)
    assert website.find_pages(f"{base}/docs/index.html", "BACKUP")[0] == [f"{base}/docs/backup.html"]


def test_links_are_followed_without_a_sitemap(site):
    base, _ = site
    assert website.find_pages(f"{base}/docs/index.html")[0] == [f"{base}/docs/index.html", f"{base}/docs/backup.html"]


def test_import_keeps_the_address_and_skips_empty_pages(site, tmp_path):
    base, _ = site
    docs = tmp_path / "docs"
    saved, skipped = website.import_pages([f"{base}/docs/backup.html", f"{base}/docs/empty.html"], docs)
    assert saved == 1 and skipped == [f"{base}/docs/empty.html"]
    (path,) = [p for p in docs.rglob("*") if p.is_file()]
    assert source_url(path) == f"{base}/docs/backup.html"
    sections = load_sections(path)
    assert title_of(path.name, sections) == "Backup schedule"
    assert "MENU" not in "".join(sections.values())


def test_inline_code_stays_on_its_line(tmp_path):
    path = tmp_path / "a.html"
    path.write_text("<h1>T</h1><p>Run <code>x --y</code>\n now.</p><table><tr><td>a</td><td>b</td></tr></table>")
    text = load_sections(path)["T"]
    assert "Run x --y now." in text and "a | b" in text


def test_only_web_addresses_are_accepted():
    with pytest.raises(ValueError):
        website.find_pages("file:///etc/passwd")


def test_title_outside_the_article_is_kept(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(f"<h1>Real title</h1><article><h2>Before you begin</h2><p>{FILLER}</p></article>")
    assert title_of("a.html", load_sections(path)) == "Real title"
