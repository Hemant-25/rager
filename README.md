# Rager: customer support agent

One page where you add documentation and ask anything about it. Gemini searches the docs first and
lists the exact passages it used as references. If the docs don't cover a question, it answers from
general knowledge and says so. Requests that need a person are logged for your team.

Add documentation from:

| Source | How |
|---|---|
| Google Drive | Paste a file or folder link shared as "Anyone with the link". Docs, Sheets and Slides work too |
| Your computer | Choose a folder, or single files |
| Websites | Paste a page or PDF link, or import pages from the same section of the site |

It reads PDF, Word (`.docx`), Markdown, HTML and plain text.

## Set up

Needs Python 3.10+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # set GEMINI_API_KEY, COMPANY_NAME and SUPPORT_CONTACT
```

Create a Gemini API key at https://aistudio.google.com/apikey.

To try it with fictional docs: `cp examples/* docs/` (remove them before real use).

## Run

```bash
streamlit run app.py
```

For the page customers see, with no documentation controls:

```bash
CHAT_ONLY=true streamlit run app.py --server.port 8502
```

`python cli.py` chats in the terminal and shows each tool call. You can also copy files straight into
`docs/`; the page picks up changes on its own. The first run downloads the embedding model (about 90 MB).

A whole section of a website can also be imported from the terminal:

```bash
python -m ragagent.website https://docs.example.com/guide/index.html --topic "backup schedule" --limit 50
```

It takes pages in the same folder as the address, from the site's sitemap or by following links, and
obeys `robots.txt`. Import again to refresh. Documents you remove on the page are moved to `.removed/`. Pages that only appear with JavaScript are skipped. Only import content you may use.

## How it works

    docs/ -> sections -> chunks -> local embeddings -> saved index (.index/)
    question -> Gemini <-> search_documents, list_documents, read_section, escalate_to_human -> answer + references

- `ragagent/agent.py`: support instructions, tools and the agent loop
- `ragagent/loaders.py`: file formats
- `ragagent/library.py`: adding and removing documentation
- `ragagent/drive.py`, `ragagent/website.py`: Google Drive and website import
- `ragagent/knowledge.py`: indexing and search
- `ragagent/config.py`: model and search settings

## Before giving it to customers

- **Everything in `docs/` can reach a customer.** Leave out internal notes, prices under discussion and secrets.
- The page only opens on this computer (`.streamlit/config.toml`) and has no login or rate limit. To share
  it, use `CHAT_ONLY=true` behind your own sign-in, because every question costs API usage.
- "Anyone with the link" makes a Drive file readable by anyone who gets the link. For private files, use
  the Folder tab.
- General-knowledge answers are labelled but can be wrong or out of date.
- Customer questions and the passages read are sent to the Gemini API.
  **Use a paid-tier key for real customers:** Google uses free-tier content to improve its products. Unresolved questions are
  also saved in `escalations.jsonl`, which may contain personal data. Nobody is notified, so check it.
- Try your real questions first and check the answers against the docs.
- Scanned PDFs need OCR first. `docs/` and `escalations.jsonl` are not committed to git.

## Test

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use a fake model and fake embeddings, so they need no key or network.
