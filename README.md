# Rager: customer support agent

Give it your technical or non-technical documentation and it answers customer questions from it.
Gemini searches the docs, reads full sections when needed and cites its source. When the docs
don't have the answer, it says so, points the customer to your support contact and logs the question.

Reads PDF, Word (`.docx`), Markdown, HTML and plain text.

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

| Command | For |
|---|---|
| `streamlit run app.py` | Customers: chat only |
| `streamlit run admin.py --server.address localhost --server.port 8502` | Your team: add docs, see unresolved questions |
| `python cli.py` | Testing in a terminal; shows each tool call |

You can also copy files straight into `docs/`. The chat picks up changes on its own. The first run
downloads the embedding model (about 90 MB).

## How it works

    docs/ -> sections -> chunks -> local embeddings -> saved index (.index/)
    question -> Gemini <-> search_documents, list_documents, read_section, escalate_to_human -> cited answer

- `ragagent/agent.py`: support instructions, tools and the agent loop
- `ragagent/loaders.py`: file formats
- `ragagent/knowledge.py`: indexing and search
- `ragagent/config.py`: model and search settings

## Before giving it to customers

- **Everything in `docs/` can reach a customer.** Leave out internal notes, prices under discussion and secrets.
- `admin.py` has no login. Keep it on localhost.
- `app.py` has no login or rate limit. Put it behind your own sign-in or proxy, because every question costs API usage.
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
