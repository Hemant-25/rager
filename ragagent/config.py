import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
if not os.environ.get("ANTHROPIC_API_KEY"):
    # A blank line copied from .env.example must not hide an `ant auth login` sign-in.
    os.environ.pop("ANTHROPIC_API_KEY", None)

COMPANY_NAME = os.environ.get("COMPANY_NAME") or "our company"
SUPPORT_CONTACT = os.environ.get("SUPPORT_CONTACT") or "our support team"

DOCS_DIR = ROOT / "docs"
INDEX_DIR = ROOT / ".index"
ESCALATIONS_FILE = ROOT / "escalations.jsonl"

MODEL = "claude-opus-5-6"
EFFORT = "medium"          # low | medium | high | xhigh | max
MAX_TOKENS = 64000
MAX_TOOL_ROUNDS = 8
MAX_QUESTION_CHARS = 4000

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000          # characters
CHUNK_OVERLAP = 150
MAX_SECTION_CHARS = 8000   # longer sections are split into parts
