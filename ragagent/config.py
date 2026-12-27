import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

COMPANY_NAME = os.environ.get("COMPANY_NAME") or "our company"
SUPPORT_CONTACT = os.environ.get("SUPPORT_CONTACT") or "our support team"

DOCS_DIR = ROOT / "docs"
INDEX_DIR = ROOT / ".index"
ESCALATIONS_FILE = ROOT / "escalations.jsonl"
REMOVED_DIR = ROOT / ".removed"

# Hides the documentation controls, for the page customers see.
CHAT_ONLY = os.environ.get("CHAT_ONLY", "").lower() in ("1", "true", "yes")

MODEL = "gemini-3.8-flash"
THINKING_LEVEL = "medium"  # low | medium | high
MAX_OUTPUT_TOKENS = 16000  # includes thinking
MAX_TOOL_ROUNDS = 8
MAX_QUESTION_CHARS = 4000

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000          # characters
CHUNK_OVERLAP = 150
MAX_SECTION_CHARS = 8000   # longer sections are split into parts
