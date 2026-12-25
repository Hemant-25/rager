"""Document indexing and search, using LangChain's splitter and vector store."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .loaders import LOADERS, load_sections


class LocalEmbeddings(Embeddings):
    """Runs the embedding model on this machine with fastembed."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def default_embeddings() -> Embeddings:
    return LocalEmbeddings(config.EMBEDDING_MODEL)


def find_documents(docs_dir: Path) -> list[Path]:
    return sorted(
        p for p in Path(docs_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in LOADERS and not p.name.startswith((".", "~$"))
    )


def fingerprint(docs_dir: Path = config.DOCS_DIR) -> str:
    """Changes whenever a document or an indexing setting changes."""
    h = hashlib.sha256()
    settings = (config.EMBEDDING_MODEL, config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.MAX_SECTION_CHARS)
    h.update(repr(settings).encode())
    for path in find_documents(docs_dir):
        h.update(path.relative_to(docs_dir).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


class KnowledgeBase:
    def __init__(self, store, sections: dict[str, dict[str, str]], skipped: list[str]):
        self.store = store
        self.sections = sections  # file name -> {section label: text}
        self.skipped = skipped    # unreadable files and files without text

    @classmethod
    def build(
        cls,
        docs_dir: Path = config.DOCS_DIR,
        index_dir: Path = config.INDEX_DIR,
        embeddings: Embeddings | None = None,
    ) -> "KnowledgeBase":
        """Load the saved index if the documents are unchanged, otherwise rebuild it."""
        docs_dir, index_dir = Path(docs_dir), Path(index_dir)
        embeddings = embeddings or default_embeddings()
        current = fingerprint(docs_dir)
        meta_path, vectors_path = index_dir / "meta.json", index_dir / "vectors.json"

        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("fingerprint") == current:
                store = InMemoryVectorStore.load(str(vectors_path), embeddings) if meta["sections"] else None
                return cls(store, meta["sections"], meta["skipped"])

        sections: dict[str, dict[str, str]] = {}
        skipped: list[str] = []
        for path in find_documents(docs_dir):
            name = path.relative_to(docs_dir).as_posix()
            try:
                loaded = load_sections(path)
            except Exception as error:  # one broken file must not block the rest
                skipped.append(f"{name} ({type(error).__name__})")
                continue
            if loaded:
                sections[name] = loaded
            else:
                skipped.append(f"{name} (no text found; a scanned PDF needs OCR first)")

        documents = [
            Document(page_content=text, metadata={"source": name, "section": label})
            for name, parts in sections.items()
            for label, text in parts.items()
        ]
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
        ).split_documents(documents)
        store = InMemoryVectorStore.from_documents(chunks, embeddings) if chunks else None

        # Write then rename, so the customer app never reads a half-written index.
        index_dir.mkdir(parents=True, exist_ok=True)
        temporary = index_dir / f"tmp-{os.getpid()}"
        if store:
            store.dump(str(temporary))
            temporary.replace(vectors_path)
        temporary.write_text(
            json.dumps({"fingerprint": current, "sections": sections, "skipped": skipped})
        )
        temporary.replace(meta_path)
        return cls(store, sections, skipped)

    def search(self, query: str, k: int = 5) -> str:
        if not self.store:
            return "No documentation has been added yet."
        hits = self.store.similarity_search(query, k=max(1, min(k, 10)))
        return "\n\n".join(
            f"[{d.metadata['source']}, {d.metadata['section']}]\n{d.page_content}" for d in hits
        )

    def list_documents(self) -> str:
        if not self.sections:
            return "No documentation has been added yet."
        return "\n".join(
            f"{name}: {', '.join(list(parts)[:40])}{', ...' if len(parts) > 40 else ''}"
            for name, parts in self.sections.items()
        )

    def read_section(self, source: str, section: str) -> str:
        if source not in self.sections:
            raise ValueError(f"Unknown document {source!r}. Call list_documents first.")
        if section not in self.sections[source]:
            raise ValueError(f"No section {section!r} in {source}. Use a label from search results.")
        return f"[{source}, {section}]\n{self.sections[source][section]}"
