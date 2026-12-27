"""Document indexing and search, using LangChain's splitter and vector store."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .loaders import LOADERS, load_sections, source_url, title_of

INDEX_VERSION = 4  # raise it when loading or chunking changes, to rebuild saved indexes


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
    settings = (INDEX_VERSION, config.EMBEDDING_MODEL, config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.MAX_SECTION_CHARS)
    h.update(repr(settings).encode())
    for path in find_documents(docs_dir):
        h.update(path.relative_to(docs_dir).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


@dataclass(frozen=True)
class Passage:
    source: str   # file name or web address
    section: str
    title: str    # document title
    link: str     # where to open it, or ""
    text: str


class KnowledgeBase:
    def __init__(self, store, sections: dict[str, dict[str, str]], links: dict[str, str], skipped: list[str]):
        self.store = store
        self.links = links        # file name -> address it came from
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
                return cls(store, meta["sections"], meta["links"], meta["skipped"])

        sections: dict[str, dict[str, str]] = {}
        links: dict[str, str] = {}
        skipped: list[str] = []
        for path in find_documents(docs_dir):
            name, link = path.relative_to(docs_dir).as_posix(), source_url(path)
            if link and path.suffix.lower() in (".html", ".htm"):
                name = link  # clearer than the file name a web page was saved under
            try:
                loaded = load_sections(path)
            except Exception as error:  # one broken file must not block the rest
                skipped.append(f"{name} ({type(error).__name__})")
                continue
            if loaded:
                sections[name] = loaded
                if link:
                    links[name] = link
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
        # Name the document in every chunk: a section called "Procedure" means little alone.
        for chunk in chunks:
            name, label = chunk.metadata["source"], chunk.metadata["section"]
            title = title_of(name, sections[name])
            heading = title if label == title else f"{title} > {label}"
            chunk.page_content = f"{heading}\n{chunk.page_content}"
        store = InMemoryVectorStore.from_documents(chunks, embeddings) if chunks else None

        # Write then rename, so the customer app never reads a half-written index.
        index_dir.mkdir(parents=True, exist_ok=True)
        temporary = index_dir / f"tmp-{os.getpid()}"
        if store:
            store.dump(str(temporary))
            temporary.replace(vectors_path)
        temporary.write_text(
            json.dumps({"fingerprint": current, "sections": sections, "links": links, "skipped": skipped})
        )
        temporary.replace(meta_path)
        return cls(store, sections, links, skipped)

    def _passage(self, source: str, section: str, text: str) -> Passage:
        link = self.links.get(source, "")
        if link.lower().endswith(".pdf") and section.startswith("p."):
            link += f"#page={section.split()[0][2:]}"
        return Passage(source, section, title_of(source, self.sections[source]), link, text)

    def search(self, query: str, k: int = 5) -> list[Passage]:
        if not self.store:
            return []
        hits = self.store.similarity_search(query, k=max(1, min(k, 10)))
        return [self._passage(d.metadata["source"], d.metadata["section"], d.page_content) for d in hits]

    def list_documents(self) -> str:
        if not self.sections:
            return "No documentation has been added yet."
        if len(self.sections) > 20:  # an imported site: titles are enough
            lines = [f"{name}: {title_of(name, parts)}" for name, parts in self.sections.items()]
            more = [f"...and {len(lines) - 200} more. Use search."] if len(lines) > 200 else []
            return "\n".join(lines[:200] + more)
        return "\n".join(
            f"{name}: {', '.join(list(parts)[:40])}{', ...' if len(parts) > 40 else ''}"
            for name, parts in self.sections.items()
        )

    def read_section(self, source: str, section: str) -> Passage:
        if source not in self.sections:
            raise ValueError(f"Unknown document {source!r}. Call list_documents first.")
        if section not in self.sections[source]:
            raise ValueError(f"No section {section!r} in {source}. Use a label from search results.")
        return self._passage(source, section, self.sections[source][section])
