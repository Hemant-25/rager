"""Internal page for managing documents. It has no login: run it on localhost only."""
from pathlib import Path

import streamlit as st

from ragagent import config, escalations
from ragagent.knowledge import KnowledgeBase, default_embeddings, fingerprint
from ragagent.loaders import LOADERS

st.set_page_config(page_title="Support admin", page_icon="🗂️")
st.title("Support admin")


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return default_embeddings()


@st.cache_resource(show_spinner="Indexing documents...", max_entries=1)
def get_knowledge_base(version: str) -> KnowledgeBase:
    return KnowledgeBase.build(embeddings=get_embeddings())


documents_tab, questions_tab = st.tabs(["Documents", "Unresolved questions"])

with documents_tab:
    uploads = st.file_uploader(
        "Add documentation (a file with the same name is replaced)",
        type=[suffix.lstrip(".") for suffix in LOADERS],
        accept_multiple_files=True,
    )
    if st.button("Add to knowledge base", disabled=not uploads):
        config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for upload in uploads:
            # .name only: never let an uploaded file name choose the directory
            (config.DOCS_DIR / Path(upload.name).name).write_bytes(upload.getvalue())
    kb = get_knowledge_base(fingerprint())
    for item in kb.skipped:
        st.warning(f"Skipped {item}")
    if kb.sections:
        st.dataframe(
            [{"Document": name, "Sections": len(parts)} for name, parts in kb.sections.items()],
            hide_index=True,
        )
    else:
        st.info("No documents yet.")
    st.caption(f"To remove a document, delete it from {config.DOCS_DIR}")

with questions_tab:
    st.caption("Questions the assistant passed on. Repeated ones show where the docs have gaps.")
    entries = escalations.read_all()
    if entries:
        st.dataframe(entries[::-1], hide_index=True)
    else:
        st.info("Nothing here yet.")
