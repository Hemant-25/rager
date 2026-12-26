"""Internal page for managing documents. It has no login: run it on localhost only."""
from pathlib import Path

import streamlit as st

from ragagent import config, escalations, website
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


documents_tab, website_tab, questions_tab = st.tabs(
    ["Documents", "Import a website", "Unresolved questions"]
)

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

with website_tab:
    if message := st.session_state.pop("import_message", None):
        st.success(message)
    with st.form("find"):
        url = st.text_input("Web address", placeholder="https://docs.example.com/guide/index.html")
        topic = st.text_input("Topic words (optional)", placeholder="backup schedule")
        limit = st.number_input("Most pages to import", 1, 300, 50)
        st.caption("Finds pages in the same folder as the address, using the site's sitemap or links.")
        find = st.form_submit_button("Find pages")
    if find:
        st.session_state.pop("found", None)
        try:
            with st.spinner("Looking for pages..."):
                st.session_state.found = website.find_pages(url, topic, int(limit))
        except Exception as error:
            st.error(str(error))
    if "found" in st.session_state:
        pages, total = st.session_state.found
        if not pages:
            st.warning("No pages found. Try other topic words, or check the address.")
        else:
            st.write(f"{total} pages match. The first {len(pages)} will be imported.")
            st.dataframe([{"Page": page} for page in pages], hide_index=True)
            if st.button(f"Import {len(pages)} pages"):
                bar = st.progress(0.0, "Importing...")
                saved, skipped = website.import_pages(
                    pages, progress=lambda done, count: bar.progress(done / count, f"{done} of {count}")
                )
                del st.session_state.found
                note = f" Skipped {len(skipped)} that were unavailable or nearly empty." if skipped else ""
                st.session_state.import_message = f"Imported {saved} pages.{note}"
                st.rerun()

with questions_tab:
    st.caption("Questions the assistant passed on. Repeated ones show where the docs have gaps.")
    entries = escalations.read_all()
    if entries:
        st.dataframe(entries[::-1], hide_index=True)
    else:
        st.info("Nothing here yet.")
