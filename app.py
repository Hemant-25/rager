"""One page: add documentation on the left, ask questions on the right."""
import logging
import os

import streamlit as st

from ragagent import config, escalations, library
from ragagent.agent import RagAgent, Reference
from ragagent.knowledge import KnowledgeBase, default_embeddings, fingerprint
from ragagent.loaders import LOADERS

ICONS = {"web": "🌐", "drive": "☁️", "folders": "📁"}
TYPES = [suffix.lstrip(".") for suffix in LOADERS]

st.set_page_config(page_title=f"{config.COMPANY_NAME} assistant", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return default_embeddings()


@st.cache_resource(show_spinner="Reading the documentation...", max_entries=1)
def get_knowledge_base(version: str) -> KnowledgeBase:
    return KnowledgeBase.build(embeddings=get_embeddings())


def finish(message: str) -> None:
    """Show a message after the page reloads, with emptied upload boxes."""
    st.session_state.message = message
    st.session_state.upload_round = st.session_state.get("upload_round", 0) + 1
    st.rerun()


def add_link_form() -> None:
    url = st.text_input(
        "Link",
        placeholder="Google Drive, web page or PDF link",
        key=f"link-{st.session_state.get('upload_round', 0)}",
    )
    is_drive = "drive.google.com" in url or "docs.google.com" in url
    scope, topic, limit = "This page only", "", 50
    if url and is_drive:
        st.caption('Works for files and folders shared as "Anyone with the link".')
    elif url:
        scope = st.radio("Import", ["This page only", "Pages in the same section of the site"])
        if scope != "This page only":
            topic = st.text_input("Only pages about (optional)", placeholder="backup schedule")
            limit = int(st.number_input("Most pages to import", 1, 300, 50))
    if st.button("Add link", disabled=not url, type="primary"):
        status = st.empty()
        try:
            with st.spinner("Importing..."):
                saved, skipped = library.add_link(
                    url, scope != "This page only", topic, limit, progress=status.caption
                )
        except Exception as error:
            logging.exception("Import failed")
            st.error(str(error))
            return
        note = f" Skipped {len(skipped)}: {'; '.join(skipped[:5])}" if skipped else ""
        finish(f"Added {saved} document{'' if saved == 1 else 's'}.{note}")


def add_files_form(folder: bool) -> None:
    key = f"{'folder' if folder else 'files'}-{st.session_state.get('upload_round', 0)}"
    uploads = st.file_uploader(
        "Choose a folder from your computer" if folder else "Choose files",
        type=TYPES,
        accept_multiple_files="directory" if folder else True,
        key=key,
    )
    if st.button("Add folder" if folder else "Add files", disabled=not uploads, type="primary"):
        saved = library.add_files(((u.name, u.getvalue()) for u in uploads), folder)
        finish(f"Added {saved} document{'' if saved == 1 else 's'}.")


def documentation_panel() -> KnowledgeBase:
    st.header("Documentation")
    if message := st.session_state.pop("message", None):
        st.success(message)
    link_tab, folder_tab, files_tab = st.tabs(["Link", "Folder", "Files"])
    with link_tab:
        add_link_form()
    with folder_tab:
        add_files_form(folder=True)
    with files_tab:
        add_files_form(folder=False)

    kb = get_knowledge_base(fingerprint())
    st.subheader(f"In use ({len(kb.sections)})")
    if not kb.sections:
        st.caption("Nothing yet. Answers will come from general knowledge until you add something.")
    for group, count in library.groups().items():
        name, button = st.columns([5, 1], vertical_alignment="center")
        kind, _, label = group.partition("/")
        label = f"{ICONS.get(kind, '📄')} {label or group}"
        name.text(f"{label} ({count})" if count > 1 else label)
        if button.button("✕", key=f"remove-{group}", help="Remove"):
            library.remove(group)
            finish(f"Removed {label}. A copy is kept in .removed/.")
    if kb.skipped:
        with st.expander(f"Could not read {len(kb.skipped)} file{'' if len(kb.skipped) == 1 else 's'}"):
            st.text("\n".join(kb.skipped))

    if entries := escalations.read_all():
        with st.expander(f"Questions for your team ({len(entries)})"):
            st.dataframe(entries[::-1], hide_index=True)
    return kb


def show_references(references: list[Reference], searched: bool) -> None:
    if not references:
        if searched:
            st.caption("No documentation was cited for this answer.")
        return
    st.markdown("**References**")
    for ref in references:
        label = ref.title if ref.section == ref.title else f"{ref.title} › {ref.section}"
        with st.expander(f"[{ref.number}] {label}"):
            if ref.link:
                st.link_button("Open source", ref.link)
            if ref.source != ref.link:
                st.caption(ref.source)
            st.text(ref.text)


def answer_question(question: str, kb: KnowledgeBase) -> None:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("_Checking the documentation..._")
        answer, references, searched = "", [], False
        try:
            if "agent" not in st.session_state:
                st.session_state.agent = RagAgent(kb)
            agent = st.session_state.agent
            if agent.kb is not kb:
                agent.use(kb)
            for kind, value in agent.ask(question):
                if kind == "text":
                    answer += value
                    if answer.strip():
                        placeholder.markdown(answer)
                elif kind == "tool":
                    searched = searched or value[0] == "search_documents"
                else:
                    references = value
        except Exception:  # people get a way forward; details go to the server log
            logging.exception("Chat failed")
            placeholder.error(f"Sorry, something went wrong. Please contact {config.SUPPORT_CONTACT}.")
            return
    st.session_state.history.append((question, answer, references, searched))
    st.rerun()  # draw the finished answer from history, with its references


def reset_chat() -> None:
    st.session_state.pop("agent", None)
    st.session_state.history = []


if config.CHAT_ONLY:
    kb = get_knowledge_base(fingerprint())
else:
    with st.sidebar:
        kb = documentation_panel()

title, button = st.columns([5, 1], vertical_alignment="bottom")
title.title(f"{config.COMPANY_NAME} assistant")
st.session_state.setdefault("history", [])
if st.session_state.history:
    button.button("New chat", on_click=reset_chat)
st.caption("Ask anything. Answers use the documentation first and list their references. AI can make mistakes.")

has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
if not has_key:
    if config.CHAT_ONLY:
        st.info(f"The assistant is not available yet. Please contact {config.SUPPORT_CONTACT}.")
    else:
        st.warning("Add your Gemini API key to the .env file after GEMINI_API_KEY=, then restart the app.")

for question, answer, references, searched in st.session_state.history:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        st.markdown(answer)
        show_references(references, searched)

if question := st.chat_input("Ask a question", max_chars=config.MAX_QUESTION_CHARS, disabled=not has_key):
    answer_question(question, kb)
