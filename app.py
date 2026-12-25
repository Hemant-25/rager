"""Customer-facing support chat. Manage documents with admin.py instead."""
import logging

import streamlit as st

from ragagent import config
from ragagent.agent import RagAgent
from ragagent.knowledge import KnowledgeBase, default_embeddings, fingerprint

st.set_page_config(page_title=f"{config.COMPANY_NAME} support", page_icon="💬")
st.title(f"{config.COMPANY_NAME} support")
st.caption("AI assistant. Answers come from our documentation and can contain mistakes.")


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return default_embeddings()


@st.cache_resource(show_spinner="Getting ready...", max_entries=1)
def get_knowledge_base(version: str) -> KnowledgeBase:
    return KnowledgeBase.build(embeddings=get_embeddings())


def reset_chat() -> None:
    st.session_state.pop("agent", None)
    st.session_state.history = []


# A changed fingerprint picks up documents added in admin.py without a restart.
kb = get_knowledge_base(fingerprint())
if not kb.sections:
    st.info(f"This assistant is not set up yet. Please contact {config.SUPPORT_CONTACT}.")
    st.stop()

st.session_state.setdefault("history", [])
if st.session_state.history:
    st.button("New chat", on_click=reset_chat)
for role, text in st.session_state.history:
    st.chat_message(role).markdown(text)

if question := st.chat_input("How can we help?", max_chars=config.MAX_QUESTION_CHARS):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("_Checking the documentation..._")
        answer = ""
        try:
            if "agent" not in st.session_state:
                st.session_state.agent = RagAgent(kb)
            agent = st.session_state.agent
            if agent.kb is not kb:
                agent.use(kb)
            for kind, value in agent.ask(question):
                if kind != "tool":
                    answer += value
                    if answer.strip():
                        placeholder.markdown(answer)
            st.session_state.history += [("user", question), ("assistant", answer)]
        except Exception:  # customers get a way forward; details go to the server log
            logging.exception("Support chat failed")
            placeholder.error(f"Sorry, something went wrong. Please contact {config.SUPPORT_CONTACT}.")
