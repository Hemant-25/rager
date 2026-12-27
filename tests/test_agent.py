import hashlib
import shutil
from types import SimpleNamespace as NS

import pytest
from docx import Document
from fpdf import FPDF
from google.genai import types
from langchain_core.embeddings import Embeddings

from ragagent import config, escalations
from ragagent.agent import RagAgent, cited_numbers, declare
from ragagent.knowledge import KnowledgeBase
from ragagent.loaders import load_sections


class BagOfWords(Embeddings):
    """Offline stand-in for the real embedding model."""

    def embed_query(self, text):
        vector = [0.0] * 256
        for word in text.lower().split():
            vector[hashlib.md5(word.strip(".,").encode()).digest()[0]] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture(autouse=True)
def escalation_log(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ESCALATIONS_FILE", tmp_path / "escalations.jsonl")


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    shutil.copytree(config.ROOT / "examples", folder)
    pdf = FPDF()
    for text in ("Welcome to the manual", "Warranty lasts eighteen months"):
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, text)
    pdf.output(str(folder / "manual.pdf"))
    word = Document()
    word.add_heading("Shipping", 1)
    word.add_paragraph("Parcels leave the depot daily.")
    table = word.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Express", "2 days"
    word.save(str(folder / "shipping.docx"))
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    return folder


@pytest.fixture
def kb(docs, tmp_path):
    return KnowledgeBase.build(docs, tmp_path / "index", BagOfWords())


def test_every_format_is_split_into_citable_sections(kb):
    assert "eighteen months" in kb.read_section("manual.pdf", "p.2").text
    assert "Express | 2 days" in kb.read_section("shipping.docx", "Shipping").text
    assert "14 days" in kb.read_section("billing_faq.md", "Refunds").text
    assert "acme-sync resume" in kb.read_section("troubleshooting.html", "Error E42: sync stopped").text


def test_code_comments_are_not_headings_and_duplicates_are_kept(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Setup\n```\n# comment\n```\n# Setup\nsecond")
    sections = load_sections(path)
    assert list(sections) == ["Setup", "Setup #2"]
    assert "# comment" in sections["Setup"]


def test_search_labels_source(kb):
    (hit,) = kb.search("Warranty lasts eighteen months", k=1)
    assert (hit.source, hit.section) == ("manual.pdf", "p.2")


def test_broken_file_is_skipped_not_fatal(kb):
    assert len(kb.skipped) == 1 and kb.skipped[0].startswith("broken.pdf")


def test_index_is_reused_until_documents_change(kb, docs, tmp_path, monkeypatch):
    calls = []
    real = load_sections
    monkeypatch.setattr("ragagent.knowledge.load_sections", lambda p: calls.append(p) or real(p))
    KnowledgeBase.build(docs, tmp_path / "index", BagOfWords())
    assert calls == []
    (docs / "new.txt").write_text("Fresh text")
    again = KnowledgeBase.build(docs, tmp_path / "index", BagOfWords())
    assert calls and "new.txt" in again.sections


def test_empty_folder(tmp_path):
    kb = KnowledgeBase.build(tmp_path / "none", tmp_path / "index", BagOfWords())
    assert kb.search("anything") == [] and "No documentation" in kb.list_documents()


def reply(*parts, finish="STOP"):
    content = types.Content(role="model", parts=list(parts))
    return [types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=finish)]
    )]


def fake_client(*responses):
    queue = list(responses)
    return NS(models=NS(generate_content_stream=lambda **kwargs: queue.pop(0)))


def tool_call(name, args):
    call = types.FunctionCall(id="t1", name=name, args=args)
    return reply(types.Part(function_call=call, thought_signature=b"sig"))


def final(text):
    return reply(types.Part(text="hidden", thought=True), types.Part(text=text))


def tool_response(agent):
    return agent.messages[2].parts[0].function_response


def test_agent_runs_tool_then_answers(kb):
    client = fake_client(tool_call("search_documents", {"query": "Refunds"}), final("14 days"))
    agent = RagAgent(kb, client)
    events = list(agent.ask("Can I get a refund?"))
    assert ("text", "14 days") in events
    assert ("text", "hidden") not in events
    assert "billing_faq.md" in tool_response(agent).response["output"]
    assert tool_response(agent).id == "t1"
    assert agent.messages[1].parts[0].thought_signature == b"sig"


def test_bad_tool_input_is_reported_to_model(kb):
    client = fake_client(
        tool_call("read_section", {"source": "manual.pdf", "section": "p.99"}), final("ok")
    )
    agent = RagAgent(kb, client)
    list(agent.ask("page 99"))
    assert "error" in tool_response(agent).response


@pytest.mark.parametrize("broken", [reply(finish="MAX_TOKENS"), reply(), []])
def test_failed_turn_is_removed_from_memory(kb, broken):
    client = fake_client(broken)
    agent = RagAgent(kb, client)
    with pytest.raises(RuntimeError):
        list(agent.ask("hi"))
    assert agent.messages == []


def test_escalation_is_logged_with_the_question(kb):
    call = {"summary": "Wants a refund", "reason": "account_action"}
    agent = RagAgent(kb, fake_client(tool_call("escalate_to_human", call), final("ok")))
    list(agent.ask("Refund me"))
    assert "output" in tool_response(agent).response
    assert escalations.read_all()[0]["question"] == "Refund me"


def test_switching_index_keeps_conversation(kb):
    agent = RagAgent(kb, fake_client(final("hello")))
    list(agent.ask("hi"))
    agent.use(kb)
    assert len(agent.messages) == 2


def test_tool_declarations_describe_their_inputs(kb):
    tools = {d.name: d for d in declare(RagAgent(kb, fake_client()).tools).function_declarations}
    schema = tools["escalate_to_human"].parameters_json_schema
    assert schema["required"] == ["summary", "reason"]
    assert "account_action" in schema["properties"]["reason"]["enum"]
    assert all(d.description for d in tools.values())


def test_wrong_argument_type_is_reported_to_model(kb):
    call = tool_call("escalate_to_human", {"summary": "x", "reason": "made_up"})
    agent = RagAgent(kb, fake_client(call, final("ok")))
    list(agent.ask("hi"))
    assert "error" in tool_response(agent).response and escalations.read_all() == []


def test_answer_lists_only_the_passages_it_cites(kb):
    call = tool_call("search_documents", {"query": "Refunds", "k": 3})
    agent = RagAgent(kb, fake_client(call, final("14 days [1]. Unknown [99].")))
    (references,) = [value for kind, value in agent.ask("Refund?") if kind == "references"]
    assert [r.number for r in references] == [1]
    assert references[0].text and references[0].source in kb.sections


def test_reference_numbers_are_stable_across_questions(kb):
    read = {"source": "billing_faq.md", "section": "Refunds"}
    agent = RagAgent(kb, fake_client(
        tool_call("read_section", read), final("a [1]"), tool_call("read_section", read), final("b [1]")))
    first = list(agent.ask("one"))[-1][1]
    second = list(agent.ask("two"))[-1][1]
    assert first == second and len(agent.references) == 1


def test_general_answer_has_no_references(kb):
    assert list(RagAgent(kb, fake_client(final("Paris"))).ask("Capital of France?"))[-1] == ("references", [])


def test_code_is_not_mistaken_for_a_citation():
    assert cited_numbers("Yes [2][1], see [3, 2]. `a[7]`\n```\nb[8]\n```") == [2, 1, 3]
