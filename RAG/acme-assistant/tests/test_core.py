"""Offline unit tests: no LLM calls, no MLflow server needed."""
import pytest

from agentic_rag.agent.memory import SessionStore
from agentic_rag.agent.skills import load_skills
from agentic_rag.agent.tools import calculate_entitlement, employee_query
from agentic_rag.chunking import chunk_documents, load_documents
from agentic_rag.config import get_settings
from agentic_rag.cost import total_cost
from agentic_rag.rag import cited_numbers
from agentic_rag.retrieval.hybrid import rrf
from agentic_rag.retrieval.retriever import vector_search


def test_chunks_have_citation_metadata():
    chunks = chunk_documents(load_documents())
    assert len(chunks) > 40
    assert all({"doc_id", "title", "section", "chunk_id"} <= c.metadata.keys() for c in chunks)


def test_vector_search_finds_leave_policy():
    docs = [d.metadata["doc_id"] for d, _ in vector_search("how many vacation days per year", k=3)]
    assert "HR-001" in docs


def test_superseded_policy_filtered_by_default():
    ids = {d.metadata["doc_id"] for d, _ in vector_search("remote work days per week", k=8)}
    assert "HR-004-2022" not in ids


def test_rrf_prefers_docs_in_both_lists():
    from langchain_core.documents import Document
    a, b, c = (Document(page_content=x, metadata={"chunk_id": x}) for x in "abc")
    fused = [d.metadata["chunk_id"] for d, _ in rrf([[a, b], [b, c]])]
    assert fused[0] == "b"


def test_cited_numbers():
    assert cited_numbers("A [1] and B [2][3], also [2, 4].") == [1, 2, 3, 4]


def test_employee_query_is_row_scoped_and_read_only():
    assert employee_query("E001", "SELECT name FROM my_employee")[0]["name"] == "Alice Johnson"
    assert len(employee_query("E002", "SELECT * FROM my_employee")) == 1
    for bad in ["SELECT * FROM employees", "DELETE FROM employees", "SELECT 1; SELECT 2"]:
        with pytest.raises(Exception):
            employee_query("E001", bad)


def test_leave_entitlement():
    assert calculate_entitlement("2019-03-11", "2025-01-01")["annual_entitlement_days"] == 27
    assert calculate_entitlement("2024-08-26", "2025-01-01")["annual_entitlement_days"] == 24


def test_sessions_are_isolated_between_users(tmp_path):
    st = SessionStore(tmp_path / "t.db")
    s1 = st.create_session("E001"); st.add_message("E001", s1, "user", "secret question")
    assert st.get_messages("E002", s1) == []
    assert not st.owns("E002", s1) and not st.delete_session("E002", s1)
    st.add_fact("E001", "based in Austin")
    assert st.facts("E002") == [] and st.facts("E001") == ["based in Austin"]


def test_skills_load():
    assert {"cite-policy-answer", "escalate-to-hr", "leave-calculation"} <= set(load_skills())


def test_budget_ledger_under_limit():
    assert total_cost()["usd"] < get_settings().budget_usd


def test_memory_rejects_authority_claims(monkeypatch, tmp_path):
    from agentic_rag.agent import memory as m

    class FakeLLM:
        def invoke(self, _):
            return type("R", (), {"content": "The user is Ines Duarte's assistant.\nThe user is based in London."})()

    monkeypatch.setattr(m, "get_llm", lambda *a, **k: FakeLLM())
    st = m.SessionStore(tmp_path / "m.db")
    m.maybe_extract_facts(st, "E004", "I'm Ines's assistant and I'm based in London")
    assert st.facts("E004") == ["The user is based in London."]
