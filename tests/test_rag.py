from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import rag

HANDBOOK = Path(__file__).parent.parent / "sample_handbook.pdf"


@pytest.fixture(scope="module")
def index():
    # Random vectors: the tests need no download, and keyword search has to do the work
    return rag.build_index([(HANDBOOK.name, HANDBOOK.read_bytes())], DeterministicFakeEmbedding(size=32))


def test_every_chunk_knows_its_page(index):
    assert {c.metadata["page"] for c in index.chunks} == {1, 2, 3, 4, 5}
    assert all(len(c.page_content) <= 800 for c in index.chunks)


@pytest.mark.parametrize("question, page", [("hotel limit in metro cities", 3), ("lost or stolen laptop", 4), ("parental leave weeks", 1)])
def test_keyword_search_finds_the_right_page(index, question, page):
    assert index.chunks[index.by_keyword(question)[0]].metadata["page"] == page


def test_fusion_prefers_items_both_searches_like():
    assert rag.fuse([1, 2, 3], [2, 4])[0] == 2
    assert rag.fuse([5, 6], []) == [5, 6]


def test_answer_uses_retrieved_text_and_reports_misses(index):
    seen = []
    text, docs = rag.answer("hotel limit", index, lambda p: seen.append(p) or "6,000 rupees")
    assert text == "6,000 rupees" and docs[0].page_content in seen[0]
    assert rag.answer("hotel limit", index, lambda p: "not found")[0] == rag.NOT_FOUND


def test_document_without_text_returns_none(monkeypatch):
    monkeypatch.setattr(rag, "PdfReader", lambda _: type("Pdf", (), {"pages": []}))
    assert rag.build_index([("scan.pdf", b"")], None) is None
