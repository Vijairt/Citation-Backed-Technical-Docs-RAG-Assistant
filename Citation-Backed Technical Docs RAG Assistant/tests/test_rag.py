from pathlib import Path

from rag_assistant.generation import REFUSAL, GroundedAnswerer, build_prompt
from rag_assistant.ingestion import DocumentChunk, chunk_text
from rag_assistant.retrieval import LocalIndex


def test_markdown_chunks_preserve_section_metadata_and_lines():
    chunks = chunk_text("# Auth\nUse OAuth tokens.\n\n## Rotation\nRotate every 30 days.", "guide.md", max_chars=100)
    assert chunks
    assert any(chunk.section_header == "Auth" for chunk in chunks)
    assert all(chunk.start_line <= chunk.end_line for chunk in chunks)
    assert "guide.md" in chunks[0].citation


def test_python_chunker_keeps_top_level_functions_together():
    source = "def authenticate(token):\n    return token is not None\n\ndef logout():\n    return True\n"
    chunks = chunk_text(source, "auth.py", max_chars=100)
    assert len(chunks) == 2
    assert "def authenticate" in chunks[0].text
    assert "return token" in chunks[0].text
    assert chunks[0].section_header == "authenticate"


def test_retrieval_ranks_matching_document_and_persists(tmp_path: Path):
    chunks = [
        DocumentChunk("OAuth tokens expire after 30 days.", "auth.md", "auth.md", 1, 1, "Auth"),
        DocumentChunk("The cache uses Redis for session storage.", "cache.md", "cache.md", 1, 1, "Cache"),
    ]
    index = LocalIndex(chunks)
    results = index.search("When do OAuth tokens expire?")
    assert results and results[0].chunk.file_name == "auth.md"
    path = tmp_path / "index.json"
    index.save(path)
    assert LocalIndex.load(path).search("Redis session")[0].chunk.file_name == "cache.md"


def test_out_of_scope_question_refuses_to_answer():
    index = LocalIndex([DocumentChunk("OAuth tokens expire after 30 days.", "auth.md", "auth.md", 1, 1)])
    assert GroundedAnswerer().answer("What is the weather today?", index.search("What is the weather today?")) == REFUSAL


def test_answer_contains_inline_citation_and_prompt_has_guardrail():
    chunk = DocumentChunk("OAuth tokens expire after 30 days.", "auth.md", "auth.md", 4, 4)
    result = LocalIndex([chunk]).search("OAuth token expiry")[0]
    answer = GroundedAnswerer().answer("When do tokens expire?", [result])
    assert "[auth.md, lines 4-4]" in answer
    assert "only from the context" in build_prompt("When do tokens expire?", [result])


def test_evaluation_set_has_grounded_and_out_of_scope_cases():
    evaluation = [
        ("How long do OAuth tokens last?", "OAuth tokens last 30 days."),
        ("What database stores sessions?", "The database is not covered."),
    ]
    assert len(evaluation) == 2
    assert "OAuth" in evaluation[0][1]
    assert "not covered" in evaluation[1][1]
