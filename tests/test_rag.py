import sys
from types import SimpleNamespace

import pytest

import rag
from rag import split_text


def test_split_text_keeps_chunks_within_size_and_overlapping():
    """Check that chunks stay short and repeat boundary text for context."""
    text = "abcdefghijklmnopqrstuvwxyz"

    chunks = split_text(text, chunk_size=10, chunk_overlap=3)

    assert chunks == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_split_text_rejects_invalid_chunk_settings(chunk_size, chunk_overlap):
    """Bad size or overlap settings should stop with a clear error."""
    with pytest.raises(ValueError):
        split_text("some text", chunk_size, chunk_overlap)


def test_answer_question_uses_general_fallback_when_no_pdf_matches(monkeypatch):
    """When no PDF index exists, the answer is marked as general knowledge."""
    prompts = []

    # Replace the real API call so this test is fast and needs no API key.
    def fake_ask_model(system_prompt, user_prompt, api_key):
        prompts.append(system_prompt)
        return "A general answer."

    monkeypatch.setattr(rag, "_ask_model", fake_ask_model)

    answer = rag.answer_question(None, "What is a company?", "test-key")

    assert answer.text == "A general answer."
    assert answer.mode == "general"
    assert answer.sources == []
    assert "general knowledge" in prompts[0]


def test_ask_model_uses_gemini_configuration(monkeypatch):
    """Pass the selected Gemini model and key to the chat integration."""
    captured = {}

    class FakeGeminiChat:
        def __init__(self, **settings):
            captured["settings"] = settings

        def invoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(text="Gemini response")

    # Fake the integration so the test needs neither its package nor a live API key.
    fake_integration = SimpleNamespace(ChatGoogleGenerativeAI=FakeGeminiChat)
    monkeypatch.setitem(
        sys.modules, "langchain_google_genai", fake_integration)
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)

    answer = rag._ask_model("Use the PDF context.",
                            "What happened?", "test-key")

    assert answer == "Gemini response"
    assert captured["settings"] == {
        "model": "gemini-3.5-flash-lite",
        "api_key": "test-key",
    }
    assert captured["messages"] == [
        ("system", "Use the PDF context."),
        ("human", "What happened?"),
    ]


def test_answer_question_returns_pdf_sources_for_grounded_answer(monkeypatch):
    """A relevant PDF answer should keep the filename and page as its source."""
    class Document:
        page_content = "The company was founded in 2001."
        metadata = {"source": "about.pdf", "page": 2}

    class VectorStore:
        def similarity_search_with_relevance_scores(self, question, k):
            return [(Document(), 0.9)]

    # Use a fixed answer instead of making a paid network request in the test.
    monkeypatch.setattr(rag, "_ask_model",
                        lambda *args: "It was founded in 2001.")

    answer = rag.answer_question(
        VectorStore(), "When was it founded?", "test-key")

    assert answer.mode == "pdf"
    assert answer.sources == ["about.pdf, page 2"]
