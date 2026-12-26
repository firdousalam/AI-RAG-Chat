"""PDF processing and answer logic used by the Streamlit app."""

import os
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter

NO_PDF_ANSWER = "NO_PDF_ANSWER"


@dataclass
class Answer:
    """The answer text plus whether it came from PDFs or general knowledge."""

    text: str
    mode: str
    sources: list[str]


def _make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """Create a text splitter after checking that its size settings are usable."""
    # A chunk must have room for new text as well as any repeated overlap.
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """Break plain text into smaller pieces that can be searched separately."""
    return _make_splitter(chunk_size, chunk_overlap).split_text(text.strip())


def build_vector_store(
    pdfs: list[tuple[str, bytes]],
    api_key: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> tuple[Any, int, int]:
    """Read PDF pages, split their text, and create a searchable vector index.

    The return values are the index, number of chunks, and number of text pages.
    """
    import fitz
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    # Keep page numbers with extracted text so answers can point back to evidence.
    page_documents = []
    for source, pdf_bytes in pdfs:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    page_documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": source, "page": page_number},
                        )
                    )

    # Scanned PDFs contain pictures of text; this simple version needs selectable text.
    if not page_documents:
        raise ValueError("No selectable text was found in the uploaded PDFs.")

    # Split each page while carrying its filename and page number into every chunk.
    chunks = _make_splitter(
        chunk_size, chunk_overlap).split_documents(page_documents)
    # Turn text into Gemini embeddings and keep them in a temporary Chroma index.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL",
                            "gemini-embedding-2-preview"),
            google_api_key=api_key,
        ),
        collection_name=f"company-pdfs-{uuid4().hex}",
    )
    return vector_store, len(chunks), len(page_documents)


def _ask_model(system_prompt: str, user_prompt: str, api_key: str) -> str:
    """Send one instruction and one user request to the configured chat model."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        api_key=api_key,
    )
    response = model.invoke(
        [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
    )
    return response.text.strip()


def answer_question(
    vector_store: Any | None,
    question: str,
    api_key: str,
    relevance_threshold: float = 0.35,
) -> Answer:
    """Try the PDFs first, then use general knowledge if they cannot answer.

    A relevance score below the threshold is treated as no useful PDF match.
    """
    # Reject blank questions so they do not trigger unnecessary model requests.
    if not question.strip():
        raise ValueError("Question must not be empty.")

    # Search the PDF index only when the user has indexed documents this session.
    matches = []
    if vector_store is not None:
        matches = [
            (document, score)
            for document, score in vector_store.similarity_search_with_relevance_scores(
                question, k=4
            )
            if score >= relevance_threshold
        ]

    if matches:
        # Give the model only retrieved text and preserve page details for citations.
        context_parts = []
        sources = []
        for document, _ in matches:
            source = document.metadata.get("source", "Unknown PDF")
            page = document.metadata.get("page", "?")
            citation = f"{source}, page {page}"
            context_parts.append(
                f"[Source: {citation}]\n{document.page_content}")
            if citation not in sources:
                sources.append(citation)

        grounded_answer = _ask_model(
            "Answer using only the provided PDF context. Cite claims with the exact source "
            "and page shown in the context. If the context does not answer the question, "
            f"return exactly {NO_PDF_ANSWER} and nothing else.",
            f"Question: {question}\n\nPDF context:\n" +
            "\n\n".join(context_parts),
            api_key,
        )
        # The special marker means the retrieved text did not contain an answer.
        if grounded_answer != NO_PDF_ANSWER:
            return Answer(grounded_answer, "pdf", sources)

    # Either no PDF text matched or the model could not answer from that text.
    # The UI labels this response so it is not mistaken for a company fact.
    general_answer = _ask_model(
        "Answer the user's question using general knowledge. The uploaded company PDFs "
        "did not provide an answer, so do not present guesses about this company as facts. "
        "Be clear when a company-specific fact cannot be verified.",
        question,
        api_key,
    )
    return Answer(general_answer, "general", [])
