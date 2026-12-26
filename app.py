"""The user interface for uploading company PDFs and asking questions about them."""

import logging
import os

import streamlit as st
from dotenv import load_dotenv

from rag import answer_question, build_vector_store

# Write diagnostics to the terminal that is running Streamlit. This logger is
# configured once because Streamlit reruns this file after most interactions.
server_logger = logging.getLogger("company_pdf_assistant")
server_logger.setLevel(logging.INFO)
server_logger.propagate = False
if not server_logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    server_logger.addHandler(console_handler)

# Read settings from .env so API keys stay out of the Python source files.
load_dotenv()
# Configure the browser page before drawing any Streamlit controls.
st.set_page_config(page_title="Company PDF Assistant",
                   page_icon="C", layout="centered")

# Streamlit reruns this file after most clicks, so keep chat and indexed data
# in session state to preserve them between those reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

st.title("Company PDF Assistant")
st.write("Ask questions about company documents, with answers grounded in the PDFs you index.")

# The sidebar holds setup choices that should stay separate from the chat.
with st.sidebar:
    st.header("Documents")
    api_key = st.text_input(
        "Gemini API key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
    )
    uploaded_files = st.file_uploader(
        "Upload company PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    # Chunk size controls how much text goes into one searchable piece.
    # Overlap repeats a little text between pieces so nearby context is not lost.
    chunk_size = st.number_input(
        "Chunk size (characters)", min_value=100, max_value=3000, value=1000, step=100
    )
    chunk_overlap = st.number_input(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=int(chunk_size) - 1,
        value=min(150, int(chunk_size) - 1),
        step=25,
    )

    # Index only after an explicit click, because creating embeddings calls the API.
    if st.button("Index PDFs", type="primary", use_container_width=True):
        if not api_key:
            st.error("Enter a Gemini API key before indexing.")
        elif not uploaded_files:
            st.error("Upload at least one PDF before indexing.")
        else:
            try:
                # Keep each file's name alongside its bytes for citations later.
                pdfs = [(file.name, file.getvalue())
                        for file in uploaded_files]
                server_logger.info(
                    "Starting PDF indexing with Gemini embedding model %s.",
                    os.getenv("GEMINI_EMBEDDING_MODEL",
                              "gemini-embedding-2-preview"),
                )
                with st.spinner("Extracting, chunking, and indexing PDF text..."):
                    store, chunk_count, page_count = build_vector_store(
                        pdfs,
                        api_key,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                # Save the searchable index for this browser session.
                st.session_state.vector_store = store
                st.session_state.indexed_files = [
                    file.name for file in uploaded_files]
                st.success(
                    f"Indexed {page_count} pages into {chunk_count} chunks.")
            except Exception as error:
                server_logger.exception(
                    "PDF indexing failed. Check the Gemini API error and account limits."
                )
                st.error(
                    f"Could not index the PDFs. See the Streamlit terminal for details. Error: {error}"
                )

# Show which documents the current in-memory search index contains.
if st.session_state.indexed_files:
    st.caption("Indexed: " + ", ".join(st.session_state.indexed_files))
else:
    st.info("You can ask general questions now. Index PDFs to ground company answers in documents.")

# Re-draw earlier messages because Streamlit runs this script again after clicks.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message["mode"] == "pdf":
                st.caption("Grounded in uploaded PDFs")
                if message["sources"]:
                    st.caption("Sources: " + "; ".join(message["sources"]))
            elif message["mode"] == "general":
                st.caption(
                    "General knowledge fallback; not verified by the uploaded PDFs")
            else:
                st.caption("Request failed; no answer was generated.")

# The chat box stays disabled until a key is available for the language model.
question = st.chat_input("Ask a question", disabled=not api_key)
if question:
    # Save the question first so it remains visible while the answer is prepared.
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        server_logger.info(
            "Starting answer request with Gemini chat model %s.",
            os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        )
        with st.spinner("Finding an answer..."):
            answer = answer_question(
                st.session_state.vector_store,
                question,
                api_key,
            )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer.text,
                "mode": answer.mode,
                "sources": answer.sources,
            }
        )
    except Exception as error:
        # Show a readable message in the chat if a file or API request fails.
        server_logger.exception(
            "Question answering failed. Check the Gemini API error and account limits."
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    "I could not answer that question. See the Streamlit terminal "
                    f"for details. Error: {error}"
                ),
                "mode": "error",
                "sources": [],
            }
        )
    # Run the page again so the newly saved answer appears in the chat history.
    st.rerun()
