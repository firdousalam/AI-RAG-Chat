# Company PDF Assistant

A small retrieval-augmented generation (RAG) app for asking questions about company PDFs. It extracts page text, splits it into overlapping chunks, retrieves the most relevant chunks, and asks an LLM to answer from that evidence. When the PDFs do not contain an answer, it uses a clearly labeled general-knowledge fallback.

## Features

- Upload and index multiple text-based PDF files.
- Tune chunk size and overlap in the sidebar. Defaults are 1,000 characters and 150 characters of overlap.
- Retrieve up to four relevant chunks from an in-memory Chroma vector store.
- Show PDF source names and page numbers for document-grounded answers.
- Fall back to general LLM knowledge when no relevant PDF text is found or the retrieved context does not answer the question.
- Label fallback answers as unverified by the uploaded PDFs.

## Requirements

- Python 3.11 or newer
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

PDF text and questions are sent to Google Gemini for embeddings and answer generation. Do not upload confidential documents unless your organization's policies allow that processing.

## Start the project on Windows

Open this project folder in VS Code, then open **Terminal > New Terminal**. The commands below create a private Python environment for this project, install its libraries, and start the local website.

1. Create and activate the private environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The environment keeps this project's Python libraries separate from other projects on your computer.

2. Install the libraries the project needs:

```powershell
python -m pip install -r requirements.txt
```

3. Create your local settings file and add your Gemini API key:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

This creates `.env` only when it does not already exist, so it will not overwrite a key you have saved. Open `.env` in VS Code and replace `your-gemini-api-key` with your real key from Google AI Studio. Keep this key private; `.env` is excluded from Git.

```dotenv
GEMINI_API_KEY=your-gemini-api-key
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2-preview
```

4. Start the app:

```powershell
python -m streamlit run app.py
```

The terminal will show a local address, usually [http://localhost:8501](http://localhost:8501). Open it in your browser. You can also paste the Gemini API key into the app's password field instead of saving it in `.env`.

## What happens when it starts

`app.py` is the entry point: it loads your local settings, creates the page and sidebar, and prepares an empty chat for your browser session. Upload PDFs and select **Index PDFs** to extract their text and build a temporary search index. That index stays in memory for the current session, so you will need to index the PDFs again after restarting the app. Then ask a question in the chat box.

## How it works

1. PyMuPDF reads selectable text from each PDF page and records its filename and page number.
2. LangChain's `RecursiveCharacterTextSplitter` breaks the page text into chunks. The default chunk is 1,000 characters, with 150 characters repeated between neighboring chunks so a sentence near a boundary keeps some context.
3. Gemini `gemini-embedding-2-preview` turns each chunk into numbers that represent its meaning. Chroma stores those numbers in memory for the current app session.
4. When you ask a question, the app searches for up to four related chunks. A match must have a relevance score of at least `0.35` to be used as PDF evidence.
5. The chat model is told to answer only from those chunks and cite the PDF page. If there is no strong match, or the text does not contain the answer, the app asks the model for a general-knowledge answer instead.
6. The chat labels the result as either grounded in PDFs or a general fallback. The fallback is not evidence about the company.

The fallback does not search the web and may not know current facts. It should not be treated as a source for company-specific details that are absent from the PDFs. Scanned/image-only PDFs need OCR; this starter currently reports when it cannot find selectable text.

## View server errors

Keep the terminal open while the app is running. When Gemini indexing or chat fails, the server writes the operation, selected model, and full error traceback to that terminal. The logs do not include your API key, question text, or PDF contents. For a free-tier account, the error may identify a request limit, quota, or model availability issue; use the exact message in the traceback to see which one occurred.

## Run tests

```powershell
python -m pytest -q
```

## Project files

- `app.py`: Streamlit interface and chat session.
- `rag.py`: PDF extraction, chunking, vector indexing, retrieval, and answer routing.
- `tests/test_rag.py`: focused tests for chunk boundaries and PDF-versus-fallback routing.

The Python comments in `app.py`, `rag.py`, and `tests/test_rag.py` explain the purpose of the main sections and why they are needed.