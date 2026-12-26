# Company PDF Assistant (Node.js)

This is the Node.js rewrite of the Python/Streamlit app. It keeps the same main workflow: upload company PDFs, split their text into overlapping chunks, search those chunks, cite matching pages, and use a clearly labeled Gemini general-knowledge fallback when the PDFs do not answer.

## Requirements

- Node.js 20 or newer
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

The Node app can reuse `GEMINI_API_KEY` from the project-root `.env`. It also accepts a Node-specific `Node/.env` file.

## Start on Windows

Open a terminal in the `Node` folder and install the dependencies:

```powershell
npm install
```

If you do not already have `GEMINI_API_KEY` in the project-root `.env`, create a Node-local settings file:

```powershell
Copy-Item .env.example .env
```

Open `Node/.env` and replace `your-gemini-api-key` with your key. The file is ignored by Git. The defaults use `gemini-3.5-flash-lite` for chat and `gemini-embedding-001` for document search. You can change them with `NODE_GEMINI_CHAT_MODEL` and `NODE_GEMINI_EMBEDDING_MODEL`.

Start the app:

```powershell
npm start
```

Open the local URL printed in the terminal, usually [http://localhost:3000](http://localhost:3000). To automatically restart the server while editing, use `npm run dev`.

## How it works

1. Express receives PDF uploads and keeps their bytes in memory; files are not written to disk.
2. PDF.js extracts text page by page. LangChain's recursive splitter makes overlapping chunks and keeps each PDF filename and page number as source information.
3. Gemini creates embeddings for the chunks. LangChain's in-memory vector store finds the most similar chunks when a question arrives.
4. Gemini answers using those chunks and their page references. If the PDF text does not contain the answer, the app asks for a general answer and labels it as not verified by the PDFs.

The API key is read only by the Node server and is never sent to the browser. Uploaded documents and the search index exist only in memory; re-index PDFs after restarting the server. Scanned PDFs with no selectable text are reported as unsupported.

## Test

```powershell
npm test
```

## Files

- `server.js`: Express server, upload and chat endpoints, and error logging.
- `src/rag.js`: PDF extraction, chunking, Gemini embeddings, retrieval, and answer routing.
- `public/`: browser interface.
- `test/rag.test.js`: chunking, citation, and fallback tests without live Gemini calls.