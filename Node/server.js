import "dotenv/config";
import dotenv from "dotenv";
import express from "express";
import multer from "multer";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { answerQuestion, indexPdfFiles } from "./src/rag.js";

const app = express();
const port = Number(process.env.PORT || 3000);
const thisFolder = path.dirname(fileURLToPath(import.meta.url));
const publicFolder = path.join(thisFolder, "public");

// Prefer Node/.env, then reuse the existing project-root .env if no key is set.
dotenv.config({ path: path.join(thisFolder, ".env") });
if (!process.env.GEMINI_API_KEY) {
    dotenv.config({ path: path.join(thisFolder, "..", ".env") });
}

const indexedSessions = new Map();
const chatModel =
    process.env.NODE_GEMINI_CHAT_MODEL ||
    process.env.GEMINI_CHAT_MODEL ||
    "gemini-3.5-flash-lite";
const embeddingModel =
    process.env.NODE_GEMINI_EMBEDDING_MODEL || "gemini-embedding-001";
const apiKey = process.env.GEMINI_API_KEY;

// Keep uploaded files in memory and reject oversized or non-PDF uploads.
const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 20 * 1024 * 1024, files: 5 },
    fileFilter(_request, file, callback) {
        if (file.mimetype !== "application/pdf") {
            callback(new Error("Only PDF files can be uploaded."));
            return;
        }
        callback(null, true);
    },
});

app.use(express.json({ limit: "1mb" }));
app.use(express.static(publicFolder));

function isValidSessionId(value) {
    return typeof value === "string" && /^[a-zA-Z0-9-]{16,80}$/.test(value);
}

app.get("/api/status", (_request, response) => {
    response.json({
        ready: Boolean(apiKey),
        chatModel,
        embeddingModel,
    });
});

app.post("/api/index", upload.array("files", 5), async (request, response) => {
    const { sessionId } = request.body;
    if (!isValidSessionId(sessionId)) {
        response.status(400).json({ error: "This browser session is not valid. Refresh the page and try again." });
        return;
    }
    if (!apiKey) {
        response.status(503).json({ error: "Set GEMINI_API_KEY in Node/.env or the project-root .env file." });
        return;
    }
    if (!request.files?.length) {
        response.status(400).json({ error: "Choose at least one PDF before indexing." });
        return;
    }

    try {
        const chunkSize = Number(request.body.chunkSize || 1000);
        const chunkOverlap = Number(request.body.chunkOverlap || 150);
        console.info(
            `Indexing ${request.files.length} PDF file(s) with ${embeddingModel}.`,
        );
        const result = await indexPdfFiles(request.files, {
            apiKey,
            embeddingModel,
            chunkSize,
            chunkOverlap,
        });

        indexedSessions.set(sessionId, result.vectorStore);
        response.json({
            files: request.files.map((file) => file.originalname),
            pageCount: result.pageCount,
            chunkCount: result.chunkCount,
        });
    } catch (error) {
        console.error(`PDF indexing failed with ${embeddingModel}:`, error);
        response.status(500).json({
            error: `Could not index the PDFs. Check the Node server terminal for details. ${error.message}`,
        });
    }
});

app.post("/api/ask", async (request, response) => {
    const { sessionId, question } = request.body ?? {};
    if (!isValidSessionId(sessionId)) {
        response.status(400).json({ error: "This browser session is not valid. Refresh the page and try again." });
        return;
    }
    if (!apiKey) {
        response.status(503).json({ error: "Set GEMINI_API_KEY in Node/.env or the project-root .env file." });
        return;
    }
    if (typeof question !== "string" || !question.trim()) {
        response.status(400).json({ error: "Enter a question first." });
        return;
    }

    try {
        console.info(`Answer request started with ${chatModel}.`);
        const answer = await answerQuestion({
            vectorStore: indexedSessions.get(sessionId) ?? null,
            question,
            apiKey,
            chatModel,
        });
        response.json(answer);
    } catch (error) {
        console.error(`Question answering failed with ${chatModel}:`, error);
        response.status(500).json({
            error: `Could not answer the question. Check the Node server terminal for details. ${error.message}`,
        });
    }
});

// Send readable upload errors back to the browser and keep their detail in the server log.
app.use((error, _request, response, next) => {
    console.error("Request failed:", error);
    if (response.headersSent) {
        next(error);
        return;
    }
    const status = error instanceof multer.MulterError ? 400 : 400;
    response.status(status).json({ error: error.message });
});

app.listen(port, "127.0.0.1", () => {
    console.info(`Company PDF Assistant is ready at http://localhost:${port}`);
    console.info(`Gemini chat model: ${chatModel}`);
    console.info(`Gemini embedding model: ${embeddingModel}`);
    if (!apiKey) {
        console.warn("GEMINI_API_KEY is missing. Add it to Node/.env or the project-root .env file.");
    }
});