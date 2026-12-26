import { GoogleGenAI } from "@google/genai";
import { ChatGoogle } from "@langchain/google/node";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { getDocument } from "pdfjs-dist/legacy/build/pdf.mjs";

export const NO_PDF_ANSWER = "NO_PDF_ANSWER";

// Extract selectable text one page at a time so citations can name the PDF page.
export async function extractPdfPages(pdfBytes) {
    const loadingTask = getDocument({
        data: new Uint8Array(pdfBytes),
        useSystemFonts: true,
        isEvalSupported: false,
    });

    try {
        const pdf = await loadingTask.promise;
        const pages = [];

        for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
            const page = await pdf.getPage(pageNumber);
            const content = await page.getTextContent();
            const text = content.items
                .map((item) => ("str" in item ? item.str : ""))
                .join(" ")
                .replace(/\s+/g, " ")
                .trim();

            if (text) {
                pages.push({ pageContent: text, pageNumber });
            }
        }

        return pages;
    } finally {
        await loadingTask.destroy();
    }
}

// Convert the PDF pages into overlapping chunks and index them for semantic search.
export async function indexPdfFiles(
    files,
    {
        apiKey,
        embeddingModel = "gemini-embedding-001",
        chunkSize = 1000,
        chunkOverlap = 150,
    },
) {
    if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
        throw new Error("Chunk size must be a positive whole number.");
    }
    if (
        !Number.isInteger(chunkOverlap) ||
        chunkOverlap < 0 ||
        chunkOverlap >= chunkSize
    ) {
        throw new Error("Chunk overlap must be non-negative and smaller than chunk size.");
    }
    if (!files.length) {
        throw new Error("Upload at least one PDF before indexing.");
    }

    const pageDocuments = [];
    for (const file of files) {
        const pages = await extractPdfPages(file.buffer);
        for (const page of pages) {
            pageDocuments.push({
                pageContent: page.pageContent,
                metadata: { source: file.originalname, page: page.pageNumber },
            });
        }
    }

    if (!pageDocuments.length) {
        throw new Error("No selectable text was found in the uploaded PDFs.");
    }

    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize,
        chunkOverlap,
    });
    const chunks = await splitter.createDocuments(
        pageDocuments.map((document) => document.pageContent),
        pageDocuments.map((document) => document.metadata),
    );

    // Gemini embeddings let the vector store find chunks with related meaning.
    const googleAi = new GoogleGenAI({ apiKey });
    const embeddings = {
        async embedDocuments(texts) {
            const response = await googleAi.models.embedContent({
                model: embeddingModel,
                contents: texts,
                config: { taskType: "RETRIEVAL_DOCUMENT" },
            });
            return response.embeddings.map((embedding) => embedding.values);
        },
        async embedQuery(text) {
            const response = await googleAi.models.embedContent({
                model: embeddingModel,
                contents: text,
                config: { taskType: "RETRIEVAL_QUERY" },
            });
            return response.embeddings[0].values;
        },
    };

    const vectorStore = await MemoryVectorStore.fromDocuments(chunks, embeddings);
    return {
        vectorStore,
        chunkCount: chunks.length,
        pageCount: pageDocuments.length,
    };
}

// Try PDF evidence first. Use general knowledge only when the documents cannot answer.
export async function answerQuestion({
    vectorStore,
    question,
    apiKey,
    chatModel = "gemini-3.5-flash-lite",
    model,
}) {
    if (!question.trim()) {
        throw new Error("Question must not be empty.");
    }

    const chat = model ?? new ChatGoogle({ model: chatModel, apiKey });
    const matches = vectorStore
        ? await vectorStore.similaritySearch(question, 4)
        : [];

    if (matches.length) {
        const sources = [];
        const context = matches
            .map((document) => {
                const source = document.metadata.source ?? "Unknown PDF";
                const page = document.metadata.page ?? "?";
                const citation = `${source}, page ${page}`;
                if (!sources.includes(citation)) {
                    sources.push(citation);
                }
                return `[Source: ${citation}]\n${document.pageContent}`;
            })
            .join("\n\n");

        const response = await chat.invoke([
            [
                "system",
                `Answer only from the supplied PDF text and cite its exact filename and page. If it does not answer the question, return exactly ${NO_PDF_ANSWER} and nothing else.`,
            ],
            ["human", `Question: ${question}\n\nPDF text:\n${context}`],
        ]);
        const text = response.text.trim();

        if (text !== NO_PDF_ANSWER) {
            return { text, mode: "pdf", sources };
        }
    }

    const response = await chat.invoke([
        [
            "system",
            "Answer from general knowledge. The uploaded company PDFs did not contain an answer. Do not guess company-specific facts; say when those facts cannot be verified from the available documents.",
        ],
        ["human", question],
    ]);

    return { text: response.text.trim(), mode: "general", sources: [] };
}

export async function splitText(text, chunkSize = 1000, chunkOverlap = 150) {
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize,
        chunkOverlap,
    });
    return splitter.splitText(text.trim());
}