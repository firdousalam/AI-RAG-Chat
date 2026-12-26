import assert from "node:assert/strict";
import test from "node:test";

import { answerQuestion, extractPdfPages, splitText } from "../src/rag.js";

function makeTextPdf(text) {
    const content = `BT\n/F1 12 Tf\n20 100 Td\n(${text}) Tj\nET`;
    const objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        `<< /Length ${Buffer.byteLength(content)} >>\nstream\n${content}\nendstream`,
    ];

    let source = "%PDF-1.4\n";
    const offsets = [0];
    for (let index = 0; index < objects.length; index += 1) {
        offsets.push(Buffer.byteLength(source, "binary"));
        source += `${index + 1} 0 obj\n${objects[index]}\nendobj\n`;
    }

    const crossReferenceOffset = Buffer.byteLength(source, "binary");
    source += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
    for (const offset of offsets.slice(1)) {
        source += `${String(offset).padStart(10, "0")} 00000 n \n`;
    }
    source += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\n`;
    source += `startxref\n${crossReferenceOffset}\n%%EOF`;
    return Buffer.from(source, "binary");
}

test("extractPdfPages reads PDF text and releases the PDF.js loading task", async () => {
    const pages = await extractPdfPages(makeTextPdf("Hello PDF"));

    assert.equal(pages.length, 1);
    assert.equal(pages[0].pageNumber, 1);
    assert.match(pages[0].pageContent, /Hello PDF/);
});

test("splitText makes short chunks with shared boundary text", async () => {
    const chunks = await splitText("abcdefghijklmnopqrstuvwxyz", 10, 3);

    assert.ok(chunks.length > 1);
    assert.ok(chunks.every((chunk) => chunk.length <= 10));
    assert.ok(chunks[0].slice(-3) === chunks[1].slice(0, 3));
});

test("answerQuestion uses the general fallback when no PDFs are indexed", async () => {
    const prompts = [];
    const model = {
        async invoke(messages) {
            prompts.push(messages);
            return { text: "A general answer." };
        },
    };

    const answer = await answerQuestion({
        vectorStore: null,
        question: "What is a company?",
        apiKey: "test-key",
        model,
    });

    assert.equal(answer.text, "A general answer.");
    assert.equal(answer.mode, "general");
    assert.deepEqual(answer.sources, []);
    assert.match(prompts[0][0][1], /general knowledge/i);
});

test("answerQuestion cites the PDF page when the model finds an answer", async () => {
    const model = {
        async invoke() {
            return { text: "The company started in 2001." };
        },
    };
    const vectorStore = {
        async similaritySearch() {
            return [
                {
                    pageContent: "The company started in 2001.",
                    metadata: { source: "about.pdf", page: 2 },
                },
            ];
        },
    };

    const answer = await answerQuestion({
        vectorStore,
        question: "When did it start?",
        apiKey: "test-key",
        model,
    });

    assert.equal(answer.mode, "pdf");
    assert.deepEqual(answer.sources, ["about.pdf, page 2"]);
});