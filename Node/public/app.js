const sessionStorageKey = "company-pdf-assistant-node-session";
const sessionId = getSessionId();
const selectedFiles = [];
let isReady = false;
let isIndexing = false;
let isAnswering = false;

const fileInput = document.querySelector("#pdf-files");
const fileList = document.querySelector("#file-list");
const fileCount = document.querySelector("#file-count");
const indexButton = document.querySelector("#index-button");
const indexSummary = document.querySelector("#index-summary");
const questionInput = document.querySelector("#question-input");
const sendButton = document.querySelector("#send-button");
const messages = document.querySelector("#messages");
const emptyState = document.querySelector("#empty-state");

// A tab-specific ID keeps this browser's temporary PDF index separate.
function getSessionId() {
    let id = sessionStorage.getItem(sessionStorageKey);
    if (!id) {
        id = crypto.randomUUID();
        sessionStorage.setItem(sessionStorageKey, id);
    }
    return id;
}

async function readJson(response) {
    const payload = await response.json();
    if (!response.ok) {
        throw new Error(payload.error || "The server could not complete that request.");
    }
    return payload;
}

function showStatus(text, state) {
    const status = document.querySelector("#connection-status");
    status.className = `connection-status ${state}`;
    status.innerHTML = `<span class="status-dot"></span>${text}`;
}

function updateButtons() {
    indexButton.disabled = !isReady || isIndexing || selectedFiles.length === 0;
    sendButton.disabled = !isReady || isAnswering || !questionInput.value.trim();
}

function renderFiles() {
    fileList.replaceChildren();
    for (const file of selectedFiles) {
        const row = document.createElement("li");
        row.className = "file-row";
        const name = document.createElement("span");
        name.className = "file-name";
        name.textContent = file.name;
        const size = document.createElement("span");
        size.className = "file-size";
        size.textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB`;
        row.append(name, size);
        fileList.append(row);
    }
    fileCount.textContent = String(selectedFiles.length);
    updateButtons();
}

function addMessage(role, text, { mode = "", sources = [] } = {}) {
    emptyState.hidden = true;
    const item = document.createElement("article");
    item.className = `message message-${role}`;
    const roleLabel = document.createElement("span");
    roleLabel.className = "message-role";
    roleLabel.textContent = role === "user" ? "YOU" : "ASSISTANT";
    const body = document.createElement("p");
    body.className = "message-text";
    body.textContent = text;
    item.append(roleLabel, body);

    if (role === "assistant" && mode === "pdf" && sources.length) {
        const citations = document.createElement("p");
        citations.className = "message-sources";
        citations.textContent = `Sources: ${sources.join("; ")}`;
        item.append(citations);
    } else if (role === "assistant" && mode === "general") {
        const label = document.createElement("p");
        label.className = "message-source-label";
        label.textContent = "General knowledge; not verified by the PDFs";
        item.append(label);
    }

    messages.append(item);
    messages.scrollTop = messages.scrollHeight;
}

fileInput.addEventListener("change", () => {
    selectedFiles.splice(0, selectedFiles.length, ...Array.from(fileInput.files ?? []));
    renderFiles();
});

indexButton.addEventListener("click", async () => {
    if (!selectedFiles.length || isIndexing) return;
    const chunkSize = Number(document.querySelector("#chunk-size").value);
    const chunkOverlap = Number(document.querySelector("#chunk-overlap").value);
    if (chunkOverlap >= chunkSize) {
        indexSummary.textContent = "Overlap must be smaller than chunk size.";
        return;
    }

    isIndexing = true;
    indexButton.textContent = "Indexing PDFs...";
    indexSummary.textContent = "Extracting text and creating searchable chunks...";
    updateButtons();

    const form = new FormData();
    form.append("sessionId", sessionId);
    form.append("chunkSize", String(chunkSize));
    form.append("chunkOverlap", String(chunkOverlap));
    for (const file of selectedFiles) {
        form.append("files", file);
    }

    try {
        const result = await readJson(await fetch("/api/index", { method: "POST", body: form }));
        indexSummary.textContent = `${result.pageCount} pages indexed as ${result.chunkCount} chunks.`;
    } catch (error) {
        indexSummary.textContent = error.message;
    } finally {
        isIndexing = false;
        indexButton.innerHTML = 'Index documents <span aria-hidden="true">→</span>';
        updateButtons();
    }
});

questionInput.addEventListener("input", () => {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 140)}px`;
    updateButtons();
});

document.querySelector("#question-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!question || isAnswering) return;

    addMessage("user", question);
    questionInput.value = "";
    questionInput.style.height = "auto";
    isAnswering = true;
    updateButtons();

    try {
        const answer = await readJson(await fetch("/api/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sessionId, question }),
        }));
        addMessage("assistant", answer.text, answer);
    } catch (error) {
        addMessage("error", error.message);
    } finally {
        isAnswering = false;
        updateButtons();
        questionInput.focus();
    }
});

async function checkServerStatus() {
    try {
        const status = await readJson(await fetch("/api/status"));
        isReady = status.ready;
        if (isReady) {
            showStatus(`Connected · ${status.chatModel}`, "ready");
        } else {
            showStatus("Gemini key not configured", "offline");
        }
    } catch {
        showStatus("Server unavailable", "offline");
    }
    updateButtons();
}

await checkServerStatus();