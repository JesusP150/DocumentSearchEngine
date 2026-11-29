"use strict";
// Shared page state and small DOM helpers.
const getElement = (id) => document.getElementById(id);
let collectionStatus = null;
let isBusy = false;
let inspectedDocument = null;
let lastSearchRequest = null;

function createElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}
const showMessage = (text, type = "") => {
  getElement("notice").textContent = text;
  getElement("notice").className = type;
  getElement("notice").hidden = !text;
};
// Requests and busy/error messages.
async function requestJson(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok)
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "The request could not be completed. Check the input and try again.",
    );
  return data;
}
const postJson = (path, data) =>
  requestJson(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(data),
  });
async function runAction(label, action) {
  if (isBusy) return;
  isBusy = true;
  showMessage(label, "busy");
  document.querySelectorAll("button").forEach((b) => (b.disabled = true));
  try {
    const note = await action();
    showMessage(note || "");
  } catch (error) {
    showMessage(error.message || "Something went wrong. Please try again.", "error");
  } finally {
    isBusy = false;
    document.querySelectorAll("button").forEach((b) => (b.disabled = false));
  }
}
// Workspace tabs, index status and document library.
function showTab(name) {
  for (const view of ["search", "library", "evaluation"])
    getElement("view-" + view).hidden = view !== name;
  document.querySelectorAll("[data-tab]").forEach((button) => {
    const active = button.dataset.tab === name;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
}
async function refreshCollection() {
  collectionStatus = await requestJson("/api/status");
  if (collectionStatus.pipeline_version !== "docling-ocr-v2") {
    throw new Error("Restart the updated Python server to enable OCR.");
  }
  getElement("stat-documents").textContent = collectionStatus.documents.length;
  getElement("stat-pages").textContent = collectionStatus.pages;
  getElement("stat-passages").textContent = collectionStatus.passages;
  renderIndexStatus();
  updateDocumentFilter();
  renderLibrary();
}

function renderIndexStatus() {
  const state = getElement("index-state");
  const button = getElement("index");
  state.title = collectionStatus.model;
  if (collectionStatus.needs_reprocessing) {
    state.textContent = `${collectionStatus.needs_reprocessing} PDFs need OCR`;
    button.textContent = "Update documents with OCR";
    return;
  }
  if (collectionStatus.passages) {
    state.textContent = `${collectionStatus.indexed}/${collectionStatus.passages} indexed`;
  } else {
    state.textContent = "No documents indexed";
  }
  const ready =
    collectionStatus.passages > 0 &&
    collectionStatus.indexed === collectionStatus.passages;
  button.textContent = ready ? "Semantic search is ready ✓" : "Prepare semantic search";
}

function updateDocumentFilter() {
  const filter = getElement("document-filter");
  const selected = filter.value;
  filter.replaceChildren(new Option("All documents", ""));
  for (const documentInfo of collectionStatus.documents) {
    filter.add(new Option(documentInfo.name, documentInfo.id));
  }
  if (collectionStatus.documents.some((documentInfo) => documentInfo.id === selected)) {
    filter.value = selected;
  }
}

function renderLibrary() {
  const library = getElement("library");
  library.replaceChildren();
  if (!collectionStatus.documents.length) {
    library.append(createElement("p", "muted", "No documents."));
    return;
  }
  for (const documentInfo of collectionStatus.documents) {
    library.append(createDocumentCard(documentInfo));
  }
}

function createDocumentCard(documentInfo) {
  const card = createElement("article", "document-card");
  const info = createElement("div");
  const actions = createElement("div", "actions");
  const counts =
    `${documentInfo.pages} pages · ${documentInfo.passages} passages · ` +
    `${documentInfo.figures} images`;
  info.append(
    createElement("h3", "", documentInfo.name),
    createElement("p", "", counts),
  );
  if (documentInfo.warnings.length) {
    const count = documentInfo.warnings.length;
    info.append(
      createElement(
        "span",
        "badge",
        `${count} extraction notice${count === 1 ? "" : "s"}`,
      ),
    );
  }
  if (documentInfo.needs_reprocessing) {
    info.append(createElement("span", "badge", "OCR update needed"));
  }
  const inspect = createElement("button", "button secondary", "Inspect extraction ↗");
  inspect.onclick = () => openInspector(documentInfo.id, 1);
  const remove = createElement("button", "delete-button", "Remove");
  remove.onclick = () => removeDocument(documentInfo);
  actions.append(inspect, remove);
  card.append(info, actions);
  return card;
}

function removeDocument(documentInfo) {
  const prompt = `Remove “${documentInfo.name}” and its index from this local collection?`;
  if (!confirm(prompt)) return;
  runAction("Removing document…", async () => {
    await requestJson(`/api/documents/${documentInfo.id}`, {
      method: "DELETE",
    });
    lastSearchRequest = null;
    getElement("answer-area").hidden = true;
    getElement("results").replaceChildren(
      createElement("p", "muted", "Collection changed. Run your search again."),
    );
    await refreshCollection();
    return "Document removed.";
  });
}

// Upload files one at a time so each failure can be reported.
async function uploadDocuments(files) {
  if (!files.length) return;
  await runAction("Extracting PDFs and saving source passages…", async () => {
    const { added, updated, duplicates, failures } = await uploadFiles(files);
    getElement("files").value = "";
    await refreshCollection();
    if (failures.length) {
      const summary = `${added} imported · ${updated} updated · `;
      throw new Error(summary + `${duplicates} already present. ${failures.join(" ")}`);
    }
    showTab("library");
    let summary = `${added} imported`;
    if (updated) summary += ` · ${updated} updated with OCR`;
    if (duplicates) summary += ` · ${duplicates} already present`;
    return summary + ".";
  });
}

async function uploadFiles(files) {
  let added = 0;
  let updated = 0;
  let duplicates = 0;
  const failures = [];
  for (const file of files) {
    showMessage(
      `Processing ${file.name} with OCR… First use may download models.`,
      "busy",
    );
    const body = new FormData();
    body.append("file", file);
    try {
      const result = await requestJson("/api/documents", { method: "POST", body });
      if (result.duplicate) duplicates++;
      else if (result.reprocessed) updated++;
      else added++;
    } catch (error) {
      failures.push(`${file.name}: ${error.message}`);
    }
  }
  return { added, updated, duplicates, failures };
}

// Search result rendering and query submission.
function resultColumn(label, response, note) {
  const column = createElement("div");
  const header = createElement("div", "result-heading");
  header.append(createElement("span", "", label));
  if (response) {
    const summary = `${response.results.length} results · ${response.latency_ms.toFixed(1)} ms`;
    header.append(createElement("small", "", summary));
  }
  column.append(header);
  if (note) {
    column.append(createElement("p", "warning", note));
    return column;
  }
  if (!response.results.length)
    column.append(createElement("p", "muted", "No matches."));
  for (const hit of response.results) column.append(createResultCard(hit));
  return column;
}

function createResultCard(hit) {
  const card = createElement("article", "result-card");
  const top = createElement("div", "result-top");
  const bottom = createElement("div", "result-bottom");
  const source = createElement("button", "source-link", `${hit.document} ↗`);
  source.onclick = () => openInspector(hit.document_id, hit.page);
  top.append(source, createElement("span", "rank", `#${hit.rank}`));
  const score = createElement("span", "", `Score ${hit.score.toFixed(3)}`);
  score.title = "Ranking score, not a confidence percentage.";
  bottom.append(createElement("span", "", `Page ${hit.page} · ${hit.kind}`), score);
  card.append(top, createElement("p", "", hit.text), bottom);
  return card;
}

async function searchDocuments() {
  const query = getElement("query").value.trim();
  if (!query) return;
  await runAction("Searching…", async () => {
    if (collectionStatus.needs_reprocessing) {
      throw new Error("Select “Update documents with OCR” first.");
    }
    const method = getElement("method").value;
    const ready = semanticIndexReady();
    const request = {
      query,
      k: Number(getElement("top-k").value),
      document_id: getElement("document-filter").value || null,
    };
    const grid = await searchResultColumns(request, method, ready);
    getElement("results").replaceChildren(grid);
    let answerMethod = method;
    if (method === "compare") answerMethod = ready ? "semantic" : "bm25";
    lastSearchRequest = { ...request, method: answerMethod };
    getElement("answer-output").replaceChildren();
    getElement("answer-area").hidden =
      !collectionStatus.answer_model || (method === "semantic" && !ready);
    return "";
  });
}

function semanticIndexReady() {
  return (
    !collectionStatus.needs_reprocessing &&
    collectionStatus.passages > 0 &&
    collectionStatus.indexed === collectionStatus.passages
  );
}

async function searchResultColumns(request, method, ready) {
  const grid = createElement("div", method === "compare" ? "result-grid" : "");
  if (method === "compare" || method === "semantic") {
    if (ready) {
      const result = await postJson("/api/search", { ...request, method: "semantic" });
      grid.append(resultColumn("Semantic search", result));
    } else {
      const note = "Select “Prepare semantic search” to index your PDFs.";
      grid.append(resultColumn("Semantic search", null, note));
    }
  }
  if (method === "compare" || method === "bm25") {
    const result = await postJson("/api/search", { ...request, method: "bm25" });
    grid.append(resultColumn("Keyword search · BM25", result));
  }
  return grid;
}

// Original page preview alongside extracted passages and figures.
async function openInspector(id, page) {
  await runAction("Loading page…", async () => {
    inspectedDocument = await requestJson(`/api/documents/${id}`);
    getElement("inspector-title").textContent = inspectedDocument.name;
    getElement("inspect-page").replaceChildren();
    for (let n = 1; n <= inspectedDocument.pages; n++)
      getElement("inspect-page").add(new Option(String(n), String(n)));
    getElement("inspect-page").value = String(page);
    getElement("original-pdf").href = `/api/documents/${id}/pdf#page=${page}`;
    getElement("inspector-warnings").replaceChildren(
      ...inspectedDocument.warnings.map((w) => createElement("p", "warning", w)),
    );
    renderPage();
    if (!getElement("inspector").open) getElement("inspector").showModal();
    return "";
  });
}

function renderPage() {
  const page = Number(getElement("inspect-page").value);
  getElement("page-image").src =
    `/api/documents/${inspectedDocument.id}/pages/${page}.png`;
  getElement("page-image").alt = `${inspectedDocument.name}, page ${page}`;
  getElement("original-pdf").href =
    `/api/documents/${inspectedDocument.id}/pdf#page=${page}`;
  const passages = inspectedDocument.passages.filter((p) => p.page === page);
  getElement("passage-list").replaceChildren(
    ...passages.map((p) => {
      const box = createElement("div", "passage");
      box.append(
        createElement("span", "badge", p.kind),
        createElement("p", "", p.text),
        createElement("code", "", `ID: ${p.id}`),
      );
      return box;
    }),
  );
  if (!passages.length)
    getElement("passage-list").append(
      createElement("p", "warning", "No readable text found. Check the original page."),
    );
  const figures = inspectedDocument.figures.filter((f) => f.page === page);
  getElement("figure-list").replaceChildren(
    ...figures.map((f) => {
      const box = createElement("div", "passage"),
        image = createElement("img", "figure-preview");
      image.src = `/api/figures/${f.id}.png`;
      image.alt = f.caption;
      box.append(image, createElement("p", "", f.caption));
      return box;
    }),
  );
  if (!figures.length)
    getElement("figure-list").append(
      createElement("p", "micro", "No extracted images."),
    );
}
// Named actions keep the event bindings below easy to scan.
function loadDemoDocuments() {
  return runAction("Loading sample PDFs…", async () => {
    await postJson("/api/demo", {});
    await refreshCollection();
    return "Sample PDFs loaded.";
  });
}

function prepareSemanticIndex() {
  const label = collectionStatus.needs_reprocessing
    ? "Updating PDFs with OCR and rebuilding the index…"
    : "Indexing… The first run downloads the model.";
  return runAction(label, async () => {
    try {
      const result = await postJson("/api/index", {});
      lastSearchRequest = null;
      getElement("answer-area").hidden = true;
      getElement("results").replaceChildren(
        createElement("p", "muted", "Enter a search to see results."),
      );
      const updated = result.reprocessed
        ? ` · ${result.reprocessed} PDFs updated with OCR`
        : "";
      return `${result.total} passages indexed${updated}.`;
    } finally {
      await refreshCollection();
    }
  });
}

function draftSourceAnswer() {
  const label = `Drafting an answer using ${collectionStatus.answer_model}…`;
  return runAction(label, async () => {
    if (!lastSearchRequest) return "Run a search first.";
    const result = await postJson("/api/answer", lastSearchRequest);
    const answer = createElement("div", "answer-box", result.answer);
    const note = createElement("div", "micro", "Check answers against the sources.");
    getElement("answer-output").replaceChildren(answer, note);
    return "";
  });
}

function runSampleEvaluation() {
  return runAction(
    "Indexing the sample collection and measuring retrieval…",
    async () => {
      const report = await postJson("/api/evaluate-demo", {});
      renderEvaluation(report);
      await refreshCollection();
      return "Sample evaluation complete.";
    },
  );
}

function renderEvaluation(report) {
  const table = createElement("table", "metric-table");
  const headings = [
    "Method",
    `Recall@${report.k}`,
    `MRR@${report.k}`,
    "Median latency",
  ];
  const header = createElement("tr");
  for (const heading of headings) header.append(createElement("th", "", heading));
  const head = createElement("thead");
  head.append(header);
  table.append(head);

  const body = createElement("tbody");
  for (const [method, metrics] of Object.entries(report.methods)) {
    const row = createElement("tr");
    const values = [
      method,
      metrics.recall.toFixed(3),
      metrics.mrr.toFixed(3),
      `${metrics.median_latency_ms.toFixed(1)} ms`,
    ];
    for (const value of values) row.append(createElement("td", "", value));
    body.append(row);
  }
  table.append(body);
  const summary =
    `Sample data · ${report.query_count} questions · ` +
    `${report.passage_count} passages · ${report.repeats} repeats`;
  const download = createElement(
    "button",
    "button secondary",
    "Download experiment JSON ↓",
  );
  download.onclick = () => downloadReport(report);
  getElement("evaluation-results").replaceChildren(
    table,
    createElement("p", "micro", summary),
    download,
  );
}

function downloadReport(report) {
  const json = JSON.stringify(report, null, 2);
  const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  const link = createElement("a");
  link.href = url;
  link.download = "sample-evaluation.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function connectControls() {
  getElement("files").addEventListener("change", (event) => {
    uploadDocuments(Array.from(event.target.files));
  });
  for (const eventName of ["dragover", "dragenter"]) {
    getElement("dropzone").addEventListener(eventName, (event) => {
      event.preventDefault();
      getElement("dropzone").classList.add("dragging");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    getElement("dropzone").addEventListener(eventName, (event) => {
      event.preventDefault();
      getElement("dropzone").classList.remove("dragging");
      if (eventName === "drop") uploadDocuments(Array.from(event.dataTransfer.files));
    });
  }
  document.querySelectorAll("[data-tab]").forEach((button) => {
    button.onclick = () => showTab(button.dataset.tab);
  });
  getElement("search-form").onsubmit = (event) => {
    event.preventDefault();
    searchDocuments();
  };
  getElement("demo").onclick = loadDemoDocuments;
  getElement("index").onclick = prepareSemanticIndex;
  getElement("answer-button").onclick = draftSourceAnswer;
  getElement("evaluate-demo").onclick = runSampleEvaluation;
  getElement("close-inspector").onclick = () => getElement("inspector").close();
  getElement("inspect-page").onchange = renderPage;
}

connectControls();
refreshCollection().catch((error) => showMessage(error.message, "error"));
