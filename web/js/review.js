// Review tab: index browsing, search, in-place record editing.

import { els, escapeHtml, formatBrowserTimestamp, formatRelativeTimestamp, highlightMatchesHtml, indexChildCountLabel, indexNodeLabel, indexPageRange, indexParentRow, indexReliabilityLabel, indexRowContent, indexRowsForParent, indexScoreLabel, isAbortError, markIndexDirty, mediaUrlWithToken, numericSetting, patchTableRows, requestJson, setStatus, showToast, stableJsonHash, state, toastError, sourceGroupTitle } from "./core.js";
import { appendAssetPreviewGrid } from "./chat.js";
import { categoryBadgeHtml } from "./categories.js";
import { openPdfPreview, statusBadgeHtml } from "./library.js";
import { syncHashFromState } from "./shell.js";

const INDEX_STREAM_BATCH_SIZE = 250;

const INDEX_CHILD_BATCH_SIZE = 100;

// Vector-search results are returned whole; they are paged client-side.
const VECTOR_RESULTS_PAGE_SIZE = 20;

// Documents-mode records expand in batches (the server caps one response at
// 500 rows); "Load more" appends the next batch.
const DOC_RECORDS_BATCH_SIZE = 500;

function setReviewLoading(loading) {
  const table = document.getElementById("indexTable");
  if (table) {
    table.classList.toggle("table-loading", loading);
  }
  if (els.searchButton) {
    els.searchButton.disabled = loading;
  }
}


function startIndexLoad() {
  if (state.indexAbortController) {
    state.indexAbortController.abort();
  }
  const abortController = new AbortController();
  state.indexAbortController = abortController;
  state.indexLoadToken += 1;
  return { abortController, token: state.indexLoadToken };
}


function isActiveIndexLoad(load) {
  return (
    state.indexLoadToken === load.token &&
    state.indexAbortController === load.abortController &&
    !load.abortController.signal.aborted
  );
}


function finishIndexLoad(load) {
  if (state.indexAbortController === load.abortController) {
    state.indexAbortController = null;
  }
}


function abortIndexLoad() {
  if (state.indexAbortController) {
    state.indexAbortController.abort();
    state.indexAbortController = null;
  }
}


function handleIndexLoadError(load, error) {
  // Shared by loadIndex / loadAllIndexSummaries / runIndexVectorSearch:
  // stale or aborted loads stay silent, fresh failures clear the table and
  // surface the message in the review status line.
  if (isAbortError(error) || !isActiveIndexLoad(load)) {
    return;
  }
  els.indexBody.innerHTML = "";
  els.pageLabel.textContent = "";
  setStatus(els.indexStatus, error.message, true);
}


async function loadIndex() {
  const load = startIndexLoad();
  state.indexMode = "standard";
  if (state.indexPageSize === "all") {
    return loadAllIndexSummaries(load);
  }
  state.limit = Number(state.indexPageSize) || 20;
  const params = new URLSearchParams({
    offset: String(state.offset),
    limit: String(state.limit),
    search: state.search,
    category: state.indexCategory || "general",
  });
  const url = `/api/index/summaries?${params}`;
  setReviewLoading(true);
  try {
    const data = await requestJson(url, {
      signal: load.abortController.signal,
    });
    if (!isActiveIndexLoad(load)) {
      return;
    }
    state.indexLoaded = true;
    state.indexDirty = false;
    if (data.notModified && state.indexRenderedUrl === url) {
      return;
    }
    state.total = data.total || 0;
    renderIndexRows(data.rows || []);
    state.indexRenderedUrl = url;
    syncHashFromState(false);
    const start = state.total ? state.offset + 1 : 0;
    const end = Math.min(state.offset + state.limit, state.total);
    els.pageLabel.textContent = `${start}-${end} of ${state.total} summaries`;
    els.prevPageButton.disabled = state.offset <= 0;
    els.nextPageButton.disabled = state.offset + state.limit >= state.total;
    if (data.degraded) {
      setStatus(
        els.indexStatus,
        `Large index — showing a flat list. ${data.degraded_reason || ""}`,
        true,
      );
    } else {
      setStatus(els.indexStatus, `Embedding model: ${data.embedding_model || "unknown"}`);
    }
  } catch (error) {
    handleIndexLoadError(load, error);
  } finally {
    finishIndexLoad(load);
    setReviewLoading(false);
  }
}


async function loadAllIndexSummaries(load) {
  const params = new URLSearchParams({
    offset: "0",
    limit: "0",
    search: state.search,
    category: state.indexCategory || "general",
  });
  const url = `/api/index/summaries?${params}`;

  els.indexBody.innerHTML = "";
  els.pageLabel.textContent = "Loading summaries...";
  els.prevPageButton.disabled = true;
  els.nextPageButton.disabled = true;
  setStatus(els.indexStatus, "Loading summary chunks...");

  try {
    const data = await requestJson(url, {
      signal: load.abortController.signal,
    });
    if (!isActiveIndexLoad(load)) {
      return;
    }
    state.indexLoaded = true;
    state.indexDirty = false;
    if (data.notModified && state.indexRenderedUrl === url) {
      return;
    }
    const rows = data.rows || [];
    state.total = data.total || rows.length;
    renderIndexRows(rows);
    state.indexRenderedUrl = url;
    els.pageLabel.textContent = `All ${rows.length} of ${state.total} summaries`;
    els.prevPageButton.disabled = true;
    els.nextPageButton.disabled = true;
    setStatus(els.indexStatus, `Embedding model: ${data.embedding_model || "unknown"}`);
  } catch (error) {
    handleIndexLoadError(load, error);
  } finally {
    finishIndexLoad(load);
  }
}


function createIndexRow(item, options = {}) {
  const row = document.createElement("tr");
  row.dataset.recordId = item.id;
  row.dataset.nodeType = item.node_type || "chunk";
  row.classList.add("index-node-row");
  const level = Number(options.level ?? item.node_level ?? 0);
  row.style.setProperty("--index-level", String(Math.max(0, level)));
  if ((item.node_type || "") === "document_summary" || (item.node_type || "") === "section_summary") {
    row.classList.add("index-summary-row");
  } else {
    row.classList.add("index-detail-row");
  }
  if (options.parentId) {
    row.dataset.parentId = options.parentId;
  }

  const download = item.source_hash
    ? `<br /><a class="download-link" href="${escapeHtml(mediaUrlWithToken(`/api/pdfs/${encodeURIComponent(item.source_hash)}/download`))}">Download PDF</a>`
    : "";
  const hasChildren = Number(item.child_count || 0) > 0;
  const toggle = hasChildren && options.allowToggle
    ? `<button type="button" class="tree-toggle" data-action="toggle-children" aria-expanded="false" title="Show details" aria-label="Show details">+</button>`
    : `<span class="tree-spacer"></span>`;
  const sourceName = item.source_pdf_name || item.file_path || item.title || item.id;
  const pageRange = indexPageRange(item);
  const childCount = indexChildCountLabel(item);
  const editedLabel = item.edited ? "Edited" : "";
  const meta = [indexNodeLabel(item), editedLabel, indexScoreLabel(item), indexReliabilityLabel(item), pageRange, childCount]
    .filter(Boolean)
    .join(" | ");
  row.innerHTML = `
      <td class="source-cell">
        <div class="index-source-node">
          ${toggle}
          <div>
            <strong>${escapeHtml(item.title || item.id)}</strong><br />
            <span class="index-node-meta">${escapeHtml(meta)}</span><br />
            ${escapeHtml(sourceName)}<br />
            <span class="index-record-id">${escapeHtml(item.id)}</span>
            ${download}
          </div>
        </div>
      </td>
      <td class="index-content-cell">
        <div class="index-content-text"></div>
        <div class="index-inline-editor">
          <textarea class="inline-edit-textarea" spellcheck="false" aria-label="Edit record content"></textarea>
          <div class="inline-edit-preview rendered" hidden></div>
          <div class="inline-edit-actions">
            <button type="button" data-action="preview-toggle" title="Render the Markdown to check formatting">Preview</button>
            <span class="inline-edit-status status"></span>
            <button type="button" data-action="cancel-edit">Cancel</button>
            <button type="button" data-action="save-edit">Save</button>
          </div>
        </div>
      </td>
      <td>
        <div class="row-actions">
          <button type="button" data-action="edit" title="Edit this record in place">Edit</button>
        </div>
      </td>
    `;
  const contentCell = row.querySelector(".index-content-text");
  contentCell.textContent = item.content || "";
  indexRowContent.set(row, item.content || "");
  appendAssetPreviewGrid(row.querySelector(".index-content-cell"), item.assets, {
    className: "source-assets index-assets",
    itemClassName: "index-asset",
    fallbackAlt: "Extracted source image",
  });
  return row;
}

// Row -> original content, so in-place editing can restore and diff against
// the last published text without pulling it back through the DOM.

function beginInlineEdit(row) {
  if (row.dataset.editing === "true") {
    return;
  }
  row.dataset.editing = "true";
  row.classList.add("index-row-editing");
  const textarea = row.querySelector(".inline-edit-textarea");
  textarea.value = indexRowContent.get(row) || "";
  const preview = row.querySelector(".inline-edit-preview");
  preview.hidden = true;
  preview.innerHTML = "";
  row.querySelector("[data-action='preview-toggle']").textContent = "Preview";
  textarea.focus();
}


function endInlineEdit(row) {
  delete row.dataset.editing;
  row.classList.remove("index-row-editing");
}


function toggleInlineEditPreview(row) {
  const textarea = row.querySelector(".inline-edit-textarea");
  const preview = row.querySelector(".inline-edit-preview");
  const button = row.querySelector("[data-action='preview-toggle']");
  if (!preview.hidden) {
    preview.hidden = true;
    textarea.hidden = false;
    button.textContent = "Preview";
    return;
  }
  button.disabled = true;
  requestJson("/api/render", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: textarea.value }),
  })
    .then((data) => {
      preview.innerHTML = data.html || "";
    })
    .catch(() => {
      preview.textContent = textarea.value;
    })
    .finally(() => {
      preview.hidden = false;
      textarea.hidden = true;
      button.textContent = "Edit text";
      button.disabled = false;
    });
}


async function saveInlineEdit(row) {
  const recordId = row.dataset.recordId || "";
  const content = row.querySelector(".inline-edit-textarea").value;
  const saveButton = row.querySelector("[data-action='save-edit']");
  const status = row.querySelector(".inline-edit-status");
  saveButton.disabled = true;
  try {
    await requestJson("/api/index/update", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ record_id: recordId, content }),
    });
    indexRowContent.set(row, content);
    row.querySelector(".index-content-text").textContent = content;
    showToast(`Saved record ${recordId}.`, { kind: "success" });
    endInlineEdit(row);
    markIndexDirty();
  } catch (error) {
    toastError(error);
    if (status) {
      setStatus(status, error.message, true);
    }
  } finally {
    saveButton.disabled = false;
  }
}


function createIndexLoadMoreRow(parentId, nextOffset, total) {
  const row = document.createElement("tr");
  row.className = "index-load-more-row";
  row.dataset.parentId = parentId;
  const remaining = Math.max(0, total - nextOffset);
  row.innerHTML = `
    <td colspan="3">
      <button type="button" data-action="load-more-children" data-next-offset="${nextOffset}">
        Load ${Math.min(INDEX_CHILD_BATCH_SIZE, remaining)} more detail rows
      </button>
    </td>
  `;
  return row;
}


function createIndexEmptyChildRow(parentId) {
  const row = document.createElement("tr");
  row.className = "index-empty-child-row";
  row.dataset.parentId = parentId;
  row.innerHTML = `<td colspan="3">No matching detail rows.</td>`;
  return row;
}


function renderIndexRows(rows) {
  const existingTopRows = new Map();
  const existingChildRows = new Map();
  Array.from(els.indexBody.children).forEach((row) => {
    const parentId = row.dataset.parentId;
    if (parentId) {
      const group = existingChildRows.get(parentId) || [];
      group.push(row);
      existingChildRows.set(parentId, group);
      return;
    }
    const recordId = row.dataset.recordId;
    if (recordId) {
      existingTopRows.set(recordId, row);
    }
  });

  const fragment = document.createDocumentFragment();
  rows.forEach((item) => {
    const recordId = String(item.id || "");
    const renderKey = stableJsonHash(item);
    let row = existingTopRows.get(recordId);
    let rowReused = Boolean(row && row.dataset.renderKey === renderKey);
    if (!row || row.dataset.renderKey !== renderKey) {
      row = createIndexRow(item, { allowToggle: true });
      row.dataset.renderKey = renderKey;
      rowReused = false;
    }
    row.dataset.patchKey = `index:${recordId}`;
    fragment.appendChild(row);

    const childRows = rowReused ? existingChildRows.get(recordId) || [] : [];
    if (childRows.length) {
      const firstVisible = !childRows[0].hidden;
      const toggle = row.querySelector("[data-action='toggle-children']");
      if (toggle) {
        setIndexToggle(toggle, firstVisible);
      }
      for (const childRow of childRows) {
        fragment.appendChild(childRow);
      }
    }
  });
  els.indexBody.replaceChildren(fragment);
}


function renderVectorIndexRows(rows) {
  patchTableRows(els.indexBody, rows, {
    keyFor(item) {
      return `vector:${String(item.id || "")}`;
    },
    createRow(item) {
      const row = createIndexRow(item, { allowToggle: false });
      row.classList.add("index-vector-result-row");
      return row;
    },
  });
}


let vectorResults = [];
let vectorResultPage = 0;

function updateVectorPager() {
  const total = vectorResults.length;
  const start = total ? vectorResultPage * VECTOR_RESULTS_PAGE_SIZE + 1 : 0;
  const end = Math.min((vectorResultPage + 1) * VECTOR_RESULTS_PAGE_SIZE, total);
  els.pageLabel.textContent = `${start}-${end} of ${total} vector result${total === 1 ? "" : "s"}`;
  els.prevPageButton.disabled = vectorResultPage <= 0;
  els.nextPageButton.disabled = (vectorResultPage + 1) * VECTOR_RESULTS_PAGE_SIZE >= total;
}


function renderVectorResultPage() {
  const start = vectorResultPage * VECTOR_RESULTS_PAGE_SIZE;
  renderVectorIndexRows(vectorResults.slice(start, start + VECTOR_RESULTS_PAGE_SIZE));
  updateVectorPager();
}


async function runIndexVectorSearch() {
  const query = els.vectorSearchInput.value.trim();
  if (!query) {
    setStatus(els.indexStatus, "Enter a vector search query.", true);
    return;
  }

  const relevanceFloor = numericSetting(els.vectorRelevanceFloorInput, 0.7, 0);
  state.indexMode = "vector";
  state.vectorSearch = query;
  state.vectorRelevanceFloor = relevanceFloor;
  const load = startIndexLoad();
  els.vectorSearchButton.disabled = true;
  els.prevPageButton.disabled = true;
  els.nextPageButton.disabled = true;
  els.pageLabel.textContent = "Vector search running...";
  setStatus(els.indexStatus, "Vector search is querying embeddings and may take longer.");

  try {
    const data = await requestJson("/api/index/vector-search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: load.abortController.signal,
      body: JSON.stringify({
        query,
        relevance_floor: relevanceFloor,
        category: state.indexCategory || "general",
      }),
    });
    if (!isActiveIndexLoad(load)) {
      return;
    }
    vectorResults = data.rows || [];
    vectorResultPage = 0;
    state.total = data.total || vectorResults.length;
    renderVectorResultPage();
    syncHashFromState(false);
    setStatus(
      els.indexStatus,
      `Vector search complete. Relevance floor: ${Number(data.relevance_floor || relevanceFloor).toFixed(2)}`
    );
  } catch (error) {
    handleIndexLoadError(load, error);
  } finally {
    els.vectorSearchButton.disabled = false;
    finishIndexLoad(load);
  }
}


function removeIndexLoadMoreRows(parentId) {
  for (const row of indexRowsForParent(parentId)) {
    if (row.classList.contains("index-load-more-row")) {
      row.remove();
    }
  }
}


function setIndexChildrenVisible(parentId, visible) {
  for (const row of indexRowsForParent(parentId)) {
    row.hidden = !visible;
  }
}


function setIndexToggle(button, expanded) {
  button.textContent = expanded ? "-" : "+";
  button.setAttribute("aria-expanded", expanded ? "true" : "false");
  button.title = expanded ? "Hide details" : "Show details";
  button.setAttribute("aria-label", button.title);
}


function insertIndexRowsAfter(anchor, rows) {
  const fragment = document.createDocumentFragment();
  for (const row of rows) {
    fragment.appendChild(row);
  }
  anchor.after(fragment);
}


// One in-flight children fetch at a time; collapsing a parent (or starting
// another expansion) cancels the pending request instead of letting it land.
let childrenAbort = null;

async function loadIndexChildren(parentRow, offset = 0, toggleButton = null) {
  const parentId = parentRow.dataset.recordId;
  const params = new URLSearchParams({
    parent_id: parentId,
    offset: String(offset),
    limit: String(INDEX_CHILD_BATCH_SIZE),
    search: state.search,
    category: state.indexCategory || "general",
  });
  const existingRows = indexRowsForParent(parentId).filter(
    (row) => !row.classList.contains("index-load-more-row")
  );
  const anchor = existingRows.length ? existingRows[existingRows.length - 1] : parentRow;
  removeIndexLoadMoreRows(parentId);

  if (childrenAbort) {
    childrenAbort.abort();
  }
  const controller = new AbortController();
  childrenAbort = controller;
  try {
    const data = await requestJson(`/api/index/children?${params}`, {
      signal: controller.signal,
    });
    const rows = data.rows || [];
    const nodes = rows.map((item) =>
      createIndexRow(item, {
        level: item.node_level || 1,
        parentId,
        allowToggle: false,
      })
    );
    if (!rows.length && offset === 0) {
      nodes.push(createIndexEmptyChildRow(parentId));
    }

    const nextOffset = Number(data.offset || 0) + rows.length;
    if (nextOffset < Number(data.total || 0)) {
      nodes.push(createIndexLoadMoreRow(parentId, nextOffset, Number(data.total || 0)));
    }
    insertIndexRowsAfter(anchor, nodes);
    // The user may have collapsed the parent while the fetch was in flight;
    // respect its current state instead of forcing the rows visible.
    const collapsedWhileLoading = toggleButton && toggleButton.getAttribute("aria-expanded") === "false";
    if (collapsedWhileLoading) {
      setIndexChildrenVisible(parentId, false);
    }
    if (toggleButton && !collapsedWhileLoading) {
      setIndexToggle(toggleButton, true);
    }
  } finally {
    if (childrenAbort === controller) {
      childrenAbort = null;
    }
  }
}


async function toggleIndexChildren(parentRow, button) {
  const parentId = parentRow.dataset.recordId;
  const expanded = button.getAttribute("aria-expanded") === "true";
  if (expanded) {
    if (childrenAbort) {
      childrenAbort.abort();
    }
    setIndexChildrenVisible(parentId, false);
    setIndexToggle(button, false);
    return;
  }

  const existingRows = indexRowsForParent(parentId);
  if (existingRows.length) {
    setIndexChildrenVisible(parentId, true);
    setIndexToggle(button, true);
    return;
  }

  button.disabled = true;
  // Mark expanded before the fetch: a collapse clicked mid-load flips this
  // back to "false", which loadIndexChildren respects when the rows arrive.
  setIndexToggle(button, true);
  try {
    await loadIndexChildren(parentRow, 0, button);
  } catch (error) {
    if (!isAbortError(error)) {
      setIndexToggle(button, false);
      setStatus(els.indexStatus, error.message, true);
    }
  } finally {
    button.disabled = false;
  }
}


async function loadMoreIndexChildren(button) {
  const row = button.closest("tr");
  const parentId = row.dataset.parentId;
  const parentRow = indexParentRow(parentId);
  if (!parentRow) {
    return;
  }
  button.disabled = true;
  try {
    await loadIndexChildren(parentRow, Number(button.dataset.nextOffset || 0));
  } catch (error) {
    if (!isAbortError(error)) {
      setStatus(els.indexStatus, error.message, true);
    }
  } finally {
    button.disabled = false;
  }
}


async function handleIndexAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) {
    return;
  }

  const row = button.closest("tr");
  const action = button.dataset.action;
  if (action === "toggle-children") {
    await toggleIndexChildren(row, button);
    return;
  }
  if (action === "load-more-children") {
    await loadMoreIndexChildren(button);
    return;
  }
  if (action === "edit") {
    beginInlineEdit(row);
    return;
  }
  if (action === "cancel-edit") {
    endInlineEdit(row);
    return;
  }
  if (action === "preview-toggle") {
    toggleInlineEditPreview(row);
    return;
  }
  if (action === "save-edit") {
    await saveInlineEdit(row);
    return;
  }
}

export {
  INDEX_CHILD_BATCH_SIZE,
  INDEX_STREAM_BATCH_SIZE,
  abortIndexLoad,
  beginInlineEdit,
  createIndexEmptyChildRow,
  createIndexLoadMoreRow,
  createIndexRow,
  endInlineEdit,
  finishIndexLoad,
  handleIndexAction,
  insertIndexRowsAfter,
  isActiveIndexLoad,
  loadAllIndexSummaries,
  loadIndex,
  loadIndexChildren,
  loadMoreIndexChildren,
  removeIndexLoadMoreRows,
  renderIndexRows,
  renderVectorIndexRows,
  runIndexVectorSearch,
  saveInlineEdit,
  setIndexChildrenVisible,
  setIndexToggle,
  startIndexLoad,
  toggleIndexChildren,
  toggleInlineEditPreview,
};

// -- document-first browsing --------------------------------------------------
// At corpus scale the flat chunk list is unwieldy. Documents mode lists one
// row per source document (from /api/pdfs, which already carries chunk
// counts) with real pagination; expanding fetches that document's records in
// batches and renders them with the same inline editor as chunk mode. The
// search toolbar stays visible in both modes: in Documents mode it searches
// filenames/hashes instead of chunk content.

export function reviewViewMode() {
  return state.reviewViewMode || "chunks";
}

function docsElements() {
  return {
    body: document.getElementById("docsBody"),
    label: document.getElementById("docsPageLabel"),
    prev: els.prevDocsPageButton,
    next: els.nextDocsPageButton,
  };
}

function setDocsBusy(busy) {
  if (els.docsTable) {
    els.docsTable.classList.toggle("table-loading", busy);
  }
  for (const control of [els.prevDocsPageButton, els.nextDocsPageButton, els.docsPageSizeSelect]) {
    if (control) {
      control.disabled = busy;
    }
  }
}

export function setReviewViewMode(mode) {
  state.reviewViewMode = mode === "documents" ? "documents" : "chunks";
  document.getElementById("reviewViewChunks").classList.toggle("active", state.reviewViewMode === "chunks");
  document.getElementById("reviewViewDocuments").classList.toggle("active", state.reviewViewMode === "documents");
  // The search toolbar serves both modes (chunk content vs document names);
  // only the vector-search diagnostics are chunks-only. The category picker
  // selects an INDEX, so it is hidden in Documents mode: that list spans all
  // categories and each document's records resolve their own category index.
  document.getElementById("reviewVectorToolbar").hidden = state.reviewViewMode !== "chunks";
  const categoryLabel = document.getElementById("indexCategoryLabel");
  if (categoryLabel) {
    categoryLabel.hidden = state.reviewViewMode !== "chunks";
  }
  document.getElementById("docsTable").hidden = state.reviewViewMode !== "documents";
  document.getElementById("indexTable").hidden = state.reviewViewMode !== "chunks";
  document.getElementById("indexStatus").hidden = state.reviewViewMode !== "chunks";
  const docsPager = document.getElementById("docsPager");
  if (docsPager) {
    docsPager.hidden = state.reviewViewMode !== "documents";
  }
  if (els.searchInput) {
    els.searchInput.placeholder = state.reviewViewMode === "documents"
      ? "Search documents by name or hash"
      : "Search indexed content";
  }
  // One shared search box serves both views: switching modes re-runs the
  // query that is currently in the box against the new target (chunk content
  // vs document names), so neither view ever shows another mode's stale hits.
  if (state.reviewViewMode === "documents") {
    abortIndexLoad();
    state.docsSearch = els.searchInput ? els.searchInput.value.trim() : "";
    state.docsOffset = 0;
    refreshDocumentList({ force: true });
  } else {
    state.search = els.searchInput ? els.searchInput.value.trim() : "";
    state.offset = 0;
    loadIndex();
  }
}

// Toolbar dispatch: the shared search box / pager / rows-select behave
// differently per view, so app.js handlers call these instead of loadIndex.

export function applyReviewSearch() {
  const query = els.searchInput ? els.searchInput.value.trim() : "";
  if (reviewViewMode() === "documents") {
    state.docsSearch = query;
    state.docsOffset = 0;
    refreshDocumentList({ force: true });
    return;
  }
  state.search = query;
  state.offset = 0;
  loadIndex();
}

export function shiftReviewPage(delta) {
  if (reviewViewMode() === "documents") {
    const next = state.docsOffset + delta * state.docsLimit;
    if (next < 0 || (state.docsLimit > 0 && delta > 0 && next >= state.docsTotal)) {
      return;
    }
    state.docsOffset = Math.max(0, next);
    refreshDocumentList({ force: true });
    return;
  }
  if (state.indexMode === "vector") {
    const maxPage = Math.max(0, Math.ceil(vectorResults.length / VECTOR_RESULTS_PAGE_SIZE) - 1);
    vectorResultPage = Math.min(maxPage, Math.max(0, vectorResultPage + delta));
    renderVectorResultPage();
    return;
  }
  const next = state.offset + delta * state.limit;
  if (next < 0 || (state.limit > 0 && delta > 0 && next >= state.total)) {
    return;
  }
  state.offset = Math.max(0, next);
  loadIndex();
}

export function setReviewPageSize(value) {
  if (reviewViewMode() === "documents") {
    state.docsPageSize = value;
    state.docsOffset = 0;
    refreshDocumentList({ force: true });
    return;
  }
  state.indexPageSize = value;
  state.offset = 0;
  loadIndex();
}

export function setReviewCategory(value) {
  state.indexCategory = value || "general";
  state.offset = 0;
  state.docsOffset = 0;
  if (reviewViewMode() === "documents") {
    refreshDocumentList({ force: true });
  } else {
    loadIndex();
  }
}

// Chat/preview cross-links land here: switch to Documents mode pre-filtered
// to one source hash and expand its record list.
export async function openReviewForDocument(sourceHash) {
  const hash = String(sourceHash || "").trim();
  if (!hash) {
    return;
  }
  state.docsSearch = hash;
  state.docsOffset = 0;
  if (els.searchInput) {
    els.searchInput.value = hash;
  }
  if (reviewViewMode() !== "documents") {
    // Triggers the (unawaited) refresh; expandDocumentRow polls for the row.
    setReviewViewMode("documents");
  }
  await expandDocumentRow(hash);
}

async function expandDocumentRow(sourceHash) {
  const body = document.getElementById("docsBody");
  if (!body) {
    return;
  }
  for (let attempt = 0; attempt < 30; attempt += 1) {
    const row = body.querySelector(`tr.doc-row[data-source-hash="${CSS.escape(sourceHash)}"]`);
    if (row) {
      const toggle = row.querySelector('[data-action="toggle-doc"]');
      if (toggle && toggle.getAttribute("aria-expanded") !== "true") {
        await toggleDocumentRecords(row, toggle);
      }
      row.scrollIntoView({ block: "center" });
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
}

let documentsAbort = null;
// Monotonic load token: a superseded load (rapid chunks<->documents toggles)
// must not render its older response over the newer one.
let documentsLoadToken = 0;

export async function refreshDocumentList(options = {}) {
  const { body } = docsElements();
  if (!body) {
    return;
  }
  if (!options.force && body.children.length) {
    return;
  }
  if (documentsAbort) {
    documentsAbort.abort();
  }
  documentsAbort = new AbortController();
  const load = { controller: documentsAbort, token: ++documentsLoadToken };
  const isAll = state.docsPageSize === "all";
  state.docsLimit = isAll ? 0 : (Number(state.docsPageSize) || 25);
  body.innerHTML = '<tr><td colspan="5" class="library-empty-cell">Loading documents…</td></tr>';
  setDocsBusy(true);
  try {
    const params = new URLSearchParams({
      offset: String(state.docsOffset),
      limit: String(state.docsLimit),
      search: state.docsSearch || "",
      // Documents mode lists the whole library; each document's records
      // resolve their own category index on expansion.
      category: "all",
      sort: "filename",
    });
    const data = await requestJson(`/api/pdfs?${params}`, {
      signal: documentsAbort.signal,
    });
    if (documentsLoadToken !== load.token || documentsAbort !== load.controller) {
      return; // superseded by a newer load
    }
    const total = Number(data.total || 0);
    if (!isAll && state.docsOffset >= total && state.docsOffset > 0) {
      state.docsOffset = Math.max(0, Math.floor((total - 1) / state.docsLimit) * state.docsLimit);
      return refreshDocumentList({ force: true });
    }
    renderDocumentList(data.pdfs || [], total);
    syncHashFromState(false);
  } catch (error) {
    if (!isAbortError(error)) {
      if (documentsLoadToken !== load.token || documentsAbort !== load.controller) {
        return;
      }
      body.innerHTML = `<tr><td colspan="5" class="library-empty-cell">${escapeHtml(error.message)}</td></tr>`;
    }
  } finally {
    if (documentsLoadToken === load.token) {
      setDocsBusy(false);
    }
  }
}

function renderDocumentList(docs, total) {
  const { body, label, prev, next } = docsElements();
  body.innerHTML = "";
  const isAll = state.docsPageSize === "all";
  const start = total ? state.docsOffset + 1 : 0;
  const end = Math.min(state.docsOffset + (isAll ? total : state.docsLimit), total);
  if (label) {
    label.textContent = isAll
      ? `All ${docs.length} of ${total.toLocaleString()} documents`
      : `${start}-${end} of ${total.toLocaleString()} documents`;
  }
  if (prev) {
    prev.disabled = state.docsOffset <= 0;
  }
  if (next) {
    next.disabled = !isAll && state.docsOffset + state.docsLimit >= total;
  }
  if (!docs.length) {
    body.innerHTML = `<tr><td colspan="5" class="library-empty-cell">${
      state.docsSearch
        ? `No documents match “${escapeHtml(state.docsSearch)}”.`
        : "No documents yet — ingest some sources first."
    }</td></tr>`;
    return;
  }
  for (const doc of docs) {
    const row = document.createElement("tr");
    row.className = "doc-row";
    row.dataset.sourceHash = doc.hash || "";
    // Remember the document's category: document_records resolves an empty
    // category to the General index, which would show "No index records" for
    // every document living in a split-database category.
    row.dataset.docCategory = String(doc.category || "general");
    const chunks = Number(doc.quality?.chunk_count || 0);
    const group = String(doc.trust?.source_group || "ungrouped");
    const category = String(doc.category || "general");
    const sourceHash = escapeHtml(doc.hash || "");
    row.innerHTML = `
      <td class="doc-expand-cell">
        <button type="button" class="tree-toggle" data-action="toggle-doc" aria-expanded="false" title="Show this document's indexed records">+</button>
      </td>
      <td class="doc-title-cell">
        <strong>${highlightMatchesHtml(doc.filename || doc.hash, state.docsSearch)}</strong>
        <span class="index-node-meta">${escapeHtml(chunks ? chunks + " chunks" : "")}</span>
        <div class="doc-row-actions">
          <button type="button" data-doc-action="preview" data-doc-hash="${sourceHash}" data-has-pdf="${doc.can_download ? "1" : "0"}"${doc.can_download || doc.markdown_available ? "" : " disabled"}>Preview</button>
          <button type="button" data-doc-action="ask" data-doc-name="${escapeHtml(doc.filename || "")}" title="Start a question about this document in the Ask tab">Ask…</button>
          <button type="button" data-doc-action="open-library" data-doc-hash="${sourceHash}" title="Open the Library tab filtered to this document">Library…</button>
        </div>
      </td>
      <td>${statusBadgeHtml(doc.status)}</td>
      <td>
        <span class="source-group-badge group-${escapeHtml(group)}">${escapeHtml(sourceGroupTitle(group))}</span>
        ${categoryBadgeHtml(category, { interactive: false })}
      </td>
      <td><span class="pdf-updated" title="${escapeHtml(formatBrowserTimestamp(doc.updated_at))}">${escapeHtml(formatRelativeTimestamp(doc.updated_at) || "—")}</span></td>
    `;
    body.appendChild(row);
  }
}

async function toggleDocumentRecords(row, button, offset = 0) {
  const sourceHash = row.dataset.sourceHash || "";
  if (!sourceHash) {
    return;
  }
  if (offset === 0) {
    const existing = row.nextElementSibling;
    if (existing && existing.classList.contains("doc-records-row")) {
      existing.remove();
      button.textContent = "+";
      button.setAttribute("aria-expanded", "false");
      return;
    }
  }
  button.textContent = "−";
  button.setAttribute("aria-expanded", "true");
  let recordsRow = offset === 0 ? null : findDocRecordsRow(row);
  if (!recordsRow) {
    recordsRow = document.createElement("tr");
    recordsRow.className = "doc-records-row";
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.innerHTML = '<p class="hint" style="margin:6px 12px">Loading records…</p>';
    recordsRow.appendChild(cell);
    row.after(recordsRow);
  }
  const cell = recordsRow.querySelector("td");
  const category = encodeURIComponent(row.dataset.docCategory || "general");
  try {
    const data = await requestJson(
      `/api/index/document_records?source_hash=${encodeURIComponent(sourceHash)}` +
        `&category=${category}` +
        `&offset=${offset}` +
        `&limit=${DOC_RECORDS_BATCH_SIZE}`,
    );
    if (offset === 0) {
      cell.innerHTML = "";
      const toolbar = document.createElement("div");
      toolbar.className = "doc-records-toolbar";
      toolbar.innerHTML = `
        <input type="search" class="doc-records-filter" placeholder="Filter loaded records…" aria-label="Filter this document's loaded records" />
        <span class="doc-records-filter-count"></span>
      `;
      cell.appendChild(toolbar);
    } else {
      const loadMore = cell.querySelector(".doc-records-load-more");
      if (loadMore) {
        loadMore.remove();
      }
    }
    const table = cell.querySelector("table.doc-records-table") || document.createElement("table");
    if (!table.parentNode) {
      table.className = "data-table doc-records-table";
      const tbody = document.createElement("tbody");
      table.appendChild(tbody);
      cell.appendChild(table);
    }
    const tbody = table.querySelector("tbody");
    for (const item of data.rows || []) {
      const recordRow = createIndexRow(item, { allowToggle: false });
      // Hide the expand (children) cell content — document mode shows a flat
      // record list per document.
      tbody.appendChild(recordRow);
    }
    if (!(tbody.children.length)) {
      cell.innerHTML = '<p class="hint" style="margin:6px 12px">No index records for this document.</p>';
    } else {
      const total = Number(data.total || 0);
      const loaded = tbody.children.length;
      if (loaded < total) {
        const more = document.createElement("p");
        more.className = "hint doc-records-load-more";
        more.style.margin = "6px 12px";
        more.innerHTML = `Showing ${loaded.toLocaleString()} of ${total.toLocaleString()} records. <button type="button" data-action="load-more-doc-records" data-next-offset="${loaded}">Load more</button>`;
        cell.appendChild(more);
      } else if (total > DOC_RECORDS_BATCH_SIZE) {
        const done = cell.querySelector(".doc-records-load-more");
        if (!done) {
          const note = document.createElement("p");
          note.className = "hint doc-records-load-more";
          note.style.margin = "6px 12px";
          note.textContent = `All ${total.toLocaleString()} records shown.`;
          cell.appendChild(note);
        }
      }
      // A "Load more" batch must respect the filter already typed above.
      applyDocRecordsFilter(cell);
    }
  } catch (error) {
    if (isAbortError(error)) {
      return;
    }
    cell.innerHTML = `<p class="hint" style="margin:6px 12px">${escapeHtml(error.message)}</p>`;
  }
}

function findDocRecordsRow(row) {
  const existing = row.nextElementSibling;
  return existing && existing.classList.contains("doc-records-row") ? existing : null;
}


// Client-side filter over the records already loaded for one document (the
// "Load more" batches respect it too: new rows are filtered as they land).
function applyDocRecordsFilter(cell) {
  const filterInput = cell.querySelector(".doc-records-filter");
  const table = cell.querySelector("table.doc-records-table");
  if (!filterInput || !table) {
    return;
  }
  const query = filterInput.value.trim().toLowerCase();
  let shown = 0;
  const rows = table.querySelectorAll("tbody tr");
  for (const row of rows) {
    const match = !query || row.textContent.toLowerCase().includes(query);
    row.hidden = !match;
    if (match) {
      shown += 1;
    }
  }
  const countLabel = cell.querySelector(".doc-records-filter-count");
  if (countLabel) {
    countLabel.textContent = query ? `${shown} of ${rows.length} loaded records match` : "";
  }
}


export function handleDocumentRecordsFilter(event) {
  const input = event.target.closest(".doc-records-filter");
  if (!input) {
    return;
  }
  const cell = input.closest("td");
  if (cell) {
    applyDocRecordsFilter(cell);
  }
}

export async function handleDocumentListClick(event) {
  const docButton = event.target.closest("[data-doc-action]");
  if (docButton) {
    const row = docButton.closest("tr.doc-row");
    const hash = docButton.dataset.docHash || (row ? row.dataset.sourceHash : "");
    if (docButton.dataset.docAction === "preview" && hash) {
      const filename = row?.querySelector("strong")?.textContent || hash.slice(0, 12);
      openPdfPreview(hash, filename, { preferText: docButton.dataset.hasPdf !== "1" });
    }
    // "open-library" is handled in app.js (cross-tab navigation lives there).
    return;
  }
  const loadMoreButton = event.target.closest('[data-action="load-more-doc-records"]');
  if (loadMoreButton) {
    const recordsRow = loadMoreButton.closest("tr.doc-records-row");
    const docRow = recordsRow ? recordsRow.previousElementSibling : null;
    if (docRow && docRow.classList.contains("doc-row")) {
      const toggle = docRow.querySelector('[data-action="toggle-doc"]');
      loadMoreButton.disabled = true;
      await toggleDocumentRecords(docRow, toggle, Number(loadMoreButton.dataset.nextOffset || 0));
    }
    return;
  }
  const toggle = event.target.closest('[data-action="toggle-doc"]');
  if (!toggle) {
    return;
  }
  const row = toggle.closest("tr.doc-row");
  if (row) {
    await toggleDocumentRecords(row, toggle);
  }
}
