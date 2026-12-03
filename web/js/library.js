// Library tab: PDF trust/review table, facets, preview modal, auto-tag.

import { REVIEWER_NAME_COOKIE, SOURCE_GROUP_LABELS, chooseSourceGroup, confirmAction, copyTextToClipboard, debounce, els, escapeHtml, formatRelativeTimestamp, highlightMatchesHtml, inlineNotePrompt, formatBrowserTimestamp, getCookie, markIndexDirty, mediaUrlWithToken, patchTableRows, promptText, requestJson, setCookie, setStatus, showToast, sourceGroupTitle, sourceGroupWeight, sourceTypeTitle, stableJsonHash, state, toastError, updatePageControls, visibleRowCheckboxes, renderMarkdown } from "./core.js";
import { _populateCategorySelect, categoryBadgeHtml } from "./categories.js";
import { refreshJobs } from "./status.js";
import { extractPdfsFromZip, isZipFile } from "./upload.js";
import { WALKTHROUGH_FAKE_PDF_HASH, highlightWalkthroughTarget, walkthroughSteps, syncHashFromState } from "./shell.js";

function normalizeReviewerName(value) {
  return String(value || "").trim().replace(/\s+/g, " ").slice(0, 80);
}


function saveReviewerName(value) {
  const reviewer = normalizeReviewerName(value);
  els.reviewerNameInput.value = reviewer;
  if (reviewer) {
    setCookie(REVIEWER_NAME_COOKIE, reviewer);
  } else {
    setCookie(REVIEWER_NAME_COOKIE, "", 0);
  }
  return reviewer;
}


function loadReviewerName() {
  saveReviewerName(getCookie(REVIEWER_NAME_COOKIE));
}


async function ensureReviewerName() {
  let reviewer = saveReviewerName(els.reviewerNameInput.value || getCookie(REVIEWER_NAME_COOKIE));
  if (reviewer) {
    return reviewer;
  }
  const prompted = await promptText("Reviewer name", {
    body: "Record who approved or flagged this source.",
    placeholder: "Your name",
  });
  if (prompted === null) {
    return "";
  }
  reviewer = saveReviewerName(prompted);
  if (!reviewer) {
    setStatus(els.libraryStatus, "Enter a reviewer name before approving or flagging sources.", true);
  }
  return reviewer;
}


function qualityTitle(value) {
  if (value === "ready") {
    return "Ready";
  }
  if (value === "not_ready") {
    return "Not ready";
  }
  return "Needs review";
}


function qualityWarnings(warnings) {
  const labels = {
    low_chunk_density: "few chunks for its size",
    low_extracted_text: "low text",
    missing_index_manifest: "index details missing",
    missing_markdown: "missing Markdown",
    no_chunks: "no chunks",
    not_indexed: "not indexed",
    job_interrupted: "job interrupted",
    marked_stale: "marked stale",
    rejected_source: "rejected",
    review_expired: "review expired",
    single_chunk: "single chunk",
    unreviewed_source: "unreviewed",
  };
  return (Array.isArray(warnings) ? warnings : []).map((warning) => labels[warning] || warning);
}


function trustTitle(value) {
  const labels = {
    approved: "approved",
    rejected: "rejected",
    stale: "stale",
    unreviewed: "unreviewed",
  };
  return labels[value] || "unreviewed";
}


function togglePdfSelection(hash, checked) {
  if (!hash) {
    return;
  }
  if (checked) {
    state.selectedPdfHashes.add(hash);
  } else {
    state.selectedPdfHashes.delete(hash);
  }
}


function clearPdfSelection() {
  state.selectedPdfHashes.clear();
  visibleRowCheckboxes().forEach((checkbox) => {
    checkbox.checked = false;
    const row = checkbox.closest("tr");
    if (row) {
      row.classList.remove("pdf-row-selected");
    }
  });
  updatePdfBulkBar();
  syncPdfSelectAllState();
}


function syncPdfSelectAllState() {
  const headerCheckbox = els.pdfSelectAllCheckbox;
  if (!headerCheckbox) {
    return;
  }
  const checkboxes = visibleRowCheckboxes();
  const total = checkboxes.length;
  const checked = checkboxes.filter((checkbox) => checkbox.checked).length;
  headerCheckbox.checked = total > 0 && checked === total;
  headerCheckbox.indeterminate = checked > 0 && checked < total;
}


// Buttons that act on the selection; each is disabled while nothing is picked.
const BULK_ACTION_BUTTONS = [
  "pdfBulkApproveButton",
  "pdfBulkRejectButton",
  "pdfBulkTagButton",
  "pdfBulkMoveButton",
  "pdfBulkReindexButton",
  "pdfBulkRerunButton",
  "pdfBulkDeleteButton",
];


function updatePdfBulkBar() {
  const bar = els.pdfBulkActionBar;
  const label = els.pdfBulkCountLabel;
  const count = state.selectedPdfHashes.size;
  if (bar) {
    bar.hidden = count === 0;
  }
  if (label) {
    label.textContent = `${count} selected`;
  }
  for (const id of BULK_ACTION_BUTTONS) {
    const button = els[id];
    if (button) {
      button.disabled = count === 0;
    }
  }
}


function syncPdfSelectionAfterRender() {
  // Selection is persistent across pages: the Set keeps every checked hash so
  // multi-page selections (and "Select all matching") survive pagination. The
  // bulk bar count keeps the total visible.
  for (const checkbox of visibleRowCheckboxes()) {
    const hash = checkbox.dataset.pdfSelect || "";
    const checked = state.selectedPdfHashes.has(hash);
    checkbox.checked = checked;
    const row = checkbox.closest("tr");
    if (row) {
      row.classList.toggle("pdf-row-selected", checked);
    }
  }
  syncPdfSelectAllState();
  updatePdfBulkBar();
}


async function applyBulkTagGroup() {
  const hashes = Array.from(state.selectedPdfHashes);
  if (!hashes.length) {
    return;
  }
  const sourceGroup = await chooseSourceGroup();
  if (!sourceGroup) {
    return;
  }
  try {
    const result = await requestJson("/api/pdfs/trust/bulk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_hashes: hashes, source_group: sourceGroup }),
    });
    let patchedAny = false;
    for (const item of result.updated || []) {
      if (item.pdf) {
        patchedAny = patchPdfRow(item.pdf, { skipSelectionSync: true }) || patchedAny;
      }
    }
    if (patchedAny) {
      syncPdfSelectionAfterRender();
    }
    clearPdfSelection();
    const label = SOURCE_GROUP_LABELS[sourceGroup] || sourceGroup;
    const successCount = (result.updated || []).length;
    const failures = (result.failed || []).map((item) => `${String(item.source_hash || "").slice(0, 8)}: ${item.error}`);
    const summary = `Tagged ${successCount} PDF${successCount === 1 ? "" : "s"} as ${label}.`;
    if (failures.length) {
      showToast(`${summary} ${failures.length} failed: ${failures.join("; ")}`, { kind: "error" });
      setStatus(els.libraryStatus, `${summary} ${failures.length} failed: ${failures.join("; ")}`, true);
    } else {
      showToast(summary, { kind: "success" });
      setStatus(els.libraryStatus, summary);
    }
  } catch (error) {
    setStatus(els.libraryStatus, error.message, true);
  }
  await refreshPdfs({ force: true });
}


// One classification batch takes tens of seconds on a local model, so a
// 200-PDF sweep can run for the better part of an hour. Poll the run status
// far longer than any other UI request before giving up on the report (the
// background run itself is unaffected; this only bounds the button/status).
const AUTO_TAG_POLL_INTERVAL_MS = 3000;
const AUTO_TAG_POLL_MAX_MS = 2 * 60 * 60 * 1000;


function setAutoTagProgress({ visible, text = "", fraction = null }) {
  const wrap = els.pdfAutoTagProgress;
  if (!wrap) {
    return;
  }
  wrap.hidden = !visible;
  if (els.pdfAutoTagProgressText) {
    els.pdfAutoTagProgressText.textContent = text;
  }
  if (els.pdfAutoTagProgressBar) {
    const pct = fraction === null || !Number.isFinite(fraction)
      ? null
      : Math.max(0, Math.min(100, Math.round(fraction * 100)));
    els.pdfAutoTagProgressBar.style.width = pct === null ? "0%" : `${pct}%`;
    els.pdfAutoTagProgressBar.classList.toggle("indeterminate", pct === null);
  }
}


async function pollAutoTagRun(queuedCount) {
  const deadline = Date.now() + AUTO_TAG_POLL_MAX_MS;
  setAutoTagProgress({ visible: true, text: "0 tagged", fraction: 0 });
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, AUTO_TAG_POLL_INTERVAL_MS));
    let status;
    try {
      status = await requestJson("/api/pdfs/trust/auto-tag");
    } catch {
      continue; // transient poll failure; the server-side run is unaffected
    }
    if (!status || status.running !== true) {
      return status || null;
    }
    const tagged = Number(status.tagged) || 0;
    setAutoTagProgress({
      visible: true,
      text: `${tagged} of ${queuedCount} tagged`,
      fraction: queuedCount ? tagged / queuedCount : null,
    });
    setStatus(
      els.libraryStatus,
      `Auto-tagging ${queuedCount} PDF${queuedCount === 1 ? "" : "s"}... ${tagged} tagged so far.`
    );
  }
  return null;
}


async function runAutoTagSweep() {
  if (els.pdfAutoTagButton) {
    els.pdfAutoTagButton.disabled = true;
  }
  try {
    const selected = Array.from(state.selectedPdfHashes);
    const body = selected.length ? { source_hashes: selected } : {};
    setStatus(els.libraryStatus, "Asking the LLM to sort ungrouped PDFs...");
    const result = await requestJson("/api/pdfs/trust/auto-tag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const queued = Array.isArray(result.queued) ? result.queued : [];
    if (!queued.length) {
      showToast(result.message || "No ungrouped PDFs to tag.", { kind: "info" });
      setStatus(els.libraryStatus, result.message || "No ungrouped PDFs to tag.");
      return;
    }
    // total_ungrouped > queued.length means this run hit the per-run cap
    // ([auto_tag].max_items_per_run): say "200 of 327" so the round number
    // reads as a limit, not the whole backlog.
    const totalUngrouped = Number(result.total_ungrouped) || queued.length;
    const scope = totalUngrouped > queued.length
      ? `${queued.length} of ${totalUngrouped} ungrouped PDFs`
      : `${queued.length} PDF${queued.length === 1 ? "" : "s"}`;
    const autoTagMessage = `Auto-tagging ${scope} with ${result.model || "the LLM"}. Rows update as decisions land.`;
    setStatus(els.libraryStatus, autoTagMessage);
    showToast(autoTagMessage, { kind: "info" });
    // The sweep is one background LLM run that can outlive many refreshes;
    // track it to completion so the outcome (or its failures) is visible.
    const finalStatus = await pollAutoTagRun(queued.length);
    setAutoTagProgress({ visible: false });
    await refreshPdfs({ force: true });
    if (!finalStatus) {
      showToast("Auto-tag is still running in the background; refresh later to see the rest.", { kind: "info", timeoutMs: 10000 });
      setStatus(els.libraryStatus, "Auto-tag run still in progress; refresh later for the rest.");
      return;
    }
    const tagged = Number(finalStatus.tagged) || 0;
    const failedBatches = Number(finalStatus.failed_batches) || 0;
    const errorText = String(finalStatus.last_error || "").trim();
    if (errorText) {
      setStatus(
        els.libraryStatus,
        `Auto-tag finished with failures (${tagged} tagged, ${failedBatches} batch${failedBatches === 1 ? "" : "es"} failed): ${errorText}`,
        true
      );
      showToast(`Auto-tag finished with failures: ${tagged} tagged, ${failedBatches} batches failed.`, { kind: "error" });
    } else if (!tagged) {
      setStatus(els.libraryStatus, "Auto-tag finished: no PDFs were tagged (replies were unparseable or below the confidence floor).");
      showToast("Auto-tag finished: nothing was tagged.", { kind: "info" });
    } else {
      const doneMessage = `Auto-tag finished: ${tagged} of ${queued.length} PDF${queued.length === 1 ? "" : "s"} tagged.`;
      setStatus(els.libraryStatus, doneMessage);
      showToast(doneMessage, { kind: "info" });
    }
  } catch (error) {
    setStatus(els.libraryStatus, error.message, true);
  } finally {
    if (els.pdfAutoTagButton) {
      els.pdfAutoTagButton.disabled = false;
    }
    setAutoTagProgress({ visible: false });
  }
}


function renderQualityCell(item) {
  const quality = item.quality;
  const trust = item.trust && typeof item.trust === "object" ? item.trust : {};
  const data = quality && typeof quality === "object" ? quality : {};
  const label = data.label || "review";
  const warningText = qualityWarnings(data.warnings).join(", ");
  const trustNotes = String(trust.notes || "").trim();
  const reviewedBy = String(trust.reviewed_by || "").trim();
  const reviewedAt = formatBrowserTimestamp(trust.reviewed_at);
  const sourceGroup = String(trust.source_group || "ungrouped");
  const reliabilityWeight = Number(trust.reliability_weight || sourceGroupWeight(sourceGroup));
  const autoTagged = Boolean(trust.auto_tagged);
  const autoTagModel = String(trust.auto_tag_model || "").trim();
  const autoConfidence =
    trust.auto_tag_confidence === null || trust.auto_tag_confidence === undefined || trust.auto_tag_confidence === ""
      ? ""
      : Number(trust.auto_tag_confidence).toFixed(2);
  const autoTagReason = String(trust.auto_tag_reason || "").trim();
  const metrics = [
    Number(data.chunk_count || 0) ? `${Number(data.chunk_count)} chunks` : "",
    Number(data.markdown_char_count || 0) ? `${Number(data.markdown_char_count)} chars` : "",
    Number(data.enrichment_markers || 0) ? `${Number(data.enrichment_markers)} enriched` : "",
  ].filter(Boolean);
  return `
    <span class="quality-badge quality-${escapeHtml(label)}">${escapeHtml(qualityTitle(label))}</span>
    ${sourceGroup === "ungrouped" ? '<span class="quality-badge quality-untagged">Untagged</span>' : ""}
    ${autoTagged ? `<span class="quality-badge quality-auto-tagged" title="Group chosen automatically by ${escapeHtml(autoTagModel || "the LLM")}; a manual tag overrides it">Auto-tagged</span>` : ""}
    <span class="quality-detail">${escapeHtml(metrics.join(" | "))}</span>
    <span class="quality-detail">Trust: ${escapeHtml(trustTitle(trust.review_status))} | ${escapeHtml(sourceTypeTitle(trust.source_type))}</span>
    <span class="quality-detail">Group: ${escapeHtml(sourceGroupTitle(sourceGroup))} | weight ${escapeHtml(reliabilityWeight.toFixed(2))}</span>
    ${autoTagged ? `<span class="quality-detail">Auto: ${escapeHtml(autoTagModel || "LLM")}${autoConfidence ? ` | confidence ${escapeHtml(autoConfidence)}` : ""}${autoTagReason ? ` | ${escapeHtml(autoTagReason)}` : ""}</span>` : ""}
    ${reviewedBy ? `<span class="quality-detail">Reviewed by: ${escapeHtml(reviewedBy)}${reviewedAt ? ` | ${escapeHtml(reviewedAt)}` : ""}</span>` : ""}
    <span class="quality-warning">${escapeHtml(warningText)}</span>
    ${trustNotes ? `<span class="quality-note">Note: ${escapeHtml(trustNotes)}</span>` : ""}
  `;
}


// Raw registry statuses humanized for the Status column, with a severity used
// for the badge color: ok (indexed), busy (pipeline in flight), warn, bad.
const STATUS_BADGES = {
  queued: { label: "Queued", kind: "busy" },
  saving_uploads: { label: "Saving upload", kind: "busy" },
  ingesting: { label: "Ingesting", kind: "busy" },
  ingested: { label: "Ingested", kind: "busy" },
  indexed: { label: "Indexed", kind: "ok" },
  not_indexed: { label: "Not indexed", kind: "warn" },
  failed: { label: "Failed", kind: "bad" },
  interrupted: { label: "Interrupted", kind: "bad" },
  superseded: { label: "Superseded", kind: "warn" },
  "": { label: "No status", kind: "muted" },
};


function statusBadgeHtml(status) {
  const meta = STATUS_BADGES[String(status || "")] || { label: String(status || ""), kind: "muted" };
  return `<span class="status-badge status-${meta.kind}" title="${escapeHtml(String(status || "") || "no status")}">${escapeHtml(meta.label)}</span>`;
}


function renderPdfHash(hash) {
  const value = String(hash || "");
  if (!value) {
    return "";
  }
  return `<button type="button" class="pdf-hash-copy" data-copy-hash="${escapeHtml(value)}" title="Click to copy the full source hash">${highlightMatchesHtml(value.slice(0, 10), state.pdfSearch)}…</button>`;
}


function renderPdfUpdated(item) {
  const raw = String(item.updated_at || "");
  const relative = formatRelativeTimestamp(raw);
  const absolute = formatBrowserTimestamp(raw);
  const created = formatBrowserTimestamp(item.created_at);
  const title = [absolute, created ? `Created ${created}` : ""].filter(Boolean).join(" · ");
  return `<span class="pdf-updated" title="${escapeHtml(title)}">${escapeHtml(relative || "—")}</span>`;
}


function renderPdfActions(item) {
  const trust = item.trust && typeof item.trust === "object" ? item.trust : {};
  const sourceGroup = String(trust.source_group || "ungrouped");
  const sourceHash = escapeHtml(item.hash || "");
  const warnings = Array.isArray(item.quality?.warnings) ? item.quality.warnings : [];
  const reprocessDisabled = item.can_download ? "" : " disabled";
  const reindexDisabled = warnings.includes("missing_markdown") ? " disabled" : "";
  const tagGroupButton = sourceGroup === "ungrouped"
    ? `<button type="button" data-pdf-action="tag-group" data-source-hash="${sourceHash}">Tag group</button>`
    : "";
  const download = item.download_url
    ? `<a class="download-link" href="${escapeHtml(mediaUrlWithToken(item.download_url))}" title="Download the original PDF">Download</a>`
    : "";
  return `
    <div class="pdf-actions">
      <button type="button" data-pdf-action="preview" data-source-hash="${sourceHash}" data-has-pdf="${item.can_download ? "1" : "0"}" title="Open an in-app preview"${item.can_download || item.markdown_available ? "" : " disabled"}>Preview</button>
      ${download}
      ${tagGroupButton}
      <button type="button" data-pdf-action="approve" data-source-hash="${sourceHash}">Approve</button>
      <button type="button" data-pdf-action="stale" data-source-hash="${sourceHash}">Flag stale</button>
      <button type="button" data-pdf-action="reindex" data-source-hash="${sourceHash}" title="Rebuild this source's index without re-running ingestion"${reindexDisabled}>Re-index</button>
      <button type="button" data-pdf-action="reprocess" data-source-hash="${sourceHash}" title="Re-run ingestion and indexing"${reprocessDisabled}>Re-run</button>
      <button type="button" class="danger" data-pdf-action="delete" data-source-hash="${sourceHash}" title="Delete this PDF, its processed Markdown, assets, and index records">Delete</button>
    </div>
  `;
}


function renderPdfInterruptedBadge(item) {
  const interruptedAt = formatBrowserTimestamp(item.last_interrupted_at);
  if (!interruptedAt && item.status !== "interrupted") {
    return "";
  }
  const title = interruptedAt
    ? `Job interrupted ${interruptedAt}`
    : "Job interrupted";
  return `<span class="pdf-warning-badge" title="${escapeHtml(title)}">Interrupted</span>`;
}


function createPdfRow(item, options = {}) {
  const row = document.createElement("tr");
  const trust = item.trust && typeof item.trust === "object" ? item.trust : {};
  const isUntagged = String(trust.source_group || "ungrouped") === "ungrouped";
  const isFakeRow = Boolean(options.fake);
  const sourceHash = String(item.hash || "");
  row.classList.toggle("pdf-untagged-row", isUntagged);
  if (isFakeRow) {
    row.id = "walkthroughFakePdfRow";
    row.classList.add("walkthrough-fake-pdf-row");
  }
  // Every row is selectable (bulk actions must reach tagged/indexed docs too);
  // only the walkthrough's fake preview row is excluded.
  const selectable = Boolean(sourceHash) && !isFakeRow;
  const selectCell = selectable
    ? `<td class="pdf-select-col"><input type="checkbox" class="pdf-row-select" data-pdf-select="${escapeHtml(sourceHash)}" aria-label="Select ${escapeHtml(item.filename || sourceHash)}"${state.selectedPdfHashes.has(sourceHash) ? " checked" : ""} /></td>`
    : `<td class="pdf-select-col"></td>`;
  if (state.selectedPdfHashes.has(sourceHash) && selectable) {
    row.classList.add("pdf-row-selected");
  }
  row.innerHTML = `
    ${selectCell}
    <td>
      <div class="pdf-title-line">
        <strong>${highlightMatchesHtml(item.filename || item.hash, state.pdfSearch)}</strong>
        ${renderPdfInterruptedBadge(item)}
      </div>
      ${renderPdfHash(item.hash)}
      ${renderPdfActions(item)}
    </td>
    <td>${statusBadgeHtml(item.status)}</td>
    <td>${renderQualityCell(item)}</td>
    <td class="pdf-category-cell">${categoryBadgeHtml(item.category || "general")}</td>
    <td>${renderPdfUpdated(item)}</td>
  `;
  return row;
}


function pdfRowPatchKey(item) {
  return `pdf:${String(item.hash || "")}`;
}


function pdfRowRenderKey(item, options = {}) {
  // The search needle rides along: rows carry match highlighting, so an
  // unchanged item under a new search must still re-render.
  return stableJsonHash({ item, fake: Boolean(options.fake), search: state.pdfSearch });
}


function patchPdfRow(item, options = {}) {
  const key = pdfRowPatchKey(item);
  const existing = els.pdfsBody.querySelector(`tr[data-patch-key="${CSS.escape(key)}"]`);
  if (!existing) {
    return false;
  }
  const row = createPdfRow(item, options);
  row.dataset.patchKey = key;
  row.dataset.renderKey = pdfRowRenderKey(item, options);
  existing.replaceWith(row);
  // Callers patching many rows at once pass skipSelectionSync and run
  // syncPdfSelectionAfterRender() once afterwards; the per-row sync
  // re-queries every checkbox in the table (O(rows) per patch).
  if (!options.skipSelectionSync) {
    syncPdfSelectionAfterRender();
  }
  return true;
}


// Latest facet counts (per status/trust/group/category/quality) from the
// last facets=1 listing; re-applied to the filter dropdowns after each
// category-select rebuild.
let libraryFacets = null;

const FACET_SELECTS = [
  ["pdfStatusFilterSelect", "status"],
  ["pdfTrustFilterSelect", "trust_status"],
  ["pdfGroupFilterSelect", "source_group"],
  ["pdfCategoryFilterSelect", "category"],
  ["pdfQualityFilterSelect", "quality"],
];


function facetOptionSuffix(count) {
  return ` (${count})`;
}


// Category-select rebuilds (registry refresh, badge-facet clicks) recreate the
// <option>s and wipe the "(n)" suffixes; re-apply the last listing's counts.
window.addEventListener("categories:rendered", () => applyFacetCounts());


function applyFacetCounts() {
  if (!libraryFacets) {
    return;
  }
  for (const [selectId, facetKey] of FACET_SELECTS) {
    const select = els[selectId];
    const counts = libraryFacets[facetKey];
    if (!select || !counts) {
      continue;
    }
    for (const option of select.options) {
      const value = String(option.value || "").toLowerCase();
      const base = (option.dataset.baseLabel || option.textContent.replace(/\s\(\d+\)$/, "")).trim();
      option.dataset.baseLabel = base;
      if (value === "all") {
        option.textContent = base;
        continue;
      }
      const count = counts[value];
      option.textContent = count === undefined ? base : `${base}${facetOptionSuffix(count)}`;
    }
  }
}


function setLibraryBusy(busy) {
  if (els.pdfsTable) {
    els.pdfsTable.classList.toggle("table-loading", busy);
  }
  for (const id of ["pdfSearchButton", "prevPdfPageButton", "nextPdfPageButton", "pdfPageSizeSelect"]) {
    const control = els[id];
    if (control) {
      control.disabled = busy;
    }
  }
}


async function refreshPdfs(options = {}) {
  if (state.activeTab !== "library" && !options.force) {
    state.uploadDataDirty = true;
    return;
  }
  // Superseded in-flight loads are aborted outright (not just discarded at
  // render time) so rapid filter/page changes cancel their own requests.
  if (state.pdfsAbortController) {
    state.pdfsAbortController.abort();
  }
  const controller = new AbortController();
  state.pdfsAbortController = controller;
  const fetchSeq = ++state.pdfsFetchSeq;
  setLibraryBusy(true);
  try {
    const isAll = state.pdfPageSize === "all";
    state.pdfLimit = isAll ? 0 : (Number(state.pdfPageSize) || 25);
    const params = new URLSearchParams({
      offset: String(state.pdfOffset),
      limit: String(state.pdfLimit),
      search: state.pdfSearch,
      source_group: state.pdfGroupFilter || "all",
      trust_status: state.pdfTrustFilter || "all",
      status: state.pdfStatusFilter || "all",
      quality: state.pdfQualityFilter || "all",
      category: state.pdfCategoryFilter || "all",
      sort: state.pdfSort || "",
      facets: "1",
    });
    const url = `/api/pdfs?${params}`;
    const data = await requestJson(url, { signal: controller.signal });
    if (fetchSeq !== state.pdfsFetchSeq || controller.signal.aborted) {
      return;
    }
    state.pdfsLoaded = true;
    if (data.notModified && state.pdfsRenderedUrl === url) {
      return;
    }
    state.pdfTotal = data.total || 0;
    libraryFacets = data.facets || null;
    applyFacetCounts();
    if (!isAll && state.pdfOffset >= state.pdfTotal && state.pdfOffset > 0) {
      state.pdfOffset = Math.max(0, Math.floor((state.pdfTotal - 1) / state.pdfLimit) * state.pdfLimit);
      return refreshPdfs({ force: true });
    }
    renderPdfRows(data.pdfs || []);
    state.pdfsRenderedUrl = url;
    syncHashFromState(false);
    if (isAll) {
      const shown = (data.pdfs || []).length;
      els.pdfPageLabel.textContent = shown < state.pdfTotal
        ? `All ${shown} of ${state.pdfTotal} PDFs`
        : `All ${state.pdfTotal} PDFs`;
      els.prevPdfPageButton.disabled = true;
      els.nextPdfPageButton.disabled = true;
    } else {
      updatePageControls({
        total: state.pdfTotal,
        offset: state.pdfOffset,
        limit: state.pdfLimit,
        label: els.pdfPageLabel,
        prevButton: els.prevPdfPageButton,
        nextButton: els.nextPdfPageButton,
      });
    }
  } catch (error) {
    if (!controller.signal.aborted) {
      setStatus(els.libraryStatus, error.message, true);
    }
  } finally {
    if (fetchSeq === state.pdfsFetchSeq) {
      setLibraryBusy(false);
    }
  }
}


async function handlePdfAction(event) {
  // Click-to-copy source hash chip in the PDF cell (toasts on success/failure).
  const copyChip = event.target.closest("[data-copy-hash]");
  if (copyChip) {
    await copyTextToClipboard(copyChip.dataset.copyHash || "");
    return;
  }
  // Empty-state call to action ("Clear filters" / "Go to upload").
  const emptyAction = event.target.closest("[data-library-action]");
  if (emptyAction) {
    if (emptyAction.dataset.libraryAction === "clear-filters") {
      state.pdfSearch = "";
      if (els.pdfSearchInput) {
        els.pdfSearchInput.value = "";
      }
      state.pdfGroupFilter = "all";
      state.pdfTrustFilter = "all";
      state.pdfStatusFilter = "all";
      state.pdfQualityFilter = "all";
      state.pdfCategoryFilter = "all";
      state.pdfOffset = 0;
      if (els.pdfGroupFilterSelect) els.pdfGroupFilterSelect.value = "all";
      if (els.pdfTrustFilterSelect) els.pdfTrustFilterSelect.value = "all";
      if (els.pdfStatusFilterSelect) els.pdfStatusFilterSelect.value = "all";
      if (els.pdfQualityFilterSelect) els.pdfQualityFilterSelect.value = "all";
      _populateCategorySelect(els.pdfCategoryFilterSelect, { value: "all", includeAll: true, allLabel: "All categories" });
      refreshPdfs({ force: true });
    } else if (emptyAction.dataset.libraryAction === "go-upload") {
      activateTab("upload");
    }
    return;
  }
  // Category badge in the row: a one-click facet filter for that category.
  const filterBadge = event.target.closest("[data-category-filter]");
  if (filterBadge) {
    const key = filterBadge.dataset.categoryFilter || "general";
    state.pdfCategoryFilter = state.pdfCategoryFilter === key ? "all" : key;
    state.pdfOffset = 0;
    _populateCategorySelect(els.pdfCategoryFilterSelect, {
      value: state.pdfCategoryFilter,
      includeAll: true,
      allLabel: "All categories",
    });
    applyFacetCounts();
    refreshPdfs({ force: true });
    return;
  }
  const button = event.target.closest("[data-pdf-action]");
  if (!button) {
    return;
  }
  const sourceHash = button.dataset.sourceHash || "";
  const action = button.dataset.pdfAction || "";
  if (!sourceHash) {
    return;
  }
  if (sourceHash === WALKTHROUGH_FAKE_PDF_HASH) {
    showToast("This walkthrough row is a local preview and is removed after the step.");
    return;
  }
  if (action === "preview") {
    const row = button.closest("tr");
    const filename = row?.querySelector("strong")?.textContent || sourceHash.slice(0, 12);
    openPdfPreview(sourceHash, filename, { preferText: button.dataset.hasPdf !== "1" });
    return;
  }
  const body = {};
  if (action === "approve") {
    body.review_status = "approved";
  } else if (action === "tag-group") {
    const sourceGroup = await chooseSourceGroup();
    if (!sourceGroup) {
      return;
    }
    body.source_group = sourceGroup;
  } else if (action === "stale") {
    body.review_status = "stale";
    body.notes = (await inlineNotePrompt(button, {
      title: "Why is this source stale?",
      placeholder: "Notes for future reviewers",
    })) || "";
  } else if (action === "reprocess") {
    const ok = await confirmAction(
      "Re-run this source?",
      "Re-runs ingestion (PDF extraction) and then indexing for this one source as a background job.",
      "Re-run",
    );
    if (!ok) {
      return;
    }
  } else if (action === "reindex") {
    const ok = await confirmAction(
      "Re-index this source?",
      "Re-runs indexing without re-running ingestion (reuses the extracted Markdown).",
      "Re-index",
    );
    if (!ok) {
      return;
    }
  } else if (action === "delete") {
    const ok = await confirmAction(
      "Delete this source?",
      "Permanently removes the uploaded PDF, its processed Markdown, extracted assets, and all of its index records. This cannot be undone.",
      "Delete source",
      { danger: true, requireText: "DELETE" },
    );
    if (!ok) {
      return;
    }
  } else {
    return;
  }
  if (action === "approve" || action === "stale") {
    const reviewer = await ensureReviewerName();
    if (!reviewer) {
      return;
    }
    body.reviewed_by = reviewer;
  }
  button.disabled = true;
  try {
    if (action === "reprocess") {
      const job = await requestJson(`/api/pdfs/${encodeURIComponent(sourceHash)}/reprocess`, {
        method: "POST",
      });
      showToast(`Re-run queued (job ${String(job.id || "").slice(0, 8)}).`, { kind: "success" });
      markIndexDirty();
      await refreshJobs({ force: true });
      await refreshPdfs({ force: true });
    } else if (action === "reindex") {
      const job = await requestJson(`/api/pdfs/${encodeURIComponent(sourceHash)}/reindex`, {
        method: "POST",
      });
      showToast(`Re-index queued (job ${String(job.id || "").slice(0, 8)}).`, { kind: "success" });
      markIndexDirty();
      await refreshJobs({ force: true });
      await refreshPdfs({ force: true });
    } else if (action === "delete") {
      const result = await requestJson(`/api/pdfs/${encodeURIComponent(sourceHash)}`, {
        method: "DELETE",
      });
      const deletedVectors = Number(result.vectors?.deleted || 0);
      showToast(
        `Deleted source ${sourceHash.slice(0, 8)} and ${deletedVectors} index record${deletedVectors === 1 ? "" : "s"}.`,
        { kind: "success" },
      );
      markIndexDirty();
      await refreshJobs({ force: true });
      await refreshPdfs({ force: true });
    } else {
      const result = await requestJson(`/api/pdfs/${encodeURIComponent(sourceHash)}/trust`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (result.pdf) {
        patchPdfRow(result.pdf);
      }
      if (action === "approve") {
        showToast(`Marked “${result.pdf?.filename || sourceHash.slice(0, 8)}” as approved.`, { kind: "success" });
      } else if (action === "stale") {
        showToast(`Flagged “${result.pdf?.filename || sourceHash.slice(0, 8)}” as stale.`, { kind: "success" });
      }
      if (action === "tag-group") {
        await refreshPdfs({ force: true });
      }
    }
  } catch (error) {
    toastError(error);
    setStatus(els.libraryStatus, error.message, true);
  } finally {
    button.disabled = false;
  }
}

// Poll backoff: consecutive failed polls stretch the interval so a down or
// restarting server isn't hammered every 2s indefinitely; the first success
// restores the normal cadence.

async function pdfFilesFromList(files) {
  const accepted = [];
  const rejected = [];
  const errors = [];
  for (const file of Array.from(files || [])) {
    const name = file.name || "";
    const isPdf = file.type === "application/pdf" || name.toLowerCase().endsWith(".pdf");
    if (isPdf) {
      accepted.push(file);
    } else if (isZipFile(file)) {
      const result = await extractPdfsFromZip(file);
      accepted.push(...result.accepted);
      rejected.push(...result.rejected);
      errors.push(...result.errors);
    } else {
      rejected.push(name || "unnamed file");
    }
  }
  return { accepted, rejected, errors };
}


let pdfPreviewActive = { sourceHash: "", mode: "pdf" };
// Hash of the preview target most recently opened, so "Open in Review" can
// jump the Review tab to the document the user was just looking at.
let pdfPreviewLastHash = "";
// Filename of the most recently opened preview, for the "Ask about this"
// composer scaffold.
let pdfPreviewLastFilename = "";


export function currentPdfPreviewFilename() {
  return pdfPreviewLastFilename;
}

function setPdfPreviewLoading(visible) {
  if (els.pdfPreviewLoading) {
    els.pdfPreviewLoading.hidden = !visible;
  }
}

export function setPdfPreviewMode(mode) {
  pdfPreviewActive.mode = mode;
  const showPdf = mode === "pdf";
  els.pdfPreviewFrame.hidden = !showPdf;
  els.pdfPreviewText.hidden = showPdf;
  els.pdfPreviewModePdf.classList.toggle("active", showPdf);
  els.pdfPreviewModeText.classList.toggle("active", !showPdf);
  if (!showPdf && pdfPreviewActive.sourceHash && !els.pdfPreviewText.dataset.loaded) {
    // Capture the hash: a slow fetch must never render document A's text
    // under document B's title after the preview target changed.
    const requestedHash = pdfPreviewActive.sourceHash;
    els.pdfPreviewText.textContent = "Loading extracted text…";
    setPdfPreviewLoading(true);
    requestJson(`/api/pdfs/${encodeURIComponent(requestedHash)}/markdown`)
      .then(async (payload) => {
        if (pdfPreviewActive.sourceHash !== requestedHash || !els.pdfPreviewOverlay || els.pdfPreviewOverlay.hidden) {
          return;
        }
        if (payload && typeof payload.markdown === "string") {
          els.pdfPreviewText.innerHTML = await renderMarkdown(payload.markdown);
        } else {
          els.pdfPreviewText.textContent = "";
        }
        els.pdfPreviewText.dataset.loaded = "1";
        setPdfPreviewLoading(false);
      })
      .catch((error) => {
        if (pdfPreviewActive.sourceHash !== requestedHash || !els.pdfPreviewOverlay || els.pdfPreviewOverlay.hidden) {
          return;
        }
        els.pdfPreviewText.textContent = `Could not load the extracted text: ${error.message}`;
        setPdfPreviewLoading(false);
      });
  } else if (showPdf) {
    // The <iframe> load handler clears the spinner once the document lands.
    setPdfPreviewLoading(true);
  }
}

function openPdfPreview(sourceHash, filename, { preferText = false } = {}) {
  if (!els.pdfPreviewOverlay) {
    return;
  }
  pdfPreviewActive = { sourceHash, mode: preferText ? "text" : "pdf" };
  pdfPreviewLastHash = sourceHash;
  pdfPreviewLastFilename = String(filename || "").trim();
  els.pdfPreviewTitle.textContent = `Preview — ${filename}`;
  els.pdfPreviewDownloadLink.href = mediaUrlWithToken(`/api/pdfs/${encodeURIComponent(sourceHash)}/download`);
  els.pdfPreviewFrame.src = preferText ? "about:blank" : mediaUrlWithToken(`/api/pdfs/${encodeURIComponent(sourceHash)}/view`);
  delete els.pdfPreviewText.dataset.loaded;
  els.pdfPreviewText.innerHTML = "";
  setPdfPreviewMode(preferText ? "text" : "pdf");
  els.pdfPreviewFallback.hidden = true;
  els.pdfPreviewOverlay.hidden = false;
}

function closePdfPreview() {
  if (!els.pdfPreviewOverlay || els.pdfPreviewOverlay.hidden) {
    return;
  }
  // Drop the document from the iframe so a hidden multi-MB PDF is not kept.
  els.pdfPreviewFrame.src = "about:blank";
  els.pdfPreviewFrame.hidden = true;
  els.pdfPreviewText.innerHTML = "";
  delete els.pdfPreviewText.dataset.loaded;
  setPdfPreviewLoading(false);
  els.pdfPreviewOverlay.hidden = true;
}

export function consumePdfPreviewHashForReview() {
  const hash = pdfPreviewLastHash;
  pdfPreviewLastHash = "";
  return hash;
}

// Called from app.js when the preview <iframe> fires `load`: clears the
// spinner once the PDF document has landed (or failed to render).
export function pdfPreviewFrameDidLoad() {
  if (pdfPreviewActive.mode === "pdf") {
    setPdfPreviewLoading(false);
  }
}


function walkthroughFakePdfItem() {
  return {
    hash: WALKTHROUGH_FAKE_PDF_HASH,
    filename: "Example untagged source.pdf",
    status: "review",
    path_error: "walkthrough preview",
    trust: {
      review_status: "unreviewed",
      source_type: "unknown",
      source_group: "ungrouped",
      reliability_weight: 0.1,
    },
    quality: {
      label: "review",
      warnings: ["unreviewed_source"],
      chunk_count: 12,
      markdown_char_count: 18400,
      enrichment_markers: 2,
    },
  };
}


function removeWalkthroughFakePdf() {
  state.walkthroughFakePdfPinned = false;
  const row = document.getElementById("walkthroughFakePdfRow");
  if (row) {
    row.remove();
  }
  state.walkthroughFakePdfVisible = false;
}


function ensureWalkthroughFakePdf() {
  if (state.walkthroughFakePdfVisible && document.getElementById("walkthroughFakePdfRow")) {
    return false;
  }
  const row = createPdfRow(walkthroughFakePdfItem(), { fake: true });
  els.pdfsBody.prepend(row);
  state.walkthroughFakePdfVisible = true;
  return true;
}


function libraryFiltersActive() {
  return Boolean(
    state.pdfSearch
    || (state.pdfGroupFilter || "all") !== "all"
    || (state.pdfTrustFilter || "all") !== "all"
    || (state.pdfStatusFilter || "all") !== "all"
    || (state.pdfQualityFilter || "all") !== "all"
    || (state.pdfCategoryFilter || "all") !== "all"
  );
}


function renderPdfRows(items) {
  const rows = [];
  state.walkthroughFakePdfVisible = false;
  if (state.walkthroughFakePdfPinned) {
    rows.push({ item: walkthroughFakePdfItem(), fake: true });
    state.walkthroughFakePdfVisible = true;
  }
  for (const item of items) {
    rows.push({ item, fake: false });
  }
  if (!rows.length) {
    const emptyRow = document.createElement("tr");
    emptyRow.className = "library-empty-state";
    const actions = libraryFiltersActive()
      ? '<button type="button" data-library-action="clear-filters">Clear filters</button>'
      : '<button type="button" data-library-action="go-upload">Go to upload</button>';
    const detail = libraryFiltersActive()
      ? "No PDFs match the current search or filters."
      : "No PDFs yet — upload some on the Documents tab.";
    emptyRow.innerHTML = `<td colspan="6" class="library-empty-cell"><div class="library-empty-actions"><span>${escapeHtml(detail)}</span>${actions}</div></td>`;
    els.pdfsBody.replaceChildren(emptyRow);
    return;
  }
  patchTableRows(els.pdfsBody, rows, {
    keyFor(entry) {
      return pdfRowPatchKey(entry.item);
    },
    renderKeyFor(entry) {
      return pdfRowRenderKey(entry.item, { fake: entry.fake });
    },
    createRow(entry) {
      return createPdfRow(entry.item, { fake: entry.fake });
    },
  });
  if (state.walkthroughFakePdfPinned) {
    const step = walkthroughSteps[state.walkthroughIndex];
    if (step) {
      window.requestAnimationFrame(() => highlightWalkthroughTarget(step.target));
    }
  }
  syncPdfSelectionAfterRender();
}

export {
  applyBulkTagGroup,
  bulkSelectAllMatching,
  clearPdfSelection,
  closePdfPreview,
  createPdfRow,
  ensureReviewerName,
  ensureWalkthroughFakePdf,
  handlePdfAction,
  loadReviewerName,
  normalizeReviewerName,
  openPdfPreview,
  patchPdfRow,
  pdfFilesFromList,
  pdfRowPatchKey,
  pdfRowRenderKey,
  qualityTitle,
  qualityWarnings,
  refreshPdfs,
  removeWalkthroughFakePdf,
  renderPdfActions,
  renderPdfInterruptedBadge,
  renderPdfRows,
  renderQualityCell,
  runAutoTagSweep,
  saveReviewerName,
  statusBadgeHtml,
  syncPdfSelectAllState,
  syncPdfSelectionAfterRender,
  togglePdfSelection,
  trustTitle,
  updatePdfBulkBar,
  walkthroughFakePdfItem,
};

// -- library column sort ------------------------------------------------------
// PDF/Status/Quality headers toggle filename/trust/group sorts. The third
// click clears back to the default (ungrouped-first) order.

function updateSortIndicators() {
  document.querySelectorAll("#pdfsTable .th-sort").forEach((button) => {
    const key = button.dataset.sortKey || "";
    const indicator = button.querySelector(".sort-indicator");
    const active = state.pdfSort === key || state.pdfSort === `-${key}`;
    button.classList.toggle("sort-active", active);
    if (!indicator) {
      return;
    }
    indicator.textContent = active ? (state.pdfSort.startsWith("-") ? "↓" : "↑") : "";
  });
}

export function handleLibrarySortClick(event) {
  const button = event.target.closest(".th-sort[data-sort-key]");
  if (!button) {
    return;
  }
  const key = button.dataset.sortKey;
  if (state.pdfSort === key) {
    state.pdfSort = `-${key}`;
  } else if (state.pdfSort === `-${key}`) {
    state.pdfSort = "";
  } else {
    state.pdfSort = key;
  }
  updateSortIndicators();
  state.pdfOffset = 0;
  refreshPdfs({ force: true });
}

// -- bulk destructive/long operations ----------------------------------------
// One server-side bulk request per operation (the sequential per-hash loops
// made large selections slow and half-finished); the server reports per-hash
// failures. Destructive runs keep the typed confirmation.

// One request may select at most this many sources (mirrors the server cap).
const BULK_SELECT_ALL_CAP = 500;

// (Exported via the block below.)
async function bulkSelectAllMatching() {
  const params = new URLSearchParams({    offset: "0",
    limit: String(BULK_SELECT_ALL_CAP),
    search: state.pdfSearch,
    source_group: state.pdfGroupFilter || "all",
    trust_status: state.pdfTrustFilter || "all",
    status: state.pdfStatusFilter || "all",
    quality: state.pdfQualityFilter || "all",
    category: state.pdfCategoryFilter || "all",
    sort: state.pdfSort || "",
  });
  try {
    const data = await requestJson(`/api/pdfs?${params}`);
    for (const row of data.pdfs || []) {
      const hash = String(row.hash || "");
      if (hash) {
        state.selectedPdfHashes.add(hash);
      }
    }
    syncPdfSelectionAfterRender();
    const total = Number(data.total || 0);
    const selected = state.selectedPdfHashes.size;
    if (total > (data.pdfs || []).length) {
      showToast(`Selected the first ${selected} of ${total} matching documents (server cap).`, { kind: "info" });
      setStatus(els.libraryStatus, `Selected ${selected} of ${total} matching documents; refine the filters to reach the rest.`);
    } else {
      showToast(`${selected} document${selected === 1 ? "" : "s"} selected.`, { kind: "success", timeoutMs: 2500 });
    }
  } catch (error) {
    toastError(error);
    setStatus(els.libraryStatus, error.message, true);
  }
}


function summarizeBulkFailures(prefix, failures) {
  const details = failures.map((item) => `${String(item.source_hash || "").slice(0, 8)}: ${item.error}`);
  showToast(`${prefix} finished with ${failures.length} failure(s): ${details.slice(0, 3).join("; ")}`, { kind: "error" });
  setStatus(els.libraryStatus, `${prefix}: ${failures.length} failed. ${details.slice(0, 3).join("; ")}`, true);
}


export async function bulkDeleteSelected() {
  const hashes = Array.from(state.selectedPdfHashes);
  if (!hashes.length) {
    return;
  }
  const confirmed = await confirmAction(
    `Delete ${hashes.length} source(s)?`,
    "Permanently removes each selected PDF with its processed Markdown, extracted assets, and index records. This cannot be undone.",
    "Delete all",
    { danger: true, requireText: "DELETE" },
  );
  if (!confirmed) {
    return;
  }
  try {
    const result = await requestJson("/api/pdfs/delete-bulk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_hashes: hashes }),
    });
    const deleted = (result.deleted || []).length;
    const failures = result.failed || [];
    if (failures.length) {
      summarizeBulkFailures(`Deleted ${deleted} of ${hashes.length}`, failures);
    } else {
      showToast(`Deleted ${deleted} source${deleted === 1 ? "" : "s"}.`, { kind: "success" });
      setStatus(els.libraryStatus, `Deleted ${deleted} source${deleted === 1 ? "" : "s"}.`);
    }
  } catch (error) {
    toastError(error);
    setStatus(els.libraryStatus, error.message, true);
  }
  clearPdfSelection();
  markIndexDirty();
  await refreshJobs({ force: true });
  await refreshPdfs({ force: true });
}


async function bulkJobOperation(route, verb) {
  const hashes = Array.from(state.selectedPdfHashes);
  if (!hashes.length) {
    return;
  }
  try {
    const result = await requestJson(route, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_hashes: hashes }),
    });
    const queued = (result.queued || []).length;
    const failures = result.failed || [];
    if (failures.length) {
      summarizeBulkFailures(`${verb} queued ${queued} of ${hashes.length}`, failures);
    } else {
      showToast(`${verb} queued for ${queued} source${queued === 1 ? "" : "s"}.`, { kind: "success" });
      setStatus(els.libraryStatus, `${verb} queued for ${queued} source${queued === 1 ? "" : "s"}. Track progress on the Documents tab.`);
    }
  } catch (error) {
    toastError(error);
    setStatus(els.libraryStatus, error.message, true);
  }
  clearPdfSelection();
  markIndexDirty();
  await refreshJobs({ force: true });
  await refreshPdfs({ force: true });
}


export async function bulkRerunSelected() {
  const confirmed = await confirmAction(
    `Re-run ${state.selectedPdfHashes.size} source(s)?`,
    "Re-runs ingestion and indexing for each selected source as background jobs.",
    "Re-run all",
  );
  if (!confirmed) {
    return;
  }
  await bulkJobOperation("/api/pdfs/reprocess-bulk", "Re-run");
}


export async function bulkReindexSelected() {
  const confirmed = await confirmAction(
    `Re-index ${state.selectedPdfHashes.size} source(s)?`,
    "Rebuilds the index for each selected source from its extracted Markdown, without re-running ingestion.",
    "Re-index all",
  );
  if (!confirmed) {
    return;
  }
  await bulkJobOperation("/api/pdfs/reindex-bulk", "Re-index");
}


export async function bulkReviewSelected(reviewStatus) {
  const hashes = Array.from(state.selectedPdfHashes);
  if (!hashes.length) {
    return;
  }
  const reviewer = await ensureReviewerName();
  if (!reviewer) {
    return;
  }
  try {
    const result = await requestJson("/api/pdfs/trust/bulk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_hashes: hashes, review_status: reviewStatus, reviewed_by: reviewer }),
    });
    const updated = (result.updated || []).length;
    const failures = result.failed || [];
    const label = reviewStatus === "approved" ? "approved" : "rejected";
    if (failures.length) {
      summarizeBulkFailures(`Marked ${updated} of ${hashes.length} ${label}`, failures);
    } else {
      showToast(`Marked ${updated} source${updated === 1 ? "" : "s"} as ${label}.`, { kind: "success" });
      setStatus(els.libraryStatus, `Marked ${updated} source${updated === 1 ? "" : "s"} as ${label}.`);
    }
    let patchedAny = false;
    for (const item of result.updated || []) {
      if (item.pdf) {
        patchedAny = patchPdfRow(item.pdf, { skipSelectionSync: true }) || patchedAny;
      }
    }
    if (patchedAny) {
      syncPdfSelectionAfterRender();
    }
    // Rows are patched in place, but the facet counts (Trust: Approved (n))
    // only refresh with a fresh listing.
    await refreshPdfs({ force: true });
  } catch (error) {
    toastError(error);
    setStatus(els.libraryStatus, error.message, true);
  }
  clearPdfSelection();
}
