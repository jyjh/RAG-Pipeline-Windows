from __future__ import annotations

import base64
import hmac
import html
import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid

from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from src.atomic_io import write_json_atomic
from src.api_key_auth import (
    MASTER_KEY_ID,
    PERMSET_ADMIN,
    PERMSET_USER,
    PERMSET_WILDCARD,
    RATE_WINDOW_SECONDS,
    ROLE_ADMIN,
    ROLE_USER,
    STATUS_ACTIVE,
    STATUS_DISABLED,
    ApiKeyAuthenticator,
    AuthResult,
    RateLimitExceeded,
    create_default_authenticator,
    local_auth_result,
    normalize_permission_categories,
    normalize_permission_set_name,
)
from src.caches import BoundedLRU
from src.coerce import as_bool, as_optional_int, as_positive_float, as_positive_int, as_string_list
from src.disk_space import DiskSpaceError, check_disk_space, estimate_dir_bytes
from src.file_lock import acquire_index_lock
from src.job_logging import log_event, setup_job_logging
from src.system_logging import (
    _TokenRedactingLogFilter,
    log_access_event,
    redact_token_query,
    setup_system_logging,
)
from src.defaults import (
    DEFAULT_ASSET_DIR,
    DEFAULT_ASSET_TRIGGERS,
    DEFAULT_CODE_ENRICHMENT,
    DEFAULT_CONTEXT_TOKEN_FRACTION,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_DOCLING_ACCELERATOR,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_TIMEOUT,
    DEFAULT_FORMULA_ENRICHMENT,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_LOG_LEVEL,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_HEALTH_CHECK_INTERVAL,
    DEFAULT_OLLAMA_KEEP_ALIVE,
    DEFAULT_OLLAMA_MAX_LOST_HEALTH_CHECKS,
    DEFAULT_PLANNER_MAX_QUERIES,
    DEFAULT_PLANNER_MODEL,
    DEFAULT_OCR_BACKEND,
    DEFAULT_OCR_BITMAP_AREA_THRESHOLD,
    DEFAULT_OCR_FORCE_FULL_PAGE,
    DEFAULT_OCR_LANGS,
    DEFAULT_PDF_PARSER_MODE,
    DEFAULT_RAPIDOCR_BACKEND,
    DEFAULT_RETRIEVAL_CANDIDATE_K,
    DEFAULT_RETRIEVAL_MIN_SCORE,
    DEFAULT_RETRIEVAL_RRF_K,
    DEFAULT_RETRIEVAL_RELATIVE_CUTOFF,
    DEFAULT_SAMPLER_TOP_K,
    DEFAULT_SCANNED_OCR_ENGINE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TESSERACT_CMD,
    DEFAULT_TESSERACT_DATA_PATH,
    DEFAULT_TESSERACT_PSM,
    DEFAULT_UNLIMITED_OCR_DPI,
    DEFAULT_UNLIMITED_OCR_MODEL,
    DEFAULT_VISION_OCR_DPI,
    DEFAULT_VISION_OCR_MODEL,
    DEFAULT_VISION_ENABLED,
    DEFAULT_VISION_MODEL,
    DEFAULT_WEB_SEARCH_ENABLED,
    DEFAULT_WEB_SEARCH_MAX_RESULTS,
    DEFAULT_WEB_SEARCH_TIMEOUT,
)
from src.local_rag import (
    DEFAULT_QUERY_SYSTEM_PROMPT,
    INDEX_MANIFEST_FILENAME,
    _manifest_source_key,
    update_index_manifest_sources,
    write_index_manifest,
)
from src import local_rag as _local_rag_module
from src.index_overrides import (
    clear_overrides_for_sources,
    edited_record_ids,
    index_overrides_path,
    persist_index_deletions,
    persist_index_edit,
)
from src.pdf_registry import (
    PdfRegistry,
    load_source_map,
    registry_state_version,
    remove_source_entries_by_hash,
    sha256_file,
    source_map_state_version,
)
from src.categories import (
    GENERAL_CATEGORY_KEY,
    CategoryStore,
    categories_path,
    category_db_dir,
    normalize_category_key,
    slugify_category_key,
)
from src import auto_tag
from src.auto_tag import AutoTagInput
from src.reliability import (
    SOURCE_GROUP_UNGROUPED,
    normalize_source_group,
    source_group_weight,
    valid_assignable_source_groups,
)
from src.vector_store import LANCEDB_DIRNAME, default_store, lancedb_path, record_matches, record_row

from src._class_module_support import import_split_class

_CLASS_MODULE_PROXY_FUNCTIONS = (
    "_resolve_root_path",
    "_utcnow",
    "_safe_filename",
    "_positive_int",
    "_positive_float",
    "_nonempty_str",
    "_bool_value",
    "_optional_int",
    "_page_slice",
    "_string_list",
    "_load_server_config",
    "_load_chat_config",
    "_load_ingestion_config",
    "_index_store",
    "_background_worker_threads",
    "_bool_cli_value",
    "_append_cli_option",
    "_job_subprocess_env",
    "_job_subprocess_creationflags",
    "_process_output_tail",
    "_run_job_subprocess",
    "_register_child_subprocess",
    "_unregister_child_subprocess",
    "terminate_child_subprocesses",
    "_staged_index_dir",
    "_remove_path",
    "_publish_staged_index",
    "_index_mutation_blocker",
    "check_disk_space",
    "estimate_dir_bytes",
    "DiskSpaceError",
    "acquire_index_lock",
    "log_event",
    "setup_job_logging",
    "_git_target_valid",
    "_run_git",
    "_git_failure_message",
    "_git_output",
    "_git_is_ancestor",
    "_update_target",
    "_update_response",
    "_active_update_blocker",
    "get_update_status",
    "_is_loopback_host",
    "_is_unspecified_host",
    "_is_configured_bind_host",
    "_is_local_update_host",
    "_require_local_update_request",
    "_spawn_restart_helper",
    "_schedule_process_exit",
    "apply_available_update",
    "list_index_rows",
    "_index_records_snapshot",
    "_is_index_summary",
    "_index_top_summary_rows",
    "_index_descends_from",
    "_index_child_candidates",
    "_index_section_depth",
    "_index_sort_key",
    "_asset_url",
    "_with_index_assets",
    "_with_index_assets_for_rows",
    "_with_index_hierarchy_metadata",
    "list_index_summary_rows",
    "list_index_child_rows",
    "_index_stream_batch_size",
    "iter_index_row_events",
    "update_index_record",
    "delete_index_records",
    "vector_search_index_rows",
    "index_backup_root",
    "list_index_backups",
    "create_index_backup",
    "restore_index_from_backup",
    "_resolve_pdf_path",
    "_pdf_download_url",
    "delete_pdf_document",
    "_load_trust_registry",
    "_write_trust_registry",
    "_default_trust_entry",
    "_normalize_trust_entry",
    "_parse_expiry",
    "_trust_warnings",
    "update_document_trust",
    "_resolve_workspace_path",
    "_load_index_manifest",
    "_derive_index_manifest",
    "_index_manifest_stats",
    "_markdown_quality",
    "_document_quality",
    "_pdf_entry_for_response",
    "list_pdf_documents",
    "list_job_rows",
    "resolve_pdf_download_path",
    "_reprocess_options_for_source",
    "enqueue_source_reprocess",
    "enqueue_full_reingest",
    "_model_dump",
    "render_markdown_text",
    "recover_pending_upload_jobs_on_startup",
    "lifespan",
    "root",
    "health",
    "update_status",
    "update_apply",
    "render_markdown",
    "_upload_options_from_form",
    "_upload_hashes",
    "_duplicate_hashes",
    "_force_upload_token",
    "_decode_force_token_part",
    "_force_upload_token_valid",
    "_duplicate_response_detail",
    "_indexed_source_duplicate_entries",
    "_vector_store_duplicate_entries",
    "_path_is_relative_to",
    "_data_pdf_duplicate_entries",
    "_blocking_duplicate_entries",
    "upload_files",
    "_optional_json",
    "reindex",
    "list_jobs",
    "get_job",
    "cancel_job",
    "pdf_documents",
    "image_asset",
    "download_pdf",
    "view_pdf",
    "delete_pdf",
    "reprocess_pdf",
    "update_pdf_trust",
    "index_rows",
    "index_summary_rows",
    "index_child_rows",
    "index_rows_stream",
    "update_index",
    "delete_index",
    "vector_search_index",
    "chat_stream",
)


ROOT_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT_DIR / "web"


def _resolve_root_path(raw_path: Any, *, default: str | Path | None = None) -> Path:
    value = raw_path if raw_path not in (None, "") else default
    path = Path(str(value or ""))
    return path if path.is_absolute() else ROOT_DIR / path


def _web_data_paths() -> tuple[Path, Path, Path]:
    """Resolve (data_dir, processed_dir, db_dir) from the [paths] config.

    Previously these were hardcoded to the repo-root defaults, which made the
    [paths] section decorative for the web app and impossible to run a second
    hermetic instance. Falls back to the historical locations on any config
    problem so a broken config file can never keep the UI from booting.
    """
    try:
        from src.config import load_config

        configured = os.environ.get("RAG_PIPELINE_CONFIG", "").strip()
        if configured:
            config_path = Path(configured).expanduser()
            if not config_path.is_absolute():
                config_path = ROOT_DIR / config_path
        else:
            config_path = ROOT_DIR / "config.toml"
        paths = load_config(config_path).paths
        return (
            _resolve_root_path(paths.data_dir, default="data"),
            _resolve_root_path(paths.processed_dir, default="processed_docs"),
            _resolve_root_path(paths.db_dir, default="db"),
        )
    except Exception:
        return (
            ROOT_DIR / "data",
            ROOT_DIR / "processed_docs",
            ROOT_DIR / "db",
        )


DATA_DIR, PROCESSED_DIR, DB_DIR = _web_data_paths()
UPLOAD_DIR = DATA_DIR / "uploads"
STAGING_DIR = DATA_DIR / ".upload_queue"
PDF_REGISTRY_PATH = DATA_DIR / ".pdf_upload_registry.json"
JOB_LEDGER_PATH = DATA_DIR / ".job_ledger.json"
DOCUMENT_TRUST_PATH = DATA_DIR / ".document_trust.json"
# Engineer answer-feedback log (one JSON line per 👍/👎 rating; see /api/feedback).
FEEDBACK_LOG_PATH = DATA_DIR / "feedback.jsonl"


def _contained_client_path(raw_path: Any, default: str) -> str:
    """Vet a client-supplied workspace path override.

    Returns the server-configured default (resolved to an absolute path,
    matching the historical behavior) when the value is empty or resolves
    outside the repo root, so a request cannot redirect writes (asset
    extraction, staging) to an arbitrary directory. A client value that
    resolves to the same location as the configured default is accepted (the
    repo may legitimately reach it through a symlink, which ``resolve()``
    follows).
    """
    value = str(raw_path or "").strip()
    if not value:
        return str(_resolve_root_path(default))
    resolved = _resolve_root_path(value)
    try:
        resolved_resolved = resolved.resolve()
        inside_root = resolved_resolved.relative_to(ROOT_DIR.resolve()) is not None
        matches_default = resolved_resolved == Path(default).resolve()
    except (ValueError, OSError):
        inside_root = matches_default = False
    if not (inside_root or matches_default):
        logger.warning(
            "Rejected client path override %r (outside workspace); using server default %r.",
            value, default,
        )
        return str(_resolve_root_path(default))
    return str(resolved)


def _safe_client_model(model: Any, *, fallback: str) -> str:
    """Vet a client-supplied model-name override against the local size ceiling.

    A request field can name any installed tag; an exact match of a model the
    host cannot serve (e.g. the 9.6 GB ``gemma4:latest``) would bypass the
    small-model pins the local deployment was sized for. Oversized names fall
    back to the server-configured model; unknown or non-installed names pass
    through unchanged (they fail later with the model's real name in the
    error, exactly like today).
    """
    from src import llm_api

    requested = str(model or "").strip()
    if not requested or requested == fallback:
        return fallback
    if llm_api.exceeds_local_size_ceiling(requested):
        logger.warning(
            "Rejected client model override %r (exceeds the local model size ceiling); using %r.",
            requested, fallback,
        )
        return fallback
    return requested


# Embedding/chat/retrieval defaults are single-sourced in src/defaults.py; the
# aliases below keep the historical web_app names used by the request models.
# The Pydantic request models cap embedding_batch_size at 256 (ge=1, le=256);
# override via OLLAMA_EMBED_BATCH_SIZE env or --embedding_batch_size CLI flag.
DEFAULT_MAX_K = DEFAULT_SAMPLER_TOP_K
DEFAULT_LLM_NUM_PREDICT = DEFAULT_NUM_PREDICT
DEFAULT_SYSTEM_PROMPT = DEFAULT_QUERY_SYSTEM_PROMPT
DEFAULT_OLLAMA_CHAT_HEALTH_CHECK_INTERVAL = DEFAULT_OLLAMA_HEALTH_CHECK_INTERVAL
DEFAULT_OLLAMA_CHAT_MAX_LOST_HEALTH_CHECKS = DEFAULT_OLLAMA_MAX_LOST_HEALTH_CHECKS
DEFAULT_PLANNER_ENABLED = True
DEFAULT_INDEX_BACKEND = "lancedb"
DEFAULT_SUMMARY_MODE = "hybrid"
DEFAULT_CHUNK_TARGET_TOKENS = 900
DEFAULT_CHUNK_OVERLAP_TOKENS = 120
# ANN vector-index settings live in src/vector_store.py (where the store class
# can resolve them) and are re-exported here for the rest of the app.
from src.vector_store import (  # noqa: E402
    ANN_INDEX_TYPE,
    ANN_MAX_PARTITIONS,
    ANN_MIN_ROWS,
    ANN_NPROBES,
    ANN_NUM_BITS,
    ANN_NUM_PARTITIONS,
    ANN_NUM_SUB_VECTORS,
    ANN_REFINE_FACTOR,
)
DEFAULT_HEALTH_POLL_INTERVAL_MS = 60_000
DEFAULT_JOBS_POLL_INTERVAL_MS = 60_000
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_BIND_ALL_HOST = "0.0.0.0"
DEFAULT_SERVER_PORT = 8000
# Per-user API-key auth defaults. See src/api_key_auth.py and [api_keys] in
# config.toml. The store is empty by default, so these are inert until an admin
# creates a key (or [server] api_token is set).
DEFAULT_API_KEYS_ENABLED = True
DEFAULT_API_KEYS_LOCALHOST_AUTO_AUTH = True
DEFAULT_API_KEYS_RATE_LIMIT = 60
DEFAULT_API_KEYS_PERSIST_INTERVAL = 50
DEFAULT_API_KEYS_PREFIX = "rag_"
DEFAULT_BACKGROUND_WORKER_THREADS = min(4, max(1, (os.cpu_count() or 2) // 2))
DEFAULT_UPDATE_REMOTE = "origin"
DEFAULT_UPDATE_BRANCH = "main"
DEFAULT_DISK_SAFETY_FACTOR = 1.15
# Number of parallel job-worker threads. 1 = serial (backwards-compatible).
# With >1, ingestion-only phases of different upload jobs overlap; index-
# mutating phases are serialized via an internal lock. Cap conservatively
# since each worker's ingestion subprocess loads its own parser models.
DEFAULT_JOB_WORKERS = 1
# Max seconds an index-mutating job waits for active chats/queries to release
# before aborting. Guards against a leaked active_query_count wedging all
# reindex/rebuild/backup work forever. See rag_job_queue._wait_for_no_queries.
DEFAULT_QUERY_WAIT_TIMEOUT_SECONDS = 1800.0
JOB_LOG_TAIL_LINES = 200
GIT_TIMEOUT_SECONDS = 30.0
GIT_PULL_TIMEOUT_SECONDS = 300.0
INDEX_STREAM_DEFAULT_BATCH_SIZE = 250
INDEX_STREAM_MAX_BATCH_SIZE = 1_000
INDEX_STREAM_WORKERS = min(8, max(2, os.cpu_count() or 2))
INDEX_SUMMARY_NODE_TYPES = {"document_summary", "section_summary"}
INDEX_CHILD_DEFAULT_LIMIT = 100
INDEX_CHILD_MAX_LIMIT = 500
# Above this row count the hierarchy/child views refuse to materialize the full
# index into RAM (which would OOM at millions of chunks). Callers must fall back
# to the paginated flat list (list_index_rows) or a server-side filtered query.
INDEX_SNAPSHOT_MAX_ROWS = 100_000
DEFAULT_INDEX_VECTOR_RELEVANCE_FLOOR = 0.70
FORCE_UPLOAD_TOKEN_TTL_SECONDS = 15 * 60
UPLOAD_FORCE_TOKEN_SECRET = os.urandom(32)
# Upload size guards. 0 = no limit (backwards-compatible default). Configurable
# via [uploads] max_upload_bytes / max_corpus_bytes so operators can cap a shared
# deployment. The chunked-upload endpoint (4.3) enforces per-chunk and per-file
# limits so a multi-GB single PDF can't silently exhaust disk.
DEFAULT_MAX_UPLOAD_BYTES = 0
DEFAULT_MAX_CORPUS_BYTES = 0
# Default per-chunk size for the chunked-upload endpoint (16 MiB). Large enough
# to amortize HTTP overhead, small enough that a dropped chunk is cheap to retry.
DEFAULT_UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024
# Cap on the body size of a SINGLE HTTP request, enforced at the middleware
# layer so an oversized multipart upload is rejected with 413 BEFORE Starlette
# streams the whole body into memory. Sized to the configured upload chunk
# (default 16 MiB) plus headroom for multipart metadata, since the chunked
# endpoint is the robust path for large files -- a direct single-shot multipart
# upload above this cap is rejected and clients must use the chunked endpoint.
# Overridable at runtime by mutating this global (tests do so).
def _default_max_request_bytes() -> int:
    chunk = int(UPLOADS_CONFIG.get("chunk_bytes") or DEFAULT_UPLOAD_CHUNK_BYTES)
    return chunk * 2 + 2 * 1024 * 1024
# Operator override for the per-request body cap. None = derive from the upload
# chunk config via _default_max_request_bytes(); 0 = disable the cap entirely;
# a positive int = use that exact byte limit. Set via tests or a future
# [server] max_request_bytes config key.
MAX_REQUEST_BYTES: int | None = None
# Cap on the number of PDF entries extracted from a single uploaded zip. Guards
# against a zip-bomb of tiny entries exhausting the staging dir.
MAX_ZIP_ENTRIES = 10_000
# Aggregate decompressed-bytes ceiling for a single uploaded zip, as a multiple
# of the per-file cap. Without it, a ~34 MB request (single-shot path) could
# expand to tens of GB on disk (DEFLATE ratios reach ~1000:1) before any job
# starts. Ignored when max_bytes is 0 (unlimited per-file cap).
MAX_ZIP_TOTAL_RATIO = 20
RECOVERABLE_UPLOAD_STATUSES = {"queued", "saving_uploads", "ingesting", "ingested"}
UPLOAD_RESUME_STATUS_ORDER = {
    "queued": 0,
    "saving_uploads": 1,
    "ingesting": 2,
    "ingested": 3,
}

INDEX_LOCK = threading.RLock()
TRUST_LOCK = threading.RLock()
LANCEDB_BACKUP_DIRNAME = "backups"
LANCEDB_BACKUP_KEEP = 5
INDEX_BACKUP_COMPONENTS = (
    LANCEDB_DIRNAME,
    INDEX_MANIFEST_FILENAME,
    "index_overrides.json",
    # Per-source content-hash sidecars (db/hashes/<source>.json). Regenerable
    # from LanceDB records, but included in backups so a restore doesn't lose
    # them. Handled as a directory by the backup copytree path.
    "hashes",
)
TRUST_REVIEW_STATUSES = {"unreviewed", "approved", "rejected", "stale"}
TRUST_SOURCE_TYPES = {
    "unknown",
    "textbook",
    "research_paper",
    "lecture_notes",
    "student_project",
    "team_report",
    "standard",
    "web",
}
TRUST_SOURCE_GROUPS = set(valid_assignable_source_groups())


class JobCancelled(RuntimeError):
    """Raised when a queued background job is cancelled by the user."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip(" .")
    return name or f"upload-{uuid.uuid4().hex}.pdf"


# Value-coercion helpers are shared (src/coerce.py); the historical private
# names are kept because the split-class modules and tests reference them.
_positive_int = as_positive_int
_positive_float = as_positive_float
_bool_value = as_bool
_optional_int = as_optional_int
_string_list = as_string_list


def _nonnegative_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _nonempty_str(value: Any, default: str) -> str:
    text = str(value or "").strip()
    return text or default


# Hard caps for the UI's opt-in "All" page size (limit<=0). Unbounded "All"
# responses let one tab pull every job/PDF/summary row -- with full chunk text
# for summaries -- on every poll tick, so each endpoint clamps to a ceiling
# that keeps the response bounded while still covering the useful range.
JOBS_MAX_PAGE_SIZE = 500  # == MAX_JOB_HISTORY: "All" still covers all retained jobs
PDFS_MAX_PAGE_SIZE = 500
INDEX_SUMMARIES_MAX_PAGE_SIZE = 2000
# One bulk request may touch at most this many sources (delete/reprocess/
# reindex/trust): bounds the per-request registry/index mutation work.
BULK_PDF_MAX_HASHES = 500


def _page_slice(
    rows: list[dict[str, Any]],
    *,
    offset: int = 0,
    limit: int | None = None,
    cap: int = 100,
) -> dict[str, Any]:
    total = len(rows)
    offset = max(0, int(offset))
    if limit is None:
        page = rows[offset:]
        resolved_limit = len(page)
    else:
        # ``cap`` is the caller's bounded-"All" ceiling (JOBS_MAX_PAGE_SIZE,
        # PDFS_MAX_PAGE_SIZE, ...). The old hardcoded 100 silently truncated
        # every endpoint's All mode below its advertised ceiling.
        resolved_limit = min(max(1, int(limit)), max(1, int(cap)))
        page = rows[offset : offset + resolved_limit]
    return {
        "rows": page,
        "total": total,
        "offset": offset,
        "limit": resolved_limit,
    }


def _default_config_path() -> Path:
    configured = os.environ.get("RAG_PIPELINE_CONFIG")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else ROOT_DIR / path
    return ROOT_DIR / "config.toml"


def _pipeline_config(config_path: Path | None = None):
    """Typed config via the shared cached loader (src.config.load_config)."""
    from src.config import load_config

    return load_config(config_path or _default_config_path())


def _normalize_server_host(raw_host: Any, *, bind_all: bool) -> str:
    if bind_all:
        return DEFAULT_BIND_ALL_HOST
    host = _nonempty_str(raw_host, DEFAULT_SERVER_HOST).strip()
    if host.lower() in {"*", "all"}:
        return DEFAULT_BIND_ALL_HOST
    return host


def _server_bind_all_enabled(server_config: dict[str, Any], host: str) -> bool:
    requested = _bool_value(
        server_config.get("bind_all"),
        _bool_value(server_config.get("lan"), False),
    )
    return requested or host.strip().lower() in {DEFAULT_BIND_ALL_HOST, "::"}


def _load_server_config(config_path: Path | None = None) -> dict[str, Any]:
    server = _pipeline_config(config_path).server
    bind_all_requested = server.bind_all or server.lan
    host = _normalize_server_host(server.host, bind_all=bind_all_requested)
    bind_all = _server_bind_all_enabled(
        {"bind_all": bind_all_requested, "lan": server.lan}, host
    )

    return {
        "host": host,
        "bind_all": bind_all,
        "port": _positive_int(server.port, DEFAULT_SERVER_PORT),
        "health_poll_interval_ms": _positive_int(
            server.health_poll_interval_ms,
            DEFAULT_HEALTH_POLL_INTERVAL_MS,
        ),
        "jobs_poll_interval_ms": _positive_int(
            server.jobs_poll_interval_ms,
            DEFAULT_JOBS_POLL_INTERVAL_MS,
        ),
        "background_worker_threads": _positive_int(
            server.background_worker_threads,
            DEFAULT_BACKGROUND_WORKER_THREADS,
        ),
        "update_remote": _nonempty_str(server.update_remote, DEFAULT_UPDATE_REMOTE),
        "update_branch": _nonempty_str(server.update_branch, DEFAULT_UPDATE_BRANCH),
        "disk_safety_factor": _positive_float(
            server.disk_safety_factor,
            DEFAULT_DISK_SAFETY_FACTOR,
        ),
        "job_workers": _positive_int(
            server.job_workers,
            DEFAULT_JOB_WORKERS,
        ),
        "query_wait_timeout_seconds": _positive_float(
            server.query_wait_timeout_seconds,
            DEFAULT_QUERY_WAIT_TIMEOUT_SECONDS,
        ),
        "api_token": str(server.api_token or ""),
    }


def _load_api_keys_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the ``[api_keys]`` section (per-user keys, rate limiting, usage).

    Empty/missing section yields the safe defaults: enabled, localhost
    auto-auth on, 60 req/min, flush every 50 increments, ``rag_`` key prefix.
    The master ``[server] api_token`` is loaded separately and acts as an
    admin/owner bypass.
    """
    api_keys = _pipeline_config(config_path).api_keys
    return {
        "enabled": _bool_value(api_keys.enabled, DEFAULT_API_KEYS_ENABLED),
        "localhost_auto_auth": _bool_value(
            api_keys.localhost_auto_auth, DEFAULT_API_KEYS_LOCALHOST_AUTO_AUTH
        ),
        "rate_limit_per_minute": _positive_int(
            api_keys.rate_limit_per_minute, DEFAULT_API_KEYS_RATE_LIMIT
        ),
        "usage_persist_interval": _positive_int(
            api_keys.usage_persist_interval, DEFAULT_API_KEYS_PERSIST_INTERVAL
        ),
        "key_prefix": _nonempty_str(api_keys.key_prefix, DEFAULT_API_KEYS_PREFIX),
    }


def _load_logging_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the ``[logging]`` section (system log + per-request access log).

    An empty file/access_file string disables that stream. An unrecognized
    level falls back to INFO rather than failing startup -- a typo in a log
    level must never keep the UI from booting.
    """
    cfg = _pipeline_config(config_path).logging
    level = str(cfg.level or DEFAULT_LOG_LEVEL).strip().upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        level = DEFAULT_LOG_LEVEL
    return {
        "level": level,
        "file": str(cfg.file or "").strip(),
        "access_file": str(cfg.access_file or "").strip(),
    }


def _load_chat_config(config_path: Path | None = None) -> dict[str, Any]:
    cfg = _pipeline_config(config_path)
    chat = cfg.chat
    ollama = cfg.ollama

    return {
        "system_prompt": str(chat.system_prompt or DEFAULT_SYSTEM_PROMPT),
        # Cloud-side chat model name ([models].llm_model); the local backend
        # substitutes it via llm_api.resolve_local_model at call time.
        "llm_model": str(cfg.models.llm_model or DEFAULT_LLM_MODEL),
        "context_window": _positive_int(
            chat.context_window,
            DEFAULT_CONTEXT_WINDOW,
        ),
        "llm_num_predict": _positive_int(
            chat.llm_num_predict,
            DEFAULT_LLM_NUM_PREDICT,
        ),
        "llm_timeout": _positive_float(chat.llm_timeout, DEFAULT_LLM_TIMEOUT),
        "retrieval_min_score": _positive_float(
            cfg.retrieval.min_relevance_score,
            DEFAULT_RETRIEVAL_MIN_SCORE,
        ),
        "ollama_host": str(ollama.host or "http://127.0.0.1:11434"),
        "ollama_hosts": [str(h) for h in (ollama.hosts or [])],
        "ollama_fallback_enabled": _bool_value(ollama.fallback_enabled, True),
        "ollama_health_check_interval": _positive_float(
            ollama.chat_health_check_interval_seconds,
            DEFAULT_OLLAMA_CHAT_HEALTH_CHECK_INTERVAL,
        ),
        "ollama_max_lost_health_checks": _positive_int(
            ollama.chat_max_lost_health_checks,
            DEFAULT_OLLAMA_CHAT_MAX_LOST_HEALTH_CHECKS,
        ),
        # "" = defer to the Ollama server default (5m unload).
        "ollama_keep_alive": str(
            DEFAULT_OLLAMA_KEEP_ALIVE if chat.ollama_keep_alive is None else chat.ollama_keep_alive
        ).strip(),
        "planner_model": str(chat.planner_model or DEFAULT_PLANNER_MODEL),
        "planner_enabled": _bool_value(chat.planner_enabled, DEFAULT_PLANNER_ENABLED),
        "planner_max_queries": _positive_int(
            chat.planner_max_queries,
            DEFAULT_PLANNER_MAX_QUERIES,
        ),
        # RRF damping constant for fusing vector + BM25 rankings; flows into
        # ChatRequest and the query engine.
        "retrieval_rrf_k": _positive_int(
            cfg.retrieval.rrf_k,
            DEFAULT_RETRIEVAL_RRF_K,
        ),
    }


def _load_ingestion_config(config_path: Path | None = None) -> dict[str, Any]:
    cfg = _pipeline_config(config_path)
    ingestion = cfg.ingestion

    return {
        "asset_dir": _nonempty_str(cfg.paths.asset_dir, DEFAULT_ASSET_DIR),
        "parser_mode": _nonempty_str(ingestion.parser_mode, DEFAULT_PDF_PARSER_MODE),
        "accelerator": _nonempty_str(ingestion.accelerator, DEFAULT_DOCLING_ACCELERATOR),
        "num_threads": _positive_int(ingestion.num_threads, 8),
        "asset_triggers": _nonempty_str(ingestion.asset_triggers, DEFAULT_ASSET_TRIGGERS),
        "code_enrichment": _bool_value(ingestion.code_enrichment, DEFAULT_CODE_ENRICHMENT),
        "formula_enrichment": _bool_value(ingestion.formula_enrichment, DEFAULT_FORMULA_ENRICHMENT),
        "vision_model": _nonempty_str(cfg.models.vision_model, DEFAULT_VISION_MODEL),
        "vision_enabled": _bool_value(ingestion.vision_enabled, DEFAULT_VISION_ENABLED),
        "ocr_backend": _nonempty_str(ingestion.ocr_backend, DEFAULT_OCR_BACKEND),
        "ocr_langs": _string_list(ingestion.ocr_langs, DEFAULT_OCR_LANGS),
        "ocr_force_full_page": _bool_value(ingestion.ocr_force_full_page, DEFAULT_OCR_FORCE_FULL_PAGE),
        "ocr_bitmap_area_threshold": _positive_float(
            ingestion.ocr_bitmap_area_threshold,
            DEFAULT_OCR_BITMAP_AREA_THRESHOLD,
        ),
        "rapidocr_backend": _nonempty_str(ingestion.rapidocr_backend, DEFAULT_RAPIDOCR_BACKEND),
        "tesseract_cmd": _nonempty_str(ingestion.tesseract_cmd, DEFAULT_TESSERACT_CMD),
        "tesseract_data_path": str(ingestion.tesseract_data_path or DEFAULT_TESSERACT_DATA_PATH),
        "tesseract_psm": _optional_int(ingestion.tesseract_psm, DEFAULT_TESSERACT_PSM),
        "scanned_ocr_engine": _nonempty_str(ingestion.scanned_ocr_engine, DEFAULT_SCANNED_OCR_ENGINE),
        "unlimited_ocr_model": _nonempty_str(ingestion.unlimited_ocr_model, DEFAULT_UNLIMITED_OCR_MODEL),
        "unlimited_ocr_dpi": _positive_int(ingestion.unlimited_ocr_dpi, DEFAULT_UNLIMITED_OCR_DPI),
        "vision_ocr_model": _nonempty_str(ingestion.vision_ocr_model, DEFAULT_VISION_OCR_MODEL),
        "vision_ocr_dpi": _positive_int(ingestion.vision_ocr_dpi, DEFAULT_VISION_OCR_DPI),
        "ingestion_workers": _positive_int(ingestion.ingestion_workers, 1),
        "max_pages_whole_doc": max(0, int(ingestion.max_pages_whole_doc)),
        "ingest_expansion_factor": _positive_float(ingestion.ingest_expansion_factor, 2.0),
    }


def _load_uploads_config(config_path: Path | None = None) -> dict[str, Any]:
    uploads = _pipeline_config(config_path).uploads
    return {
        "max_upload_bytes": max(0, int(uploads.max_upload_bytes or 0)),
        "max_corpus_bytes": max(0, int(uploads.max_corpus_bytes or 0)),
        "chunk_bytes": _positive_int(uploads.chunk_bytes, DEFAULT_UPLOAD_CHUNK_BYTES),
    }


def _load_indexing_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the ``[indexing]`` section (ANN tuning).

    These values are applied to the module-level ANN constants in
    :mod:`src.vector_store` at startup via :func:`apply_indexing_config`, so
    both ``create_vector_index()`` defaults and query-time
    ``_apply_ann_search_params`` honor them. Returns the raw section dict;
    normalization (int coercion, fallbacks) happens in ``apply_indexing_config``.
    """
    return dict(_pipeline_config(config_path).indexing)


SERVER_CONFIG = _load_server_config()
API_KEYS_CONFIG = _load_api_keys_config()
CHAT_CONFIG = _load_chat_config()
# The Ollama chat payloads read keep_alive from src.local_rag's module global;
# seed it from the discovered config exactly once at startup so the module
# global takes precedence over src.local_rag's own discovered-config fallback
# (mirroring how CHAT_CONFIG itself is the discovered snapshot of [chat]).
_local_rag_module._ACTIVE_OLLAMA_KEEP_ALIVE = CHAT_CONFIG["ollama_keep_alive"]
INGESTION_CONFIG = _load_ingestion_config()
UPLOADS_CONFIG = _load_uploads_config()
INDEXING_CONFIG = _load_indexing_config()
LOGGING_SETTINGS = _load_logging_config()
# Persist application logs (timestamped lines; per-request client IPs in the
# access log) from the moment the module loads: without this, application
# log records under the server go nowhere -- the root logger has no handlers
# and uvicorn only shows its own startup/access lines on the console. Runs at
# import so config-parse warnings and import-time notices are captured too.
# Best-effort: a read-only workspace degrades to console-only logging.
try:
    setup_system_logging(
        level=LOGGING_SETTINGS["level"],
        file=LOGGING_SETTINGS["file"],
        access_file=LOGGING_SETTINGS["access_file"],
    )
except OSError:
    pass

# Embedding model for query-side defaults: the configured model (matching the
# built index), not the repo default -- a mismatch silently degrades every
# retrieval cosine to noise. Split request classes borrow this via
# bind_module_namespace.
from src.embeddings import configured_embedding_model as _configured_embedding_model

CONFIGURED_EMBEDDING_MODEL = _configured_embedding_model()

# Apply ANN tuning once at import so query-time _apply_ann_search_params and
# create_vector_index() defaults both honor config.toml. Safe no-op when the
# [indexing] section is absent or keys are missing (defaults are retained).
from src.vector_store import apply_indexing_config as _apply_indexing_config

_apply_indexing_config(INDEXING_CONFIG)
ASSET_DIR = _resolve_root_path(INGESTION_CONFIG["asset_dir"], default=DEFAULT_ASSET_DIR)


_INDEX_STORE_CACHE: dict = {}
_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_RECORDS_SNAPSHOT_CACHE: dict[str, tuple[str, tuple[list[dict[str, Any]], str, int]]] = {}


def _index_store(db_dir: Path | None = None):
    with _INDEX_CACHE_LOCK:
        resolved = str(db_dir or DB_DIR)
        store = _INDEX_STORE_CACHE.get(resolved)
        if store is None:
            store = default_store(resolved)
            _INDEX_STORE_CACHE[resolved] = store
        return store


# --- Categories ("split databases") -----------------------------------------
# Each category is an independent LanceDB working directory. General IS DB_DIR;
# custom categories live at DB_DIR/categories/<key>. The registry (category
# rows + per-source membership) is SQLite under DATA_DIR. Resolution goes
# through the module globals at call time so tests can isolate by patching
# DATA_DIR/DB_DIR.

def _category_store(data_dir: Path | None = None) -> CategoryStore:
    return CategoryStore(data_dir or DATA_DIR)


def _resolve_category_db_dir(key: str, *, anchor_db_dir: Path | None = None) -> Path:
    """Validate a client-supplied category key and resolve its index directory.

    An empty value (the default for every endpoint) means General and resolves
    to the anchor without touching the registry, so pre-category clients keep
    working unchanged. Malformed or unknown non-empty keys raise 400.
    """
    text = str(key or "").strip().lower()
    anchor = Path(anchor_db_dir or DB_DIR)
    if not text or text == GENERAL_CATEGORY_KEY:
        return category_db_dir(anchor, GENERAL_CATEGORY_KEY)
    normalized = normalize_category_key(text)
    if _category_store().get_category(normalized) is None:
        raise HTTPException(status_code=400, detail=f"Unknown category: {normalized}")
    return category_db_dir(anchor, normalized)


def _resolve_chat_categories(keys: list[str] | None, request: Request | None = None) -> list[dict[str, Any]]:
    """Resolve a chat request's category selection into category entries.

    Empty selection (or an explicit "all") searches every category the
    identity may see (permission-set scoped); selection order is preserved and
    duplicates collapsed; unknown keys fail the request rather than being
    silently dropped. A key outside the identity's permission set is a 403,
    not a silent narrowing.
    """
    entries = _category_store().list_categories(anchor_db_dir=DB_DIR)
    if request is not None:
        entries = _filter_category_entries(request, entries)
    requested = [str(value or "").strip().lower() for value in (keys or []) if str(value or "").strip()]
    if not requested or "all" in requested:
        return entries
    by_key = {str(entry["key"]): entry for entry in entries}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key in requested:
        if request is not None:
            _require_category_allowed(request, key)
        if key not in by_key:
            raise HTTPException(status_code=400, detail=f"Unknown category: {key}")
        if key not in seen:
            seen.add(key)
            selected.append(by_key[key])
    return selected


def _sanitize_upload_category(raw: Any) -> str:
    """Validated category key for upload options; '' means General.

    Lenient by design: an invalid or since-deleted category must not fail the
    upload (options are persisted into the registry and replayed by
    reprocess/recovery), it degrades to the default index with a warning.
    """
    text = str(raw or "").strip().lower()
    if not text or text == GENERAL_CATEGORY_KEY:
        return ""
    try:
        key = normalize_category_key(text)
    except ValueError:
        logger.warning("Ignoring invalid upload category %r; indexing into General.", raw)
        return ""
    if _category_store().get_category(key) is None:
        logger.warning("Ignoring unknown upload category %r; indexing into General.", key)
        return ""
    return key


def _all_index_db_dirs(anchor_db_dir: Path | None = None) -> list[Path]:
    """Every category index directory that may hold rows: the anchor plus any
    category subdirectory present on disk (the scan, not the registry, is the
    source of truth here so a delete sweeps leftovers too)."""
    anchor = Path(anchor_db_dir or DB_DIR)
    dirs = [anchor]
    custom_root = anchor / "categories"
    try:
        if custom_root.exists():
            dirs.extend(path for path in sorted(custom_root.iterdir()) if path.is_dir())
    except OSError:
        pass
    return dirs


def _background_worker_threads() -> int:
    return _positive_int(
        SERVER_CONFIG.get("background_worker_threads"),
        DEFAULT_BACKGROUND_WORKER_THREADS,
    )


def _bool_cli_value(value: Any) -> str:
    return "true" if _bool_value(value, False) else "false"


def _append_cli_option(command: list[str], name: str, value: Any) -> None:
    if value is None or value == "":
        return
    if isinstance(value, bool):
        value = _bool_cli_value(value)
    elif isinstance(value, (list, tuple)):
        value = ",".join(str(item) for item in value)
    command.extend([name, str(value)])


def _job_subprocess_env(worker_threads: int | None = None) -> dict[str, str]:
    env = os.environ.copy()
    thread_cap = (
        _positive_int(worker_threads, _background_worker_threads())
        if worker_threads
        else _background_worker_threads()
    )
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        current = env.get(key)
        try:
            current_value = int(current) if current is not None else thread_cap
        except ValueError:
            current_value = thread_cap
        env[key] = str(max(1, min(current_value, thread_cap)))
    return env


def _job_subprocess_creationflags() -> int:
    if os.name != "nt":
        return 0
    # CREATE_NEW_PROCESS_GROUP lets CTRL_BREAK reach the ingestion
    # subprocess's ProcessPoolExecutor workers on cancellation (they share
    # the console group); TerminateProcess -- what Popen.terminate() does on
    # Windows -- never reaches them and leaves orphans writing into the
    # shared processed_docs/.
    new_group = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    return new_group | int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000))


def _signal_subprocess_terminate(process: subprocess.Popen) -> None:
    """Best-effort first-phase stop signal for a pipeline subprocess.

    On Windows this raises CTRL_BREAK for the whole console group so the
    subprocess's worker children die with it; on POSIX it is a plain
    SIGTERM. Best-effort throughout -- the caller escalates to kill().
    """
    if os.name == "nt":
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            return
        except (OSError, ValueError):
            pass
    try:
        process.terminate()
    except OSError:
        pass


def _process_output_tail(result: subprocess.CompletedProcess[str], *, limit: int = 4000) -> str:
    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part and part.strip())
    if len(output) <= limit:
        return output
    return output[-limit:]


def _run_job_subprocess(
    command: list[str],
    *,
    worker_threads: int | None = None,
    cancel_event: threading.Event | None = None,
    log_callback: Callable[[str], None] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    kwargs: dict[str, Any] = {
        "cwd": ROOT_DIR,
        "env": _job_subprocess_env(worker_threads),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    creationflags = _job_subprocess_creationflags()
    if creationflags:
        kwargs["creationflags"] = creationflags
    if cancel_event is None:
        result = subprocess.run(command, **kwargs, check=False)
        if result.returncode == 0:
            return
        detail = _process_output_tail(result)
        command_text = " ".join(command)
        message = f"Background pipeline command failed with exit code {result.returncode}: {command_text}"
        if detail:
            message = f"{message}\n{detail}"
        raise RuntimeError(message)

    if cancel_event.is_set():
        raise JobCancelled("Job cancelled by user.")

    kwargs["stderr"] = subprocess.STDOUT

    process = subprocess.Popen(command, **kwargs)
    # Track the live subprocess so a graceful shutdown (e.g. update/restart)
    # can terminate it before the hard os._exit(0). Without this, an indexing
    # subprocess can orphan on a server restart and publish into a dead server.
    _register_child_subprocess(process)
    output_lines: list[str] = []
    reader_done = threading.Event()

    def read_output() -> None:
        from src.progress_protocol import parse_progress_line

        try:
            stream = process.stdout
            if stream is None:
                return
            for line in stream:
                text = str(line).rstrip()
                if not text:
                    continue
                # Structured progress lines are routed to the progress callback
                # and kept out of the human-readable log tail so the UI log
                # stays clean and the progress dict stays the single source of
                # truth for done/total/rate.
                if progress_callback is not None:
                    parsed = parse_progress_line(text)
                    if parsed is not None:
                        progress_callback(parsed)
                        continue
                output_lines.append(text)
                if len(output_lines) > JOB_LOG_TAIL_LINES:
                    del output_lines[: len(output_lines) - JOB_LOG_TAIL_LINES]
                if log_callback is not None:
                    log_callback(text)
        finally:
            reader_done.set()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    try:
        while True:
            returncode = process.poll()
            if returncode is not None:
                reader_done.wait(timeout=5)
                break
            if cancel_event.is_set():
                _signal_subprocess_terminate(process)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                reader_done.wait(timeout=5)
                raise JobCancelled("Job cancelled by user.")
            reader_done.wait(timeout=0.2)
    finally:
        _unregister_child_subprocess(process)

    stdout = "\n".join(output_lines)
    result = subprocess.CompletedProcess(command, process.returncode, stdout=stdout, stderr="")
    if result.returncode == 0:
        return
    detail = _process_output_tail(result)
    command_text = " ".join(command)
    message = f"Background pipeline command failed with exit code {result.returncode}: {command_text}"
    if detail:
        message = f"{message}\n{detail}"
    raise RuntimeError(message)


# Registry of currently-running pipeline subprocesses, so a graceful shutdown
# can terminate them instead of orphaning them across a hard os._exit.
_CHILD_SUBPROCESSES: set[subprocess.Popen] = set()
_CHILD_SUBPROCESS_LOCK = threading.Lock()


def _register_child_subprocess(process: subprocess.Popen) -> None:
    with _CHILD_SUBPROCESS_LOCK:
        _CHILD_SUBPROCESSES.add(process)


def _unregister_child_subprocess(process: subprocess.Popen) -> None:
    with _CHILD_SUBPROCESS_LOCK:
        _CHILD_SUBPROCESSES.discard(process)


def terminate_child_subprocesses(*, grace_seconds: float = 5.0) -> int:
    """Terminate all tracked pipeline subprocesses with a grace period.

    Called before a hard ``os._exit`` (e.g. on update/restart) so an indexing
    subprocess does not keep running and publish into a dead server. Returns
    the number of subprocesses a signal was sent to. Best-effort: a subprocess
    that ignores SIGTERM is killed after the grace period.
    """
    with _CHILD_SUBPROCESS_LOCK:
        processes = [p for p in _CHILD_SUBPROCESSES if p.poll() is None]
    if not processes:
        return 0
    for process in processes:
        _signal_subprocess_terminate(process)
    deadline = time.time() + max(0.0, grace_seconds)
    for process in processes:
        remaining = max(0.0, deadline - time.time())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        _unregister_child_subprocess(process)
    return len(processes)


def _staged_index_dir(live_db_dir: str | Path) -> Path:
    live_path = Path(live_db_dir)
    return live_path.parent / f".index_build_{uuid.uuid4().hex}"


# Checkpoint filename mirrored from local_vector_indexer.CHECKPOINT_FILENAME.
# Duplicated as a string literal (rather than imported) to avoid pulling the
# indexer module (and its heavy Docling/Ollama imports) into the web-app import
# graph. The two must stay in sync.
_STAGED_CHECKPOINT_FILENAME = ".index_build_checkpoint.json"


def _find_resumable_staged_dir(live_db_dir: str | Path) -> Path | None:
    """Return an existing staged build dir with a valid checkpoint, or None.

    A crash/OOM/kill mid-build leaves an orphaned ``.index_build_<hex>`` dir
    whose LanceDB rows + manifest checkpoint are intact. Reusing it (with
    ``--resume``) skips the already-completed files instead of restarting the
    whole multi-day build. A staged dir is resumable only if its checkpoint
    file exists and parses as JSON; the indexer re-validates the checkpoint's
    file set against the current inputs, so a stale-but-present checkpoint for
    a different corpus is safely rejected there.

    Picks the most recently modified candidate if several exist (unlikely; the
    build serializes via the index lock). Returns None when none qualify so the
    caller falls back to a fresh staged dir.
    """
    live_path = Path(live_db_dir)
    parent = live_path.parent
    if not parent.is_dir():
        return None
    candidates: list[Path] = []
    for entry in parent.iterdir():
        if not entry.is_dir():
            continue
        if not entry.name.startswith(".index_build_"):
            continue
        checkpoint = entry / _STAGED_CHECKPOINT_FILENAME
        if not checkpoint.exists():
            continue
        try:
            import json as _json

            data = _json.loads(checkpoint.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("completed_files"), list) and data.get("completed_files"):
            # An empty completed_files list means the build never finished its
            # first checkpoint interval, so there is nothing to resume -- the
            # indexer would restart the build from scratch anyway. Treating the
            # dir as non-resumable also lets _gc_staged_build_dirs reclaim it.
            candidates.append(entry)
    if not candidates:
        return None
    # Most recently modified wins (ties broken by name for determinism).
    def _mtime_key(path: Path) -> tuple[int, str]:
        try:
            return (path.stat().st_mtime_ns, path.name)
        except OSError:
            # Vanished between the listing and now (concurrent GC); sort first.
            return (0, path.name)

    candidates.sort(key=_mtime_key, reverse=True)
    return candidates[0]


# A staged dir with no resumable progress is only worth deleting once it is
# clearly abandoned; the grace window also keeps a just-created (pre-first-
# checkpoint) dir safe if the GC ever ran while a build was being set up.
STAGED_BUILD_GC_MIN_AGE_SECONDS = 600.0


def _staged_build_checkpoint(entry: Path) -> dict[str, Any] | None:
    """Parse a staged build dir's checkpoint; None when missing/corrupt/empty."""
    checkpoint = entry / _STAGED_CHECKPOINT_FILENAME
    if not checkpoint.exists():
        return None
    try:
        data = json.loads(checkpoint.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("completed_files"), list):
        return None
    if not data["completed_files"]:
        return None
    return data


_PRESERVE_COMPONENT_NAMES = ("index_overrides.json", "hashes")


def _repair_preserved_components(live_db_dir: str | Path) -> int:
    """Restore crash-orphaned ``.index_preserve_*`` aside dirs, then clean up.

    ``_publish_staged_index`` moves the live ``index_overrides.json`` and
    ``hashes/`` aside while it swaps a staged index in, then moves them back.
    A crash inside that window strands the ONLY copy of those components in
    the aside dir -- blindly GC-ing it (the old behavior) permanently dropped
    the index's overrides/hashes. At startup: move any component the live db
    is missing back into place; an aside dir whose components all already
    exist in the live db (the publish completed, only its cleanup died) is
    stale and safe to remove. Returns the number of aside dirs resolved.
    """
    parent = Path(live_db_dir).parent
    live_db = Path(live_db_dir)
    if not parent.is_dir():
        return 0
    resolved = 0
    try:
        candidates = [e for e in parent.iterdir() if e.is_dir() and e.name.startswith(".index_preserve_")]
    except OSError:
        return 0
    for aside in candidates:
        restored_any = False
        stale = True
        for component in _PRESERVE_COMPONENT_NAMES:
            aside_copy = aside / component
            live_component = live_db / component
            if not aside_copy.exists():
                continue
            if live_component.exists():
                continue  # live copy present; this aside copy is redundant
            # The live db is missing a component the aside dir holds: the
            # crash happened mid-publish. Restore it.
            try:
                live_db.mkdir(parents=True, exist_ok=True)
                shutil.move(str(aside_copy), str(live_component))
                restored_any = True
                logger.warning(
                    "Restored %s from crash-orphaned aside dir %s.", component, aside.name
                )
            except OSError:
                logger.exception(
                    "Could not restore %s from %s; leaving the aside dir in place.",
                    component, aside.name,
                )
                stale = False
        if restored_any or stale:
            try:
                shutil.rmtree(aside, ignore_errors=True)
                resolved += 1
            except OSError:
                pass
    return resolved


def _warn_stranded_rollover_dirs(live_db_dir: str | Path) -> int:
    """Log (but never delete) ``.index_rollover_*`` dirs from crashed swaps.

    A rollover dir holds the PREVIOUS live index at the moment a swap died.
    It may be the only recovery path for a partially-swapped live db, so it
    is never removed automatically; surface it loudly instead.
    """
    parent = Path(live_db_dir).parent
    if not parent.is_dir():
        return 0
    try:
        stranded = [e.name for e in parent.iterdir() if e.is_dir() and e.name.startswith(".index_rollover_")]
    except OSError:
        return 0
    for name in stranded:
        logger.warning(
            "Found %s from an interrupted index swap. The live db may be "
            "partially swapped; verify queries work, then delete the dir "
            "manually once confirmed.", name,
        )
    return len(stranded)


def _gc_staged_build_dirs(live_db_dir: str | Path, *, min_age_seconds: float = STAGED_BUILD_GC_MIN_AGE_SECONDS) -> int:
    """Delete abandoned staged index-build dirs, reclaiming their disk space.

    Every crash/OOM/kill before the first checkpointed file used to leave a
    ``.index_build_<hex>`` dir behind forever, each sized like a full index
    build (the live repo carried a 217MB one). Runs once at startup, before
    job recovery re-enqueues any builds, so no live build can be swept. A dir
    survives only when it holds a checkpoint with completed files -- i.e. real
    resumable work. ``.index_preserve_<hex>`` aside dirs are handled by
    :func:`_repair_preserved_components` (they can hold the only copy of the
    live overrides/hashes after a mid-publish crash) and are NOT deleted here;
    ``.index_rollover_<hex>`` dirs are only warned about (see
    :func:`_warn_stranded_rollover_dirs`).
    """
    parent = Path(live_db_dir).parent
    if not parent.is_dir():
        return 0
    now = time.time()
    removed = 0
    try:
        candidates = list(parent.iterdir())
    except OSError:
        return 0
    for entry in candidates:
        if not entry.is_dir():
            continue
        if not entry.name.startswith(".index_build_"):
            continue
        try:
            age = now - entry.stat().st_mtime
        except OSError:
            continue
        if age < min_age_seconds:
            continue
        if _staged_build_checkpoint(entry) is not None:
            # Resumable progress -- leave it for the next build to resume.
            continue
        logger.warning("Removing abandoned staged index dir %s (%.0f min old).", entry.name, age / 60.0)
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    return removed


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _publish_staged_index(staged_db_dir: str | Path, live_db_dir: str | Path) -> None:
    """Publish a staged index build over the live index.

    Thin wrapper over :func:`_swap_index_into` (move mode, with rollback) that
    adds the staged-build preconditions, the tight-disk refusal, and
    preservation of the live overrides/hashes when the staged build does not
    carry its own.
    """
    staged_db = Path(staged_db_dir)
    live_db = Path(live_db_dir)
    if not lancedb_path(staged_db).exists():
        raise RuntimeError(f"Indexing did not create a LanceDB directory at {lancedb_path(staged_db)}")
    if not (staged_db / INDEX_MANIFEST_FILENAME).exists():
        raise RuntimeError(f"Indexing did not create an index manifest at {staged_db / INDEX_MANIFEST_FILENAME}")

    live_db.mkdir(parents=True, exist_ok=True)
    # The publish is a same-filesystem rename, so it needs little free space,
    # but refuse outright if the target volume is critically full to avoid a
    # half-swapped live index on a tight disk.
    check_disk_space(live_db, 1)

    # The staged build only owns overrides/hashes when it produced them; one
    # that didn't must not drop the live ones. Move those components aside so
    # the swap cannot roll them away, then move them back afterwards.
    preserved: list[tuple[Path, Path]] = []
    aside_dir = live_db.parent / f".index_preserve_{uuid.uuid4().hex}"
    for staged_has, live_component in (
        (index_overrides_path(staged_db).exists(), index_overrides_path(live_db)),
        ((staged_db / "hashes").exists(), live_db / "hashes"),
    ):
        if not staged_has and live_component.exists():
            aside_dir.mkdir(parents=True, exist_ok=True)
            aside = aside_dir / live_component.name
            shutil.move(str(live_component), str(aside))
            preserved.append((aside, live_component))
    def _restore_preserved() -> bool:
        ok = True
        for aside, live_component in preserved:
            if not live_component.exists():
                try:
                    shutil.move(str(aside), str(live_component))
                except OSError:
                    # The aside copy is the ONLY remaining copy of this
                    # component; leave it on disk (repairable by
                    # _repair_preserved_components) instead of deleting it.
                    ok = False
                    logger.exception("Failed to restore preserved index component %s", live_component)
        return ok

    try:
        _swap_index_into(staged_db, live_db)
    finally:
        # Move overrides/hashes back whether the swap succeeded OR failed --
        # they belong to the live dir either way. Only clean the aside dir
        # when nothing was left behind.
        if _restore_preserved():
            _remove_path(aside_dir)


def index_backup_root(db_dir: str | Path) -> Path:
    return Path(db_dir) / LANCEDB_BACKUP_DIRNAME


def _index_backup_component_paths(db_dir: str | Path) -> list[Path]:
    base = Path(db_dir)
    overrides = index_overrides_path(base)
    return [lancedb_path(base), base / INDEX_MANIFEST_FILENAME, overrides, base / "hashes"]


def _backup_created_at_from_name(name: str) -> str:
    # Snapshot dir names are ``YYYYMMDD-HHMMSS-<hex>``. Parse the leading
    # timestamp back into an ISO-8601 string for display; fall back to the
    # raw name when the prefix does not match (manual/imported backups).
    match = re.match(r"^(\d{8})-(\d{6})", name)
    if not match:
        return name
    date_part, time_part = match.groups()
    try:
        parsed = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S")
    except ValueError:
        return name
    return parsed.replace(tzinfo=timezone.utc).isoformat(timespec="seconds")


def _backup_size_bytes(backup_dir: Path) -> int:
    total = 0
    for entry in backup_dir.rglob("*"):
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


def _invalidate_index_caches(db_dir: str | Path) -> None:
    raw = str(db_dir)
    resolved = str(Path(db_dir).resolve())
    with _INDEX_CACHE_LOCK:
        _INDEX_RECORDS_SNAPSHOT_CACHE.pop(resolved, None)
        # _index_store keys entries by the *unresolved* str(db_dir), so drop
        # both key forms: a relative/symlinked db_dir would otherwise miss
        # the resolved-only lookup and leave a stale store cached.
        for key in {raw, resolved}:
            store = _INDEX_STORE_CACHE.pop(key, None)
            if store is not None:
                store._invalidate_table()



def _snapshot_sort_key(path: Path) -> tuple[int, str]:
    """Sort snapshots newest-first by creation mtime, then name as a tiebreaker.

    Two backups created within the same wall-clock second share the timestamp
    prefix in their directory name, so lexicographic name ordering alone is not
    enough to recover creation order. The directory mtime is monotonic across
    freshly-created snapshots and disambiguates them.
    """
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    return (mtime, path.name)


def list_index_backups(db_dir: str | Path) -> list[dict[str, Any]]:
    """List LanceDB index backup snapshots under ``db/backups/`` (newest first)."""
    backup_root = index_backup_root(db_dir)
    if not backup_root.exists():
        return []
    children = sorted(
        (child for child in backup_root.iterdir() if child.is_dir()),
        key=_snapshot_sort_key,
        reverse=True,
    )
    entries: list[dict[str, Any]] = []
    for child in children:
        lancedb_dir = child / LANCEDB_DIRNAME
        manifest = child / INDEX_MANIFEST_FILENAME
        record_count: int | None
        try:
            store = default_store(child)
            record_count = store.count() if lancedb_dir.exists() else None
        except Exception:
            record_count = None
        entries.append(
            {
                "name": child.name,
                "created_at": _backup_created_at_from_name(child.name),
                "path": str(child),
                "lancedb_present": lancedb_dir.exists(),
                "manifest_present": manifest.exists(),
                "record_count": record_count,
                "size_bytes": _backup_size_bytes(child),
                "hardlinked": _backup_is_hardlinked(child),
            }
        )
    return entries


# Whether the filesystem supports hardlinks (probed once on first backup).
# None = not yet probed. If False, backups fall back to full copies.
_BACKUP_HARDLINKS_SUPPORTED: bool | None = None


def _hardlink_or_copy(src: str | Path, dst: str | Path) -> None:
    """Copy ``src`` to ``dst`` via hardlink, falling back to a full copy.

    Hardlinked snapshots share data blocks with the live index, so N backups
    cost ~1× the index size instead of ~N×. On filesystems that don't support
    hardlinks (or cross-device), this transparently falls back to ``shutil.copy2``.
    """
    global _BACKUP_HARDLINKS_SUPPORTED
    if _BACKUP_HARDLINKS_SUPPORTED is not False:
        try:
            os.link(src, dst)
            _BACKUP_HARDLINKS_SUPPORTED = True
            return
        except OSError:
            _BACKUP_HARDLINKS_SUPPORTED = False
    shutil.copy2(src, dst)


def _backup_is_hardlinked(snapshot_dir: Path) -> bool:
    """Check whether a snapshot's LanceDB files are hardlinked (st_nlink > 1).

    Probes the first regular file found under the snapshot's lancedb/ tree.
    Returns False if the snapshot is missing, empty, or its files are standalone.
    """
    lancedb_dir = snapshot_dir / LANCEDB_DIRNAME
    if not lancedb_dir.is_dir():
        return False
    for path in lancedb_dir.rglob("*"):
        if path.is_file():
            try:
                return path.stat().st_nlink > 1
            except OSError:
                return False
    return False


def create_index_backup(db_dir: str | Path) -> dict[str, Any]:
    """Snapshot the live LanceDB index, manifest, and overrides under ``db/backups/``.

    Backups older than ``LANCEDB_BACKUP_KEEP`` are pruned so disk usage stays
    bounded. Callers must hold the index-mutation guard (no active indexing) so
    the live table is not mid-write while it is copied.
    """
    resolved_db_dir = Path(db_dir)
    live_lancedb = lancedb_path(resolved_db_dir)
    if not live_lancedb.exists():
        raise FileNotFoundError(
            f"Nothing to back up: LanceDB directory not found at {live_lancedb}"
        )
    backup_root = index_backup_root(resolved_db_dir)
    backup_root.mkdir(parents=True, exist_ok=True)
    # Hardlinked snapshots share data blocks with the live index, so the actual
    # disk cost is near-zero (just inodes/metadata). But if the filesystem
    # doesn't support hardlinks, the fallback is a full copy -- require enough
    # free space for that worst case before starting.
    index_bytes = estimate_dir_bytes(live_lancedb)
    if index_bytes > 0 and _BACKUP_HARDLINKS_SUPPORTED is not False:
        # Hardlinks expected; only need a small metadata overhead.
        check_disk_space(backup_root, max(1, index_bytes // 1000))
    elif index_bytes > 0:
        check_disk_space(backup_root, index_bytes)
    with acquire_index_lock(resolved_db_dir):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        snapshot_dir = backup_root / f"{stamp}-{uuid.uuid4().hex[:6]}"
        snapshot_dir.mkdir(parents=True, exist_ok=False)

        components = _index_backup_component_paths(resolved_db_dir)
        try:
            for source in components:
                if not source.exists():
                    continue
                destination = snapshot_dir / source.name
                if source.is_dir():
                    shutil.copytree(source, destination, copy_function=_hardlink_or_copy)
                else:
                    _hardlink_or_copy(source, destination)
        except Exception:
            _remove_path(snapshot_dir)
            raise

        # If the fallback to copy2 happened (hardlinks unsupported), re-check
        # that the full copy actually fit -- a mid-copy exhaustion would have
        # raised above, but this is a belt-and-suspenders guard.
        if _BACKUP_HARDLINKS_SUPPORTED is False and index_bytes > 0:
            check_disk_space(backup_root, 1)

        _prune_index_backups(backup_root)
        _invalidate_index_caches(resolved_db_dir)
        snapshot_entries = list_index_backups(resolved_db_dir)
    hardlinked = _BACKUP_HARDLINKS_SUPPORTED is True and _backup_is_hardlinked(snapshot_dir)
    return next(
        (entry for entry in snapshot_entries if entry["name"] == snapshot_dir.name),
        {
            "name": snapshot_dir.name,
            "created_at": _backup_created_at_from_name(snapshot_dir.name),
            "path": str(snapshot_dir),
            "lancedb_present": True,
            "manifest_present": (snapshot_dir / INDEX_MANIFEST_FILENAME).exists(),
            "record_count": None,
            "size_bytes": _backup_size_bytes(snapshot_dir),
            "hardlinked": hardlinked,
        },
    )


def _prune_index_backups(backup_root: Path) -> None:
    if LANCEDB_BACKUP_KEEP <= 0:
        return
    snapshots = sorted(
        (child for child in backup_root.iterdir() if child.is_dir()),
        key=_snapshot_sort_key,
        reverse=True,
    )
    for stale in snapshots[LANCEDB_BACKUP_KEEP:]:
        _remove_path(stale)


def _swap_index_into(
    source_db_dir: str | Path,
    live_db_dir: str | Path,
    *,
    copy_mode: bool = False,
) -> None:
    """Swap the LanceDB/manifest/overrides from ``source`` into ``live``.

    The current live components are moved aside into a ``.index_rollover_<hex>``
    directory first so a failed swap can roll back, mirroring the safe-swap logic
    already used by ``_publish_staged_index``. Live-only overrides/hashes (the
    source has none) are preserved aside instead of being rolled away, so
    restoring an older snapshot never drops edits made after it.

    When ``copy_mode`` is False (the default for staged builds), the source
    components are *moved* (renamed) into place -- atomic and cheap. When
    ``copy_mode`` is True (used by restore from a hardlinked backup), the source
    components are *copied* instead so the backup's shared inodes are not renamed
    away (which would break other snapshots that hardlink the same data).
    """
    source_db = Path(source_db_dir)
    live_db = Path(live_db_dir)
    source_components = _index_backup_component_paths(source_db)
    live_components = _index_backup_component_paths(live_db)

    live_db.mkdir(parents=True, exist_ok=True)
    with acquire_index_lock(live_db):
        # Live components the source does not carry must survive the swap:
        # rolling them into the rollover dir (which is deleted on success)
        # would silently drop manual edits / hash sidecars created after the
        # snapshot being restored. Park them aside instead and move them back
        # afterwards -- the same scheme _publish_staged_index uses. Crash
        # recovery for the aside dirs is _repair_preserved_components.
        preserved: list[tuple[Path, Path]] = []
        aside_dir = live_db.parent / f".index_preserve_{uuid.uuid4().hex}"
        for source_component, live_component in zip(source_components, live_components):
            source_has = source_component.exists()
            if (
                live_component.name in _PRESERVE_COMPONENT_NAMES
                and not source_has
                and live_component.exists()
            ):
                aside_dir.mkdir(parents=True, exist_ok=True)
                aside = aside_dir / live_component.name
                shutil.move(str(live_component), str(aside))
                preserved.append((aside, live_component))

        rollover = live_db.parent / f".index_rollover_{uuid.uuid4().hex}"
        rollover.mkdir(parents=True, exist_ok=False)
        rollover_targets = [rollover / component.name for component in live_components]
        def _restore_preserved_components() -> None:
            for aside, live_component in preserved:
                if not live_component.exists() and aside.exists():
                    try:
                        shutil.move(str(aside), str(live_component))
                    except OSError:
                        # Aside holds the ONLY copy; leave it on disk for
                        # _repair_preserved_components rather than raise (and
                        # never let the finally below delete it).
                        logger.exception("Failed to restore preserved index component %s", live_component)

        try:
            for live_component, rollover_target in zip(live_components, rollover_targets):
                if live_component.exists():
                    shutil.move(str(live_component), str(rollover_target))
            for source_component, live_component in zip(source_components, live_components):
                if source_component.exists():
                    if copy_mode:
                        # Copy (not move) so the backup snapshot's hardlinked
                        # inodes stay intact for other snapshots / future restores.
                        if source_component.is_dir():
                            shutil.copytree(source_component, live_component, copy_function=shutil.copy2)
                        else:
                            shutil.copy2(source_component, live_component)
                    else:
                        shutil.move(str(source_component), str(live_component))
            _restore_preserved_components()
        except Exception:
            for live_component, rollover_target in zip(live_components, rollover_targets):
                _remove_path(live_component)
                if rollover_target.exists():
                    shutil.move(str(rollover_target), str(live_component))
            _restore_preserved_components()
            _remove_path(rollover)
            raise
        finally:
            _remove_path(rollover)
            # Only drop the aside dir when every preserved component made it
            # back to the live dir; otherwise it holds the only surviving copy.
            if all(live_component.exists() for _aside, live_component in preserved):
                _remove_path(aside_dir)
            else:
                logger.warning(
                    "Preserved index components remain in %s; leaving them for repair.", aside_dir
                )

        _invalidate_index_caches(live_db)


def restore_index_from_backup(db_dir: str | Path, backup_name: str) -> dict[str, Any]:
    """Restore a named backup snapshot over the live LanceDB index.

    A one-shot backup of the current live index is taken first into
    ``db/backups/`` so a bad restore is itself recoverable. ``backup_name`` is
    validated to be a bare directory name under the backup root to prevent path
    traversal.
    """
    resolved_db_dir = Path(db_dir)
    raw_name = str(backup_name or "").strip()
    # Reject anything that is not a bare directory name. Path separators (in
    # either direction), drive letters, parent traversal, and absolute paths are
    # all blocked so ``backup_root / name`` cannot escape the backup directory.
    if (
        not raw_name
        or raw_name in {".", ".."}
        or "/" in raw_name
        or "\\" in raw_name
        or ":" in raw_name
        or Path(raw_name).is_absolute()
    ):
        raise ValueError("Invalid backup name.")
    name = raw_name
    backup_root = index_backup_root(resolved_db_dir)
    snapshot_dir = backup_root / name
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(f"Backup not found: {name}")
    backup_lancedb = snapshot_dir / LANCEDB_DIRNAME
    if not backup_lancedb.exists():
        raise FileNotFoundError(f"Backup is missing its LanceDB directory: {name}")

    safety_backup = None
    if lancedb_path(resolved_db_dir).exists():
        try:
            safety_backup = create_index_backup(resolved_db_dir)
        except Exception:
            safety_backup = None

    # If the backup snapshot is hardlinked (shares inodes with the live index or
    # other snapshots), restore must COPY rather than MOVE -- otherwise renaming
    # the shared inodes would break the backup and any other snapshots that
    # reference the same data blocks.
    hardlinked_source = _backup_is_hardlinked(snapshot_dir)
    _swap_index_into(snapshot_dir, resolved_db_dir, copy_mode=hardlinked_source)
    return {
        "restored": True,
        "backup_name": name,
        "safety_backup": safety_backup,
    }


def _index_mutation_blocker() -> str:
    summary = job_queue.summary()
    if summary.get("indexing_job_ids"):
        return "Index edits are disabled while indexing is running. Try again after the job finishes."
    return ""


def _ensure_index_mutation_allowed() -> None:
    """Raise 409 when an indexing job blocks index mutations."""
    blocker = _index_mutation_blocker()
    if blocker:
        raise HTTPException(status_code=409, detail=blocker)


def _asset_url(asset_id: str) -> str:
    encoded = urllib.parse.quote(str(asset_id or ""), safe="")
    return f"/api/assets/{encoded}" if encoded else ""


def _with_index_assets(row: dict[str, Any], *, asset_store: Any | None = None) -> dict[str, Any]:
    item = dict(row)
    content = str(item.get("content") or "")
    if "[Image Asset:" not in content:
        return item
    if asset_store is None:
        from src.asset_store import ImageAssetStore

        asset_store = ImageAssetStore(ASSET_DIR)
    assets = asset_store.assets_for_text(content, url_for=_asset_url)
    if assets:
        item["assets"] = assets
    return item


def _with_index_assets_for_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not any("[Image Asset:" in str(row.get("content") or "") for row in rows):
        return rows

    from src.asset_store import ImageAssetStore

    asset_store = ImageAssetStore(ASSET_DIR)
    return [_with_index_assets(row, asset_store=asset_store) for row in rows]


def _with_index_override_metadata_for_rows(
    rows: list[dict[str, Any]],
    *,
    db_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if not rows:
        return rows
    try:
        edited_ids = edited_record_ids(Path(db_dir or DB_DIR))
    except Exception:
        edited_ids = set()
    if not edited_ids:
        return rows
    marked: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if str(item.get("id") or "") in edited_ids:
            item["edited"] = True
        marked.append(item)
    return marked


def _git_target_valid(value: str) -> bool:
    if not value or value.startswith(("-", "/", "\\")):
        return False
    if value.endswith(("/", ".", ".lock")):
        return False
    if ".." in value or "@{" in value or "\\" in value:
        return False
    return re.fullmatch(r"[A-Za-z0-9._/-]+", value) is not None


def _run_git(args: list[str], *, timeout: float = GIT_TIMEOUT_SECONDS) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _git_failure_message(args: list[str], result: subprocess.CompletedProcess[str]) -> str:
    detail = (result.stderr or result.stdout or "").strip()
    if detail:
        return detail
    return f"git {' '.join(args)} failed with exit code {result.returncode}"


def _git_output(args: list[str], *, timeout: float = GIT_TIMEOUT_SECONDS) -> str:
    result = _run_git(args, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(_git_failure_message(args, result))
    return result.stdout.strip()


def _git_is_ancestor(ancestor_sha: str, descendant_sha: str) -> bool:
    result = _run_git(["merge-base", "--is-ancestor", ancestor_sha, descendant_sha])
    if result.returncode in {0, 1}:
        return result.returncode == 0
    raise RuntimeError(_git_failure_message(["merge-base", "--is-ancestor", ancestor_sha, descendant_sha], result))


def _update_target() -> tuple[str, str]:
    return str(SERVER_CONFIG["update_remote"]), str(SERVER_CONFIG["update_branch"])


def _update_response(
    *,
    state: str,
    message: str,
    current_sha: str = "",
    latest_sha: str = "",
    current_branch: str = "",
    can_update: bool = False,
) -> dict[str, Any]:
    remote, branch = _update_target()
    return {
        "state": state,
        "can_update": can_update,
        "current_sha": current_sha,
        "latest_sha": latest_sha,
        "current_branch": current_branch,
        "target_remote": remote,
        "target_branch": branch,
        "message": message,
    }


def _active_update_blocker() -> str:
    summary = job_queue.summary()
    if int(summary.get("active_query_count") or 0) > 0:
        return "An active chat query is running. Try updating after it finishes."
    if summary.get("running_job_ids"):
        return "An ingestion or indexing job is running. Try updating after it finishes."
    if int(summary.get("queued_count") or 0) > 0:
        return "Queued ingestion or indexing work is pending. Try updating after the queue finishes."
    return ""


def get_update_status(*, fetch: bool = True) -> dict[str, Any]:
    remote, branch = _update_target()
    current_branch = ""
    current_sha = ""
    latest_sha = ""

    if not _git_target_valid(remote) or not _git_target_valid(branch):
        return _update_response(
            state="blocked",
            message="Update remote or branch contains unsupported characters.",
        )

    try:
        current_branch = _git_output(["branch", "--show-current"])
        current_sha = _git_output(["rev-parse", "HEAD"])

        if current_branch != branch:
            return _update_response(
                state="blocked",
                current_branch=current_branch,
                current_sha=current_sha,
                message=f"Auto-update is configured for {remote}/{branch}, but the server is running {current_branch or 'detached HEAD'}.",
            )

        dirty = _git_output(["status", "--porcelain", "--untracked-files=no"])
        if dirty:
            return _update_response(
                state="blocked",
                current_branch=current_branch,
                current_sha=current_sha,
                message="Tracked files have local changes. Commit or stash them before updating.",
            )

        blocker = _active_update_blocker()
        if blocker:
            return _update_response(
                state="blocked",
                current_branch=current_branch,
                current_sha=current_sha,
                message=blocker,
            )

        remote_ref = f"refs/remotes/{remote}/{branch}"
        if fetch:
            refspec = f"+refs/heads/{branch}:{remote_ref}"
            fetch_result = _run_git(["fetch", "--quiet", remote, refspec])
            if fetch_result.returncode != 0:
                return _update_response(
                    state="error",
                    current_branch=current_branch,
                    current_sha=current_sha,
                    message=f"Unable to fetch {remote}/{branch}: {_git_failure_message(['fetch', remote, branch], fetch_result)}",
                )

        latest_sha = _git_output(["rev-parse", "--verify", remote_ref])
        if current_sha == latest_sha:
            return _update_response(
                state="current",
                current_branch=current_branch,
                current_sha=current_sha,
                latest_sha=latest_sha,
                message=f"Already on the latest {remote}/{branch} commit.",
            )

        if _git_is_ancestor(current_sha, latest_sha):
            return _update_response(
                state="available",
                can_update=True,
                current_branch=current_branch,
                current_sha=current_sha,
                latest_sha=latest_sha,
                message=f"Update available from {current_sha[:7]} to {latest_sha[:7]}.",
            )

        if _git_is_ancestor(latest_sha, current_sha):
            return _update_response(
                state="current",
                current_branch=current_branch,
                current_sha=current_sha,
                latest_sha=latest_sha,
                message=f"Local {branch} is ahead of {remote}/{branch}; no update is required.",
            )

        return _update_response(
            state="blocked",
            current_branch=current_branch,
            current_sha=current_sha,
            latest_sha=latest_sha,
            message=f"Local {branch} and {remote}/{branch} have diverged. Resolve Git history manually.",
        )
    except subprocess.TimeoutExpired:
        return _update_response(
            state="error",
            current_branch=current_branch,
            current_sha=current_sha,
            latest_sha=latest_sha,
            message="Timed out while checking for updates.",
        )
    except Exception as exc:
        return _update_response(
            state="error",
            current_branch=current_branch,
            current_sha=current_sha,
            latest_sha=latest_sha,
            message=str(exc),
        )


def _is_loopback_host(host: str | None) -> bool:
    value = str(host or "").strip().lower()
    if value == "localhost":
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def _is_unspecified_host(host: str | None) -> bool:
    value = str(host or "").strip().lower()
    if value in {"", "*"}:
        return True
    try:
        return ipaddress.ip_address(value).is_unspecified
    except ValueError:
        return False


def _is_configured_bind_host(host: str | None) -> bool:
    bind_host = str(SERVER_CONFIG.get("host") or "").strip().lower()
    if _is_unspecified_host(bind_host):
        return False

    value = str(host or "").strip().lower()
    if value == bind_host:
        return True

    try:
        return ipaddress.ip_address(value) == ipaddress.ip_address(bind_host)
    except ValueError:
        return False


def _is_local_update_host(host: str | None) -> bool:
    return _is_loopback_host(host) or _is_configured_bind_host(host)


def _require_local_update_request(request: Request) -> None:
    client_host = request.client.host if request.client else ""
    if not _is_local_update_host(client_host):
        raise HTTPException(status_code=403, detail="Updates can only be started from the local machine.")


def _spawn_restart_helper(*, old_pid: int, host: str, port: int) -> None:
    command = [
        sys.executable,
        "-m",
        "src.restart_server",
        "--root",
        str(ROOT_DIR),
        "--old-pid",
        str(old_pid),
        "--host",
        host,
        "--port",
        str(port),
        "--app",
        "src.web_app:app",
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess,
            "CREATE_NEW_PROCESS_GROUP",
            0,
        )
    subprocess.Popen(
        command,
        cwd=ROOT_DIR,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=creationflags,
    )


def _schedule_process_exit(delay_seconds: float = 0.5) -> None:
    def _exit_with_cleanup() -> None:
        # Finalize active jobs BEFORE the hard exit (this path bypasses the
        # lifespan's shutdown section): the post-update boot must not treat the
        # restart as a crash and resurrect this run as "recovered" indexing.
        try:
            job_queue.shutdown_finalize()
        except Exception:
            pass
        # Terminate any in-flight pipeline subprocess before the hard exit so an
        # indexing job does not orphan and publish into a dead/restarting server.
        try:
            terminate_child_subprocesses(grace_seconds=5.0)
        except Exception:
            pass
        os._exit(0)

    timer = threading.Timer(delay_seconds, _exit_with_cleanup)
    timer.daemon = True
    timer.start()


def apply_available_update() -> dict[str, Any]:
    status = get_update_status(fetch=True)
    if not status.get("can_update"):
        raise HTTPException(status_code=409, detail=status)

    remote = str(status["target_remote"])
    branch = str(status["target_branch"])
    previous_sha = str(status["current_sha"])

    pull_result = _run_git(["pull", "--ff-only", remote, branch], timeout=GIT_PULL_TIMEOUT_SECONDS)
    if pull_result.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=_update_response(
                state="error",
                current_branch=str(status.get("current_branch") or ""),
                current_sha=previous_sha,
                latest_sha=str(status.get("latest_sha") or ""),
                message=f"Unable to pull {remote}/{branch}: {_git_failure_message(['pull', '--ff-only', remote, branch], pull_result)}",
            ),
        )

    current_sha = _git_output(["rev-parse", "HEAD"])
    _spawn_restart_helper(
        old_pid=os.getpid(),
        host=str(SERVER_CONFIG["host"]),
        port=int(SERVER_CONFIG["port"]),
    )
    return {
        "state": "restarting",
        "previous_sha": previous_sha,
        "current_sha": current_sha,
        "target_remote": remote,
        "target_branch": branch,
        "message": f"Updated to {current_sha[:7]}. Restarting server.",
    }


def list_index_rows(
    *,
    offset: int = 0,
    limit: int = 50,
    search: str = "",
    db_dir: Path | None = None,
) -> dict[str, Any]:
    offset = max(0, int(offset))
    limit = min(max(1, int(limit)), 200)
    with INDEX_LOCK:
        payload = _index_store(db_dir).list_records(offset=offset, limit=limit, search=search)
    rows = _with_index_override_metadata_for_rows(list(payload.get("rows") or []), db_dir=db_dir)
    payload["rows"] = _with_index_assets_for_rows(rows)
    return payload


def _index_records_snapshot(db_dir: Path | None = None) -> tuple[list[dict[str, Any]], str, int]:
    resolved_db_dir = Path(db_dir or DB_DIR)
    store = _index_store(resolved_db_dir)
    if not store.exists():
        raise FileNotFoundError(f"LanceDB table not found at {lancedb_path(resolved_db_dir) / 'chunks'}")
    cache_key = str(resolved_db_dir.resolve())
    signature = _file_signature(
        store.table_version_hint_path(),
        resolved_db_dir / INDEX_MANIFEST_FILENAME,
        index_overrides_path(resolved_db_dir),
    )
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_RECORDS_SNAPSHOT_CACHE.get(cache_key)
        if cached is not None and cached[0] == signature:
            rows, model, dim = cached[1]
            return [dict(row) for row in rows], model, dim
    count = store.count()
    # Guard the whole-index materialization. Above the cap this would hold
    # every row (including full chunk text) in process memory and OOM at scale.
    # Hierarchy/child callers degrade to a paginated/paged response instead.
    if count > INDEX_SNAPSHOT_MAX_ROWS:
        raise _IndexSnapshotTooLargeError(count, INDEX_SNAPSHOT_MAX_ROWS)
    if count <= 0:
        model, dim = store.metadata()
        result = ([], model, dim)
        with _INDEX_CACHE_LOCK:
            _INDEX_RECORDS_SNAPSHOT_CACHE[cache_key] = (signature, result)
        return result
    payload = store.list_records(offset=0, limit=count, search="")
    result = (
        list(payload.get("rows") or []),
        str(payload.get("embedding_model") or CONFIGURED_EMBEDDING_MODEL),
        int(payload.get("embedding_dim") or DEFAULT_EMBEDDING_DIM),
    )
    with _INDEX_CACHE_LOCK:
        _INDEX_RECORDS_SNAPSHOT_CACHE[cache_key] = (signature, result)
    return [dict(row) for row in result[0]], result[1], result[2]


class _IndexSnapshotTooLargeError(Exception):
    """Raised when the index is too large to materialize for the hierarchy view.

    The hierarchy/child-row views build an in-memory tree of every record; at
    millions of chunks this OOMs. Callers catch this and return a degraded
    response that points the client at the paginated flat list instead.
    """

    def __init__(self, count: int, cap: int) -> None:
        super().__init__(
            f"Index has {count} records, exceeding the in-memory hierarchy cap of {cap}. "
            "Use the paginated flat list view."
        )
        self.count = count
        self.cap = cap


def _is_index_summary(row: dict[str, Any]) -> bool:
    return str(row.get("node_type") or "chunk") in INDEX_SUMMARY_NODE_TYPES


def _index_top_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    doc_summaries = [row for row in rows if str(row.get("node_type") or "") == "document_summary"]
    if doc_summaries:
        return doc_summaries

    summary_ids = {str(row.get("id") or "") for row in rows if _is_index_summary(row)}
    root_summaries = [
        row
        for row in rows
        if _is_index_summary(row) and str(row.get("parent_id") or "") not in summary_ids
    ]
    if root_summaries:
        return root_summaries

    root_chunks = [row for row in rows if not str(row.get("parent_id") or "")]
    return root_chunks or rows


def _index_descends_from(row: dict[str, Any], parent_id: str, by_id: dict[str, dict[str, Any]]) -> bool:
    current_id = str(row.get("parent_id") or "")
    seen: set[str] = set()
    while current_id and current_id not in seen:
        if current_id == parent_id:
            return True
        seen.add(current_id)
        current_id = str(by_id.get(current_id, {}).get("parent_id") or "")
    return False


def _index_child_candidates(
    parent: dict[str, Any],
    rows: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    parent_id = str(parent.get("id") or "")
    if not parent_id:
        return []

    if str(parent.get("node_type") or "") == "document_summary":
        doc_id = str(parent.get("doc_id") or "")
        return [
            row
            for row in rows
            if str(row.get("id") or "") != parent_id
            and str(row.get("doc_id") or "") == doc_id
        ]

    return [
        row
        for row in rows
        if str(row.get("id") or "") != parent_id
        and _index_descends_from(row, parent_id, by_id)
    ]


def _index_children_by_parent(
    rows: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group every row under each parent it can belong to, in one pass.

    Equivalent to calling :func:`_index_child_candidates` for every candidate
    parent, but O(N x depth) once instead of O(top_rows x N): when the index
    has no document summaries, the fallback makes EVERY row a top row and the
    per-parent scans degenerated to a quadratic sweep over up to the full
    snapshot per request.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    seen_by_parent: dict[str, set[str]] = {}

    def _add(parent_id: str, row: dict[str, Any], row_id: str) -> None:
        # A row can reach the same parent through both routes (the doc summary
        # is usually the root of the parent chain); keep it once, matching the
        # old per-parent branch behavior.
        if not parent_id or parent_id == row_id:
            return
        seen = seen_by_parent.setdefault(parent_id, set())
        if row_id in seen:
            return
        seen.add(row_id)
        grouped.setdefault(parent_id, []).append(row)

    doc_summary_by_doc: dict[str, str] = {}
    for row in rows:
        if str(row.get("node_type") or "") == "document_summary":
            doc_id = str(row.get("doc_id") or "")
            if doc_id:
                doc_summary_by_doc[doc_id] = str(row.get("id") or "")

    for row in rows:
        row_id = str(row.get("id") or "")
        # Document-summary children: every row sharing the summary's doc_id.
        doc_id = str(row.get("doc_id") or "")
        if doc_id:
            summary_id = doc_summary_by_doc.get(doc_id)
            if summary_id:
                _add(summary_id, row, row_id)
        # Section/chunk children: every row whose parent chain contains the
        # parent id (cycle-guarded, same walk as _index_descends_from).
        seen: set[str] = set()
        current_id = str(row.get("parent_id") or "")
        while current_id and current_id not in seen:
            _add(current_id, row, row_id)
            seen.add(current_id)
            current_id = str(by_id.get(current_id, {}).get("parent_id") or "")
    return grouped


def _index_section_depth(row: dict[str, Any], parent: dict[str, Any]) -> int:
    parent_parts = [part.strip() for part in str(parent.get("section_path") or "").split(">") if part.strip()]
    row_parts = [part.strip() for part in str(row.get("section_path") or "").split(">") if part.strip()]
    if parent_parts and row_parts[: len(parent_parts)] == parent_parts:
        return max(1, len(row_parts) - len(parent_parts))
    return 1


def _index_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    node_type = str(row.get("node_type") or "chunk")
    node_order = {"document_summary": 0, "section_summary": 1, "chunk": 2}.get(node_type, 3)
    chunk_index = row.get("chunk_index")
    try:
        chunk_number = int(chunk_index)
    except (TypeError, ValueError):
        chunk_number = -1
    return (
        str(row.get("source_pdf_name") or row.get("file_path") or ""),
        str(row.get("section_path") or ""),
        node_order,
        chunk_number,
        str(row.get("id") or ""),
    )


def _with_index_hierarchy_metadata(
    row: dict[str, Any],
    *,
    children: list[dict[str, Any]],
    parent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item = dict(row)
    item["child_count"] = len(children)
    item["summary_count"] = sum(1 for child in children if _is_index_summary(child))
    item["detail_count"] = sum(1 for child in children if str(child.get("node_type") or "") == "chunk")
    item["node_level"] = 0 if parent is None else min(_index_section_depth(row, parent), 6)
    return item


def list_index_summary_rows(
    *,
    offset: int = 0,
    limit: int = 20,
    search: str = "",
    db_dir: Path | None = None,
) -> dict[str, Any]:
    offset = max(0, int(offset))
    raw_limit = int(limit)
    if raw_limit <= 0:
        # The UI's opt-in "All" mode: serve a large bounded page instead of the
        # entire hierarchy (which ships full chunk text per row).
        resolved_limit: int | None = INDEX_SUMMARIES_MAX_PAGE_SIZE
    else:
        resolved_limit = min(max(1, raw_limit), 200)
    query = str(search or "").strip()

    try:
        with INDEX_LOCK:
            rows, embedding_model, embedding_dim = _index_records_snapshot(db_dir)
    except _IndexSnapshotTooLargeError as exc:
        # Index too large to build an in-memory tree: degrade to a paginated
        # flat-list view with the same pagination envelope. The frontend treats
        # this the same as a normal page but renders rows flat instead of as a
        # collapsible hierarchy.
        payload = list_index_rows(offset=offset, limit=resolved_limit or 50, search=search, db_dir=db_dir)
        payload["view"] = "flat"
        payload["degraded"] = True
        payload["degraded_reason"] = str(exc)
        return payload

    by_id = {str(row.get("id") or ""): row for row in rows if row.get("id")}
    children_by_parent = _index_children_by_parent(rows, by_id)
    top_rows = _index_top_summary_rows(rows)
    if query:
        top_rows = [
            row
            for row in top_rows
            if record_matches(row, query)
            or any(
                record_matches(child, query)
                for child in children_by_parent.get(str(row.get("id") or ""), [])
            )
        ]
    top_rows = sorted(top_rows, key=_index_sort_key)
    page = _page_slice(top_rows, offset=offset, limit=resolved_limit, cap=INDEX_SUMMARIES_MAX_PAGE_SIZE)
    page_rows = [
        _with_index_hierarchy_metadata(
            row,
            children=[
                child
                for child in children_by_parent.get(str(row.get("id") or ""), [])
                if not query or record_matches(child, query)
            ],
        )
        for row in page["rows"]
    ]
    page_rows = _with_index_override_metadata_for_rows(page_rows, db_dir=db_dir)
    page_rows = _with_index_assets_for_rows(page_rows)
    return {
        "offset": page["offset"],
        "limit": page["limit"],
        "total": page["total"],
        "rows": page_rows,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "view": "hierarchy",
    }


def list_index_child_rows(
    *,
    parent_id: str,
    offset: int = 0,
    limit: int = INDEX_CHILD_DEFAULT_LIMIT,
    search: str = "",
    db_dir: Path | None = None,
) -> dict[str, Any]:
    parent_id = str(parent_id or "").strip()
    if not parent_id:
        raise KeyError(parent_id)
    offset = max(0, int(offset))
    resolved_limit = min(max(1, int(limit)), INDEX_CHILD_MAX_LIMIT)
    query = str(search or "").strip()

    try:
        with INDEX_LOCK:
            rows, embedding_model, embedding_dim = _index_records_snapshot(db_dir)
    except _IndexSnapshotTooLargeError:
        # Index too large for the in-memory tree: fetch the parent and its
        # children directly from the store (server-side filtered query) so the
        # child view still works without materializing the whole index.
        return _list_index_child_rows_degraded(
            parent_id=parent_id,
            offset=offset,
            limit=resolved_limit,
            search=query,
            db_dir=db_dir,
        )

    by_id = {str(row.get("id") or ""): row for row in rows if row.get("id")}
    parent = by_id.get(parent_id)
    if parent is None:
        raise KeyError(parent_id)

    children = _index_child_candidates(parent, rows, by_id)
    if query:
        children = [row for row in children if record_matches(row, query)]
    children = sorted(children, key=_index_sort_key)
    page = _page_slice(children, offset=offset, limit=resolved_limit, cap=INDEX_CHILD_MAX_LIMIT)
    return {
        "parent_id": parent_id,
        "offset": page["offset"],
        "limit": page["limit"],
        "total": page["total"],
        "rows": _with_index_assets_for_rows(_with_index_override_metadata_for_rows([
            _with_index_hierarchy_metadata(row, children=[], parent=parent)
            for row in page["rows"]
        ], db_dir=db_dir)),
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "view": "hierarchy_children",
    }


def _list_index_child_rows_degraded(
    *,
    parent_id: str,
    offset: int,
    limit: int,
    search: str,
    db_dir: Path | None = None,
) -> dict[str, Any]:
    """Server-side child lookup for oversized indexes (no full materialization).

    Fetches the parent record then its children via LanceDB ``_where`` filters
    on ``parent_id`` / ``doc_id``, paged in Python after the server-side fetch.
    Caps the fetch at ``INDEX_CHILD_MAX_LIMIT`` * 4 to bound memory.
    """
    store = _index_store(db_dir)
    with INDEX_LOCK:
        try:
            parent = store.get_record(parent_id)
        except KeyError:
            raise
        except Exception as exc:
            # A store failure (locked/corrupt table) is not "record not
            # found"; surface the real error instead of a misleading 404.
            raise HTTPException(
                status_code=503,
                detail=f"Index store error while fetching parent {parent_id}: {exc}",
            ) from exc
        try:
            model, dim = store.metadata()
            # Fetch children server-side. Use a generous fetch cap then page in Python.
            fetch_cap = max(limit * 4, INDEX_CHILD_MAX_LIMIT)
            children = store.child_chunks(parent, limit=fetch_cap)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Index store error while fetching children of {parent_id}: {exc}",
            ) from exc
    if len(children) >= fetch_cap:
        # The fetch cap can truncate a document with more children than the
        # cap; report it so the UI knows `total` is a lower bound.
        logger.warning(
            "Degraded child fetch hit its cap (%d) for parent %s; results are truncated.",
            fetch_cap, parent_id,
        )
    if search:
        children = [row for row in children if record_matches(row, search)]
    children = sorted(children, key=_index_sort_key)
    page = _page_slice(children, offset=offset, limit=limit, cap=INDEX_CHILD_MAX_LIMIT)
    return {
        "parent_id": parent_id,
        "offset": page["offset"],
        "limit": page["limit"],
        "total": page["total"],
        "rows": _with_index_assets_for_rows(_with_index_override_metadata_for_rows([
            _with_index_hierarchy_metadata(row, children=[], parent=parent)
            for row in page["rows"]
        ], db_dir=db_dir)),
        "embedding_model": model,
        "embedding_dim": dim,
        "view": "hierarchy_children",
        "degraded": True,
    }


def _index_stream_batch_size(value: int) -> int:
    return min(max(1, int(value)), INDEX_STREAM_MAX_BATCH_SIZE)


def iter_index_row_events(
    *,
    batch_size: int = INDEX_STREAM_DEFAULT_BATCH_SIZE,
    search: str = "",
    db_dir: Path | None = None,
) -> Iterator[dict[str, Any]]:
    batch_size = _index_stream_batch_size(batch_size)
    search = str(search or "")
    store = _index_store(db_dir)
    if not store.exists():
        raise FileNotFoundError(f"LanceDB table not found at {lancedb_path(db_dir or DB_DIR) / 'chunks'}")

    total = None if search else store.count()
    embedding_model, embedding_dim = store.metadata()
    yield {
        "type": "metadata",
        "batch_size": batch_size,
        "total": total,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
    }

    received = 0
    for rows in store.iter_record_batches(
        batch_size=batch_size,
        search=search,
        workers=INDEX_STREAM_WORKERS,
    ):
        received += len(rows)
        yield {
            "type": "rows",
            "rows": _with_index_assets_for_rows(_with_index_override_metadata_for_rows(rows, db_dir=db_dir)),
            "received": received,
        }

    yield {
        "type": "done",
        "received": received,
        "total": received if search else total,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
    }


def update_index_record(
    *,
    record_id: str,
    content: str,
    embedding_model: str | None = None,
    embedding_batch_size: int | None = None,
    embedding_timeout: float | None = None,
    db_dir: Path | None = None,
) -> dict[str, Any]:
    if not content.strip():
        raise ValueError("Record content cannot be empty.")

    resolved_db_dir = Path(db_dir or DB_DIR)
    with INDEX_LOCK:
        store = _index_store(resolved_db_dir)
        record = store.get_record(record_id)
    model = embedding_model or record.get("embedding_model") or CONFIGURED_EMBEDDING_MODEL
    embedding_dim = int(record.get("embedding_dim") or len(record.get("vector") or []) or DEFAULT_EMBEDDING_DIM)

    from src.embeddings import EmbeddingEngine
    from src import llm_api

    engine = EmbeddingEngine(
        model_name=model,
        ollama_batch_size=embedding_batch_size,
        ollama_timeout=embedding_timeout,
    )
    vector = engine.get_mrl_embeddings(
        [content],
        truncate_dim=embedding_dim,
        prefix=llm_api.resolve_embedding_prefix(model, "doc"),
    )[0]

    with INDEX_LOCK:
        store = _index_store(resolved_db_dir)
        # Re-fetch under the write lock: the embedding ran unlocked, and the
        # record may have been deleted in between. Editing a stale record
        # would resurrect rows/manifest entries for a deleted source.
        try:
            record = store.get_record(record_id)
        except KeyError as exc:
            raise KeyError(
                f"Record was deleted while the edit was being prepared: {record_id}"
            ) from exc
        row = store.update_record(
            record_id=record_id,
            content=content,
            vector=vector.tolist(),
            embedding_model=model,
            embedding_dim=embedding_dim,
        )
        persist_index_edit(resolved_db_dir, record, content)
        manifest_model, manifest_dim = store.metadata()
        source_hash = str(record.get("source_hash") or "")
        if source_hash:
            source_key = source_hash
            source_records = store.records_by_source_hash([source_hash])
        else:
            # Legacy records (no source_hash) are keyed in the manifest by
            # _manifest_source_key: source_pdf_path when set, else file_path.
            # Deriving the key here from file_path alone would write a second,
            # wrong-keyed manifest entry (or delete the real one) and the
            # Library would show stale stats or "not_indexed" for the source.
            source_key = _manifest_source_key(record)
            source_records = store.records_by_file_path(str(record.get("file_path") or ""))
        if source_key:
            update_index_manifest_sources(
                resolved_db_dir,
                {source_key: source_records},
                embedding_model=manifest_model,
                embedding_dim=manifest_dim,
            )
        row["edited"] = True
        return row


def delete_index_records(*, record_ids: list[str], db_dir: Path | None = None) -> dict[str, Any]:
    ids = {record_id for record_id in record_ids if record_id}
    if not ids:
        raise ValueError("At least one record ID is required.")

    with INDEX_LOCK:
        resolved_db_dir = Path(db_dir or DB_DIR)
        store = _index_store(resolved_db_dir)
        records_to_tombstone: list[dict[str, Any]] = []
        for record_id in sorted(ids):
            try:
                records_to_tombstone.append(store.get_record(record_id))
            except KeyError:
                continue
        result = store.delete_records(record_ids=list(ids))
        persist_index_deletions(resolved_db_dir, records_to_tombstone)
        model, dim = store.metadata()
        source_updates: dict[str, list[dict[str, Any]]] = {}
        for record in records_to_tombstone:
            source_hash = str(record.get("source_hash") or "")
            if source_hash:
                source_key = source_hash
                source_updates[source_key] = store.records_by_source_hash([source_hash])
            else:
                # Legacy records: key the manifest update the same way the
                # manifest itself does (see update_index_record above).
                source_key = _manifest_source_key(record)
                if source_key:
                    source_updates[source_key] = store.records_by_file_path(
                        str(record.get("file_path") or "")
                    )
        if source_updates:
            update_index_manifest_sources(
                resolved_db_dir,
                source_updates,
                embedding_model=model,
                embedding_dim=dim,
            )
        return result


def vector_search_index_rows(
    *,
    query: str,
    relevance_floor: float = DEFAULT_INDEX_VECTOR_RELEVANCE_FLOOR,
    embedding_model: str | None = None,
    embedding_batch_size: int | None = None,
    embedding_timeout: float | None = None,
    db_dir: Path | None = None,
) -> dict[str, Any]:
    query = str(query or "").strip()
    if not query:
        raise ValueError("Vector search query cannot be empty.")
    relevance_floor = min(max(0.0, float(relevance_floor)), 1.0)

    from src.local_rag import LocalQueryEngine

    engine = LocalQueryEngine(
        working_dir=str(db_dir or DB_DIR),
        asset_dir=str(ASSET_DIR),
        trust_path=str(DOCUMENT_TRUST_PATH),
        embedding_model=_safe_client_model(embedding_model, fallback=CONFIGURED_EMBEDDING_MODEL),
        embedding_batch_size=embedding_batch_size,
        embedding_timeout=embedding_timeout,
        retrieval_candidate_k=DEFAULT_RETRIEVAL_CANDIDATE_K,
        retrieval_min_score=relevance_floor,
        retrieval_relative_cutoff=DEFAULT_RETRIEVAL_RELATIVE_CUTOFF,
        context_token_fraction=DEFAULT_CONTEXT_TOKEN_FRACTION,
        web_search_enabled=False,
        progress_enabled=False,
    )
    result = engine.search_local_context(query=query, relevance_floor=relevance_floor)
    rows: list[dict[str, Any]] = []
    for item in result.get("results") or []:
        if not isinstance(item, dict):
            continue
        record_id = str(item.get("chunk_id") or "")
        if not record_id:
            continue
        try:
            row = record_row(engine.store.get_record(record_id))
        except Exception:
            row = {
                "id": record_id,
                "content": str(item.get("content") or ""),
                "node_type": "chunk",
                "file_path": str(item.get("location") or ""),
                "chunk_index": "",
            }
        row["score"] = float(item.get("score") or 0.0)
        row["vector_score"] = float(item.get("vector_score") or 0.0)
        row["lexical_score"] = float(item.get("lexical_score") or 0.0)
        row["hybrid_score"] = float(item.get("hybrid_score") or 0.0)
        row["reliability_modifier"] = float(item.get("reliability_modifier") or 0.0)
        row["source_group"] = str(item.get("source_group") or SOURCE_GROUP_UNGROUPED)
        row["citation"] = str(item.get("citation") or "")
        row["source_id"] = str(item.get("source_id") or "")
        row["location"] = str(item.get("location") or "")
        row["vector_query"] = query
        rows.append(row)

    rows = _with_index_override_metadata_for_rows(rows, db_dir=db_dir)
    rows = [_with_index_assets(row, asset_store=getattr(engine, "asset_store", None)) for row in rows]

    return {
        "query": query,
        "relevance_floor": relevance_floor,
        "rows": rows,
        "total": len(rows),
        "tool_result": result,
    }


def _allowed_corpus_roots() -> list[Path]:
    """Roots a served source file may live under.

    data_dir plus the repo root were historically the only allowed roots, which
    locked out bulk-ingested corpora on other volumes (every download reported
    ``unsafe_path``). The db/processed roots are always allowed, and extra
    corpus roots come from [paths]. corpus_roots in config.toml.
    """
    roots = [DATA_DIR, ROOT_DIR, DB_DIR, PROCESSED_DIR]
    try:
        from src.config import load_config

        for raw in load_config(_default_config_path()).paths.corpus_roots or []:
            roots.append(_resolve_root_path(raw))
    except Exception:
        pass
    resolved = []
    for root in roots:
        try:
            resolved.append(Path(root).resolve())
        except OSError:
            continue
    return resolved


def _resolve_data_file_path(
    raw_path: str,
    *,
    suffixes: tuple[str, ...],
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> Path:
    if not raw_path:
        raise FileNotFoundError("File path is missing.")
    path = Path(raw_path)
    candidate = path if path.is_absolute() else root_dir / path
    resolved = candidate.resolve()
    # The caller's root_dir/data_dir participate in the containment check too:
    # tests and redirected workspaces pass overrides here, and validating only
    # against the module globals would enforce the wrong boundary.
    roots = [root_dir, data_dir, *_allowed_corpus_roots()]
    resolved_roots = []
    for root in roots:
        try:
            resolved_roots.append(Path(root).resolve())
        except OSError:
            continue
    for root in resolved_roots:
        try:
            resolved.relative_to(root)
            break
        except ValueError:
            continue
    else:
        raise PermissionError(f"Path is outside the configured corpus roots: {resolved}")
    if suffixes and resolved.suffix.lower() not in suffixes:
        raise PermissionError(f"Unsupported file type for serving: {resolved}")
    return resolved


def _resolve_pdf_path(raw_path: str, *, root_dir: Path = ROOT_DIR, data_dir: Path = DATA_DIR) -> Path:
    return _resolve_data_file_path(
        raw_path, suffixes=(".pdf",), root_dir=root_dir, data_dir=data_dir
    )


def _resolve_markdown_path(raw_path: str, *, root_dir: Path = ROOT_DIR, data_dir: Path = DATA_DIR) -> Path:
    return _resolve_data_file_path(
        raw_path, suffixes=(".md", ".markdown"), root_dir=root_dir, data_dir=data_dir
    )


def _pdf_download_url(source_hash: str) -> str:
    return f"/api/pdfs/{source_hash}/download" if source_hash else ""


def _load_trust_registry(path: Path | None = None, *, copy: bool = True) -> dict[str, Any]:
    trust_path = path or DOCUMENT_TRUST_PATH
    payload = _cached_json_load(trust_path, default={"version": 1, "documents": {}})
    if copy:
        # Detach from the shared cache object: callers mutate the payload in place
        # before writing, and a failed write must not leave phantom state in memory
        # (the cache would keep showing an update that never reached disk).
        payload = json.loads(json.dumps(payload))
    payload.setdefault("version", 1)
    payload.setdefault("documents", {})
    if not isinstance(payload["documents"], dict):
        payload["documents"] = {}
    return payload


def _write_trust_registry(payload: dict[str, Any], path: Path | None = None) -> None:
    trust_path = path or DOCUMENT_TRUST_PATH
    write_json_atomic(trust_path, payload)


def _default_trust_entry(source_hash: str) -> dict[str, Any]:
    return {
        "source_hash": source_hash,
        "review_status": "unreviewed",
        "source_type": "unknown",
        "source_group": SOURCE_GROUP_UNGROUPED,
        "reliability_weight": source_group_weight(SOURCE_GROUP_UNGROUPED),
        "publication_year": None,
        "expires_at": "",
        "reviewed_by": "",
        "reviewed_at": "",
        "notes": "",
        "updated_at": "",
        # LLM auto-tag provenance (src/auto_tag.py). Auto tags apply through
        # this same registry as manual ones; these fields mark which entries
        # the model chose, so reviewers can audit them and any manual
        # source-group change clears them again.
        "auto_tagged": False,
        "auto_tag_model": "",
        "auto_tagged_at": "",
        "auto_tag_reason": "",
        "auto_tag_confidence": None,
    }


def _normalize_trust_entry(source_hash: str, entry: dict[str, Any] | None = None) -> dict[str, Any]:
    normalized = _default_trust_entry(source_hash)
    if isinstance(entry, dict):
        normalized.update(
            {
                key: entry.get(key, value)
                for key, value in normalized.items()
                if key != "reliability_weight"
            }
        )
    normalized["source_hash"] = source_hash
    for key in (
        "review_status",
        "source_type",
        "source_group",
        "expires_at",
        "reviewed_by",
        "reviewed_at",
        "notes",
        "updated_at",
        "auto_tagged_at",
    ):
        normalized[key] = str(normalized.get(key) or "").strip()
    normalized["reviewed_by"] = normalized["reviewed_by"][:80]
    if normalized["review_status"] not in TRUST_REVIEW_STATUSES:
        normalized["review_status"] = "unreviewed"
    if normalized["source_type"] not in TRUST_SOURCE_TYPES:
        normalized["source_type"] = "unknown"
    normalized["source_group"] = normalize_source_group(normalized.get("source_group"))
    normalized["reliability_weight"] = source_group_weight(normalized["source_group"])
    normalized["auto_tagged"] = bool(normalized.get("auto_tagged"))
    normalized["auto_tag_model"] = str(normalized.get("auto_tag_model") or "").strip()[:80]
    normalized["auto_tag_reason"] = str(normalized.get("auto_tag_reason") or "").strip()[:200]
    try:
        confidence = normalized.get("auto_tag_confidence")
        normalized["auto_tag_confidence"] = (
            min(max(float(confidence), 0.0), 1.0) if confidence not in {None, ""} else None
        )
    except (TypeError, ValueError):
        normalized["auto_tag_confidence"] = None
    try:
        year = normalized.get("publication_year")
        normalized["publication_year"] = int(year) if year not in {None, ""} else None
    except (TypeError, ValueError):
        normalized["publication_year"] = None
    return normalized


def _parse_expiry(value: str) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        if "T" not in text:
            text = f"{text}T23:59:59+00:00"
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return None


def _trust_warnings(trust: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    status = str(trust.get("review_status") or "unreviewed")
    if status == "unreviewed":
        warnings.append("unreviewed_source")
    if status == "rejected":
        warnings.append("rejected_source")
    if status == "stale":
        warnings.append("marked_stale")
    expires_at = _parse_expiry(str(trust.get("expires_at") or ""))
    if expires_at is not None and expires_at < datetime.now(timezone.utc):
        warnings.append("review_expired")
    return warnings


def _validate_trust_updates(updates: dict[str, Any]) -> None:
    if "review_status" in updates and updates["review_status"] not in TRUST_REVIEW_STATUSES:
        choices = ", ".join(sorted(TRUST_REVIEW_STATUSES))
        raise ValueError(f"review_status must be one of: {choices}")
    if "source_type" in updates and updates["source_type"] not in TRUST_SOURCE_TYPES:
        choices = ", ".join(sorted(TRUST_SOURCE_TYPES))
        raise ValueError(f"source_type must be one of: {choices}")
    if "source_group" in updates and updates["source_group"] not in TRUST_SOURCE_GROUPS:
        choices = ", ".join(sorted(TRUST_SOURCE_GROUPS))
        raise ValueError(f"source_group must be one of: {choices}")


def _merged_trust_entry(
    source_hash: str,
    entry: dict[str, Any] | None,
    updates: dict[str, Any],
    *,
    auto: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge one trust entry under manual- or auto-tag semantics (pure).

    ``auto`` is set only by the LLM auto-tagger and stamps provenance
    (model/confidence/reason) on the entry. A manual ``source_group`` update
    (``auto is None``) instead CLEARS the auto-tag fields: a human override
    always wins over the machine tag.
    """
    next_entry = dict(_normalize_trust_entry(source_hash, entry))
    for key in (
        "review_status",
        "source_type",
        "source_group",
        "publication_year",
        "expires_at",
        "reviewed_by",
        "notes",
    ):
        if key in updates:
            next_entry[key] = updates[key]
    if auto is not None:
        next_entry["auto_tagged"] = True
        next_entry["auto_tag_model"] = str(auto.get("model") or "")
        next_entry["auto_tag_confidence"] = auto.get("confidence")
        next_entry["auto_tag_reason"] = str(auto.get("reason") or "")
        next_entry["auto_tagged_at"] = _utcnow()
    elif "source_group" in updates:
        next_entry["auto_tagged"] = False
        next_entry["auto_tag_model"] = ""
        next_entry["auto_tagged_at"] = ""
        next_entry["auto_tag_reason"] = ""
        next_entry["auto_tag_confidence"] = None
    next_entry = _normalize_trust_entry(source_hash, next_entry)
    if "review_status" in updates:
        next_entry["reviewed_at"] = _utcnow()
    elif next_entry["review_status"] == "approved" and not next_entry.get("reviewed_at"):
        next_entry["reviewed_at"] = _utcnow()
    next_entry["updated_at"] = _utcnow()
    return next_entry


def update_document_trust(
    source_hash: str,
    updates: dict[str, Any],
    *,
    trust_path: Path | None = None,
) -> dict[str, Any]:
    if not source_hash:
        raise ValueError("source_hash is required.")
    _validate_trust_updates(updates)
    with TRUST_LOCK:
        payload = _load_trust_registry(trust_path)
        documents = payload.setdefault("documents", {})
        next_entry = _merged_trust_entry(source_hash, documents.get(source_hash), updates)
        documents[source_hash] = next_entry
        _write_trust_registry(payload, trust_path)
        return dict(next_entry)


def update_documents_trust(
    updates_by_hash: dict[str, dict[str, Any]],
    *,
    autos_by_hash: dict[str, dict[str, Any]] | None = None,
    trust_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Bulk trust update: ONE registry load and ONE atomic write for many hashes.

    Same per-entry semantics as :func:`update_document_trust`. At corpus scale
    (tens of thousands of entries) a per-hash load/write loop rewrites the
    whole JSON registry once per PDF; this path rewrites it once per batch.
    Every entry is validated before anything is written, so a bad value cannot
    leave a half-updated registry behind.
    """
    autos_by_hash = autos_by_hash or {}
    for source_hash, updates in updates_by_hash.items():
        if not source_hash:
            raise ValueError("source_hash is required.")
        _validate_trust_updates(updates)
    with TRUST_LOCK:
        payload = _load_trust_registry(trust_path)
        documents = payload.setdefault("documents", {})
        entries: dict[str, dict[str, Any]] = {}
        for source_hash, updates in updates_by_hash.items():
            next_entry = _merged_trust_entry(
                source_hash, documents.get(source_hash), updates, auto=autos_by_hash.get(source_hash)
            )
            documents[source_hash] = next_entry
            entries[source_hash] = dict(next_entry)
        if entries:
            _write_trust_registry(payload, trust_path)
        return entries


def apply_auto_tag_decisions(
    decisions: dict[str, Any],
    *,
    model: str,
    trust_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Write LLM source-group decisions as auto-flagged trust entries.

    The tags land in the registry exactly like manual ones (retrieval ranking
    is unaffected); each entry just additionally records that it was tagged
    automatically, by which model, with what confidence/reason.
    """
    updates = {
        source_hash: {"source_group": decision.source_group}
        for source_hash, decision in decisions.items()
    }
    autos = {
        source_hash: {
            "model": model,
            "confidence": decision.confidence,
            "reason": decision.reason,
        }
        for source_hash, decision in decisions.items()
    }
    return update_documents_trust(updates, autos_by_hash=autos, trust_path=trust_path)


# --------------------------------------------------------------------------- #
# LLM source-group auto-tagging (src/auto_tag.py plugin orchestration)
# --------------------------------------------------------------------------- #

_AUTO_TAG_LOCK = threading.Lock()
# Upload-triggered auto-tag runs are not exclusive (manual sweeps are), so a
# rapid burst of uploads would otherwise spawn one LLM-calling thread per
# event, all contending for the registry lock and the shared LLM backend.
# A bounded semaphore queues the excess instead.
_AUTO_TAG_MAX_CONCURRENT_RUNS = 2
_AUTO_TAG_RUN_SLOTS = threading.BoundedSemaphore(_AUTO_TAG_MAX_CONCURRENT_RUNS)
# Status of the LATEST manual sweep (POST /api/pdfs/trust/auto-tag); also set
# by upload-triggered runs. Purely informational for the UI/status endpoint.
_AUTO_TAG_STATE: dict[str, Any] = {
    "running": False,
    "started_at": "",
    "finished_at": "",
    "queued": 0,
    "tagged": 0,
    "failed_batches": 0,
    "last_error": "",
}
# Count of scheduled-but-not-finished runs (ALL kinds), guarded by
# _AUTO_TAG_LOCK. The manual-sweep exclusivity guard reads THIS, not the
# informational "running" flag: a queued-behind-the-semaphore upload run
# must still block a second full-corpus sweep.
_AUTO_TAG_ACTIVE_RUNS = 0


def _resolve_serving_model(model: str) -> str:
    """Map a configured (possibly cloud-named) tag onto the serving model.

    On the local Ollama backend the chat transport substitutes cloud tags at
    call time (``local_rag._llm_chat`` -> ``llm_api.resolve_local_model``), so
    status messages and auto-tag provenance must name THAT model: reporting
    ``gemma4:26b`` while ``qwen3:4b-instruct`` serves every request reads as a
    frozen label that ignores the configured ``[models].local_*`` pins. SoCLAaS
    serves the configured tags directly, so this is a no-op there. Ollama being
    unreachable also returns the input unchanged (``resolve_local_model``'s own
    contract); /api/tags lookups are TTL-cached in llm_api.
    """
    if not str(model or "").strip():
        return model
    try:
        from src import llm_api

        if llm_api.active_backend() != llm_api.OLLAMA:
            return model
        return llm_api.resolve_local_model(model)
    except Exception:
        logger.debug("Could not resolve the serving model for %r", model, exc_info=True)
        return model


def _auto_tag_settings() -> dict[str, Any]:
    """Effective [auto_tag] settings with the model fallback resolved."""
    cfg = _pipeline_config().auto_tag
    model = str(cfg.model or "").strip() or str(_pipeline_config().models.llm_model or "").strip()
    configured_model = model or auto_tag.DEFAULT_MODEL
    return {
        "enabled": bool(cfg.enabled),
        # "model" is what the run actually serves through; "configured_model"
        # keeps the raw config knob for audits (they differ only when the
        # local backend substitutes a cloud tag).
        "model": _resolve_serving_model(configured_model),
        "configured_model": configured_model,
        "batch_size": max(1, int(cfg.batch_size)),
        "min_confidence": min(max(0.0, float(cfg.min_confidence)), 1.0),
        "excerpt_chars": max(0, int(cfg.excerpt_chars)),
        "timeout": max(1.0, float(cfg.timeout_seconds)),
        "max_items_per_run": max(1, int(cfg.max_items_per_run)),
    }


def _auto_tag_excerpt_source(item: dict[str, Any]) -> str:
    for key in ("pdf_path", "staging_path", "upload_path", "source_pdf_path"):
        raw = str(item.get(key) or "").strip()
        if not raw:
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT_DIR / path
        if path.exists():
            return str(path)
    return ""


def _run_auto_tag(items: list[dict[str, Any]]) -> None:
    """Background auto-tag run; logs and records failures, never raises."""
    settings = _auto_tag_settings()
    failed_batches = 0
    last_failure = ""

    def _record_batch_failure(_batch_index: int, exc: Exception) -> None:
        # classify_documents already logged the detail; this only feeds the
        # status endpoint so a fully-failed sweep is visible in the UI.
        nonlocal failed_batches, last_failure
        failed_batches += 1
        last_failure = str(exc)

    try:
        inputs = []
        for item in items:
            excerpt = ""
            source = _auto_tag_excerpt_source(item)
            if source and settings["excerpt_chars"] > 0:
                excerpt = auto_tag.pdf_excerpt(source, max_chars=settings["excerpt_chars"])
            inputs.append(
                AutoTagInput(
                    source_hash=str(item["hash"]),
                    filename=str(item.get("filename") or ""),
                    excerpt=excerpt,
                )
            )
        decisions = auto_tag.classify_documents(
            inputs,
            model=settings["model"],
            batch_size=settings["batch_size"],
            min_confidence=settings["min_confidence"],
            timeout=settings["timeout"],
            on_batch_failure=_record_batch_failure,
        )
        # Only apply decisions for documents this run submitted; a confused
        # reply must never reach (and overwrite) hashes outside the run.
        allowed = {str(item["hash"]) for item in items}
        decisions = {
            source_hash: decision
            for source_hash, decision in decisions.items()
            if source_hash in allowed
        }
        if decisions:
            apply_auto_tag_decisions(decisions, model=settings["model"])
        with _AUTO_TAG_LOCK:
            # -1: THIS run is still counted until the slot-bound wrapper's
            # finally runs after we return, so the final status must reflect
            # whether any OTHER run remains in flight.
            _AUTO_TAG_STATE.update(
                {
                    "running": _AUTO_TAG_ACTIVE_RUNS - 1 > 0,
                    "finished_at": _utcnow(),
                    "tagged": len(decisions),
                    "queued": len(items),
                    "failed_batches": failed_batches,
                    "last_error": last_failure if failed_batches else "",
                }
            )
    except Exception as exc:
        logger.warning("Auto-tag run failed: %s", exc, exc_info=True)
        with _AUTO_TAG_LOCK:
            _AUTO_TAG_STATE.update(
                {
                    "running": _AUTO_TAG_ACTIVE_RUNS - 1 > 0,
                    "finished_at": _utcnow(),
                    "failed_batches": failed_batches,
                    "last_error": str(exc),
                }
            )


def _schedule_auto_tag(items: list[dict[str, Any]], *, exclusive: bool = False) -> bool:
    """Start a daemon-thread auto-tag run for ``items``; True when started.

    Upload-triggered runs (``exclusive=False``) always start: they are small,
    and every trust write is guarded by the registry lock anyway. Manual
    sweeps (``exclusive=True``) refuse to stack on ANY in-flight run (the
    shared ``_AUTO_TAG_ACTIVE_RUNS`` counter) so one click cannot queue the
    same corpus twice.
    """
    global _AUTO_TAG_ACTIVE_RUNS
    if not items:
        return False
    with _AUTO_TAG_LOCK:
        if exclusive and _AUTO_TAG_ACTIVE_RUNS > 0:
            return False
        _AUTO_TAG_ACTIVE_RUNS += 1
        if exclusive:
            _AUTO_TAG_STATE.update(
                {
                    "running": True,
                    "started_at": _utcnow(),
                    "queued": len(items),
                    "tagged": 0,
                    "failed_batches": 0,
                    "last_error": "",
                }
            )

    def _run_with_slot_bound() -> None:
        global _AUTO_TAG_ACTIVE_RUNS
        try:
            # Blocking acquire: excess runs wait here (threads are cheap) instead
            # of stampeding the LLM backend concurrently.
            with _AUTO_TAG_RUN_SLOTS:
                _run_auto_tag(items)
        finally:
            with _AUTO_TAG_LOCK:
                _AUTO_TAG_ACTIVE_RUNS = max(0, _AUTO_TAG_ACTIVE_RUNS - 1)

    thread = threading.Thread(target=_run_with_slot_bound, args=(), daemon=True, name="auto-tag")
    try:
        thread.start()
    except Exception as exc:
        # Without a started thread the finally above never runs; release the
        # count or manual sweeps stay locked out until restart.
        with _AUTO_TAG_LOCK:
            _AUTO_TAG_ACTIVE_RUNS = max(0, _AUTO_TAG_ACTIVE_RUNS - 1)
            _AUTO_TAG_STATE.update({"running": _AUTO_TAG_ACTIVE_RUNS > 0, "last_error": str(exc)})
        return False
    return True


def _schedule_upload_auto_tag(uploads: list[dict[str, Any]]) -> None:
    """Queue LLM auto-tagging for freshly uploaded PDFs left ungrouped."""
    settings = _auto_tag_settings()
    if not settings["enabled"]:
        return
    items = [
        {
            "hash": str(upload["hash"]),
            "filename": str(upload.get("filename") or ""),
            "staging_path": str(upload.get("staging_path") or ""),
        }
        for upload in uploads
        if upload.get("hash")
        and normalize_source_group(upload.get("source_group")) == SOURCE_GROUP_UNGROUPED
    ]
    if items:
        _schedule_auto_tag(items)


def _resolve_workspace_path(raw_path: str, *, root_dir: Path = ROOT_DIR) -> Path | None:
    text = str(raw_path or "").strip()
    if not text:
        return None
    try:
        path = Path(text)
        return path if path.is_absolute() else root_dir / path
    except (OSError, ValueError):
        return None


_UNSET_SENTINEL: Any = object()
_JSON_CACHE = BoundedLRU(maxsize=1024)


def _file_signature(*paths: Path) -> str:
    """Cheap opaque ETag seed derived from the (mtime_ns, size) of the given files.

    Used to short-circuit semi-static GET endpoints (PDF list, index rows) with a
    conditional 304 so the expensive rebuild behind them only runs when the
    underlying registry/manifest/source-map files actually changed.
    """
    parts: list[str] = []
    for path in paths:
        try:
            stat = Path(path).stat()
        except OSError:
            parts.append(f"{path}:missing")
            continue
        parts.append(f"{path}:{stat.st_mtime_ns}:{stat.st_size}")
    raw = "|".join(parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _signature_from_parts(*parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _scoped_signature(seed: str, **params: Any) -> str:
    param_parts = [f"{key}={params[key]}" for key in sorted(params)]
    return _signature_from_parts(seed, *param_parts)


def _payload_signature(payload: Any, *parts: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return _signature_from_parts(*parts, serialized)


def _not_modified_or_etag(request: Request, seed: str) -> Response | None:
    """Return a 304 response if the client already holds this ETag, else None."""
    etag = f'"{seed}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
    return None


def _etagged_json(request: Request, payload: Any, seed: str) -> JSONResponse:
    etag = f'"{seed}"'
    return JSONResponse(content=payload, headers={"ETag": etag, "Cache-Control": "no-cache"})


def _conditional_json(request: Request, payload: Any, seed: str) -> Response:
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    return _etagged_json(request, payload, seed)


def _cached_json_load(
    path: Path,
    default: Any,
    *,
    on_decode_error: Any = _UNSET_SENTINEL,
) -> Any:
    """Load and JSON-parse ``path``, cached on its ``(mtime_ns, size)`` signature.

    The PDF/trust/registry/manifest files are read on every PDF-listing request
    but only change when ingestion/indexing writes them. Re-parsing the same
    payload every request is pure waste, so we keep a small memo keyed on the
    filesystem signature and only re-read when the file actually changes.

    Metadata writes are now atomic (``write_json_atomic``), so a
    :class:`json.JSONDecodeError` is real corruption, not a torn write. We do
    NOT cache the corrupt fallback value: pinning the swallowed default against
    the corrupt file's signature would mask a later repair. Callers that have a
    legitimate rebuild-from-source recovery (e.g. the index manifest, which can
    be re-derived from LanceDB) still get their fallback; they just re-attempt
    the parse on every call until the file is fixed.
    """
    try:
        stat = path.stat()
    except OSError:
        return default
    signature = (stat.st_mtime_ns, stat.st_size)
    cached = _JSON_CACHE.get(str(path))
    if cached is not None and cached[0] == signature:
        return cached[1]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Real corruption (invalid JSON, or a non-UTF-8 rewrite by a manual
        # edit / another tool): return the fallback but do NOT cache it, so a
        # repair (rewriting the file, even with the same mtime/size edge case)
        # is observed on the next read instead of masked by a stale cache
        # entry. UnicodeDecodeError is a ValueError, not a JSONDecodeError.
        return on_decode_error if on_decode_error is not _UNSET_SENTINEL else default
    except OSError:
        return default
    value = payload if isinstance(payload, dict) else default
    _JSON_CACHE[str(path)] = (signature, value)
    return value


def _load_index_manifest(db_dir: Path | None = None) -> dict[str, Any]:
    resolved_db_dir = Path(db_dir or DB_DIR)
    path = resolved_db_dir / INDEX_MANIFEST_FILENAME
    if not path.exists():
        return _derive_index_manifest(resolved_db_dir)
    payload = _cached_json_load(path, default=None)
    if payload is None:
        return _derive_index_manifest(resolved_db_dir)
    return payload


def _derive_index_manifest(db_dir: Path) -> dict[str, Any]:
    try:
        store = _index_store(db_dir)
        if not store.exists():
            return {}
        model, dim = store.metadata()
        records: list[dict[str, Any]] = []
        for batch in store.iter_record_batches(batch_size=INDEX_STREAM_DEFAULT_BATCH_SIZE):
            records.extend(batch)
        return write_index_manifest(db_dir, records, embedding_model=model, embedding_dim=dim)
    except Exception:
        return {}


def _index_manifest_stats(
    entry: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    documents = manifest.get("documents", {}) if isinstance(manifest.get("documents"), dict) else {}
    keys = [
        str(entry.get("hash") or ""),
        str(entry.get("source_pdf_path") or ""),
        str(entry.get("upload_path") or ""),
    ]
    for key in keys:
        stats = documents.get(key)
        if isinstance(stats, dict):
            return dict(stats)
    return {}


_MARKDOWN_QUALITY_CACHE = BoundedLRU(maxsize=8192)
# Quality stats are a pure function of a file's (mtime, size) signature, so a
# signature-keyed on-disk cache lets cold starts and corpus-wide listing views
# skip re-reading and regex-scanning every processed markdown file.
_MARKDOWN_QUALITY_PERSIST_LOCK = threading.Lock()
_MARKDOWN_QUALITY_PERSIST: dict[Path, dict[str, list[Any]]] = {}
# One entry per distinct markdown path ever quality-scored; without a cap the
# payload (memory + the rewritten JSON blob) grows for the process lifetime.
_MARKDOWN_QUALITY_PERSIST_MAX_ENTRIES = 20_000
_MARKDOWN_QUALITY_PERSIST_DIRTY = 0
_MARKDOWN_QUALITY_PERSIST_LAST_WRITE = 0.0
_MARKDOWN_QUALITY_PERSIST_FLUSH_DIRTY = 64
_MARKDOWN_QUALITY_PERSIST_FLUSH_SECONDS = 10.0


def _markdown_quality_persist_path(root_dir: Path) -> Path:
    # Honor the configured [paths] data_dir: every other workspace artifact
    # lives under DATA_DIR, and root_dir/"data" is the wrong (possibly
    # unwritable) tree when the data dir is redirected. A non-default
    # root_dir (isolated test trees) keeps the root-derived path.
    if Path(root_dir) == ROOT_DIR:
        return DATA_DIR / ".markdown_quality_cache.json"
    return Path(root_dir) / "data" / ".markdown_quality_cache.json"


def _markdown_quality_persist_payload(cache_path: Path) -> dict[str, list[Any]]:
    loaded = _MARKDOWN_QUALITY_PERSIST.get(cache_path)
    if loaded is None:
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = None
        files = raw.get("files", {}) if isinstance(raw, dict) else {}
        loaded = {
            str(path): entry
            for path, entry in files.items()
            if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[1], dict)
        }
        _MARKDOWN_QUALITY_PERSIST[cache_path] = loaded
    return loaded


def _markdown_quality_persist_lookup(cache_path: Path, cache_key: str, signature: str) -> dict[str, Any] | None:
    with _MARKDOWN_QUALITY_PERSIST_LOCK:
        entry = _markdown_quality_persist_payload(cache_path).get(cache_key)
    if not isinstance(entry, list) or len(entry) != 2 or entry[0] != signature:
        return None
    result = entry[1]
    return result if isinstance(result, dict) else None


def _markdown_quality_persist_store(cache_path: Path, cache_key: str, signature: str, result: dict[str, Any]) -> None:
    global _MARKDOWN_QUALITY_PERSIST_DIRTY, _MARKDOWN_QUALITY_PERSIST_LAST_WRITE
    with _MARKDOWN_QUALITY_PERSIST_LOCK:
        payload = _markdown_quality_persist_payload(cache_path)
        payload[cache_key] = [signature, dict(result)]
        # Bound the payload: entries are keyed per markdown path ever seen and
        # are never invalidated on delete/reprocess, so an unbounded dict grows
        # for the process lifetime and rewrites a bigger JSON blob on every
        # flush. Evict the oldest quarter when over the cap (dicts preserve
        # insertion order, so oldest = first inserted).
        if len(payload) > _MARKDOWN_QUALITY_PERSIST_MAX_ENTRIES:
            for stale_key in list(payload)[: len(payload) // 4]:
                payload.pop(stale_key, None)
        _MARKDOWN_QUALITY_PERSIST_DIRTY += 1
        now = time.monotonic()
        if (
            _MARKDOWN_QUALITY_PERSIST_DIRTY < _MARKDOWN_QUALITY_PERSIST_FLUSH_DIRTY
            and now - _MARKDOWN_QUALITY_PERSIST_LAST_WRITE < _MARKDOWN_QUALITY_PERSIST_FLUSH_SECONDS
        ):
            return
        try:
            write_json_atomic(cache_path, {"version": 1, "files": payload})
            _MARKDOWN_QUALITY_PERSIST_DIRTY = 0
            _MARKDOWN_QUALITY_PERSIST_LAST_WRITE = now
        except OSError:
            logger.debug("Failed to persist markdown quality cache.", exc_info=True)


def _markdown_quality(processed_markdown_path: str, *, root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    path = _resolve_workspace_path(processed_markdown_path, root_dir=root_dir)
    if path is None:
        return {"markdown_exists": False, "markdown_char_count": 0, "page_markers": 0, "enrichment_markers": 0}
    try:
        stat = path.stat()
    except OSError:
        return {"markdown_exists": False, "markdown_char_count": 0, "page_markers": 0, "enrichment_markers": 0}
    signature = (stat.st_mtime_ns, stat.st_size)
    cache_key = str(path)
    cached = _MARKDOWN_QUALITY_CACHE.get(cache_key)
    if cached is not None and cached[0] == signature:
        return dict(cached[1])
    persist_path = _markdown_quality_persist_path(root_dir)
    persisted = _markdown_quality_persist_lookup(persist_path, cache_key, f"{stat.st_mtime_ns}:{stat.st_size}")
    if persisted is not None:
        _MARKDOWN_QUALITY_CACHE[cache_key] = (signature, dict(persisted))
        return dict(persisted)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        # A non-UTF-8 markdown file (manual edit, disk damage) must degrade to
        # "no quality data" rather than 500 the whole Library listing.
        return {"markdown_exists": False, "markdown_char_count": 0, "page_markers": 0, "enrichment_markers": 0}
    result = {
        "markdown_exists": True,
        "markdown_char_count": len(text.strip()),
        "page_markers": len(re.findall(r"(?m)^##\s+Page\s+\d+", text)),
        "enrichment_markers": text.count("[Vision Analysis]") + text.count("[Page Image Analysis]"),
        "table_markers": text.count("|"),
        "equation_markers": len(re.findall(r"(?<!\\)\$[^$\n]{1,160}(?<!\\)\$", text)),
    }
    _MARKDOWN_QUALITY_CACHE[cache_key] = (signature, dict(result))
    _markdown_quality_persist_store(persist_path, cache_key, f"{stat.st_mtime_ns}:{stat.st_size}", result)
    return result


# Chunking sanity thresholds for the low-density check. A healthy chunk holds
# at most the chunker's per-chunk ceiling (900 target tokens x 4 chars/token =
# 3600 chars, see sectioning max_chunk_chars), so an index whose average
# content chars per chunk is far above that was built from far fewer chunks
# than the text volume warrants (a failed section split, a partial reindex,
# or an index built under different chunking settings).
LOW_CHUNK_DENSITY_CHARS_PER_CHUNK = 7200


def _low_chunk_density(chunk_count: int, content_char_count: int) -> bool:
    """True when a document's indexed text volume implies missing chunks.

    Needs at least two chunks (a lone chunk is ``single_chunk``'s job) and an
    average content length per chunk beyond twice the per-chunk ceiling.
    """
    if chunk_count < 2:
        return False
    return content_char_count / chunk_count > LOW_CHUNK_DENSITY_CHARS_PER_CHUNK


def _document_quality(
    entry: dict[str, Any],
    *,
    manifest: dict[str, Any],
    trust: dict[str, Any],
    root_dir: Path = ROOT_DIR,
) -> dict[str, Any]:
    stats = _index_manifest_stats(entry, manifest)
    markdown = _markdown_quality(str(entry.get("processed_markdown_path") or ""), root_dir=root_dir)
    status = str(entry.get("status") or "")
    warnings: list[str] = []
    if not markdown["markdown_exists"]:
        warnings.append("missing_markdown")
    elif int(markdown["markdown_char_count"]) < 500:
        warnings.append("low_extracted_text")
    if status != "indexed":
        warnings.append("not_indexed")
    if status == "interrupted" or str(entry.get("last_interrupted_at") or ""):
        warnings.append("job_interrupted")
    if not stats:
        warnings.append("missing_index_manifest")
    else:
        chunk_count = int(stats.get("chunk_count") or 0)
        if chunk_count <= 0:
            warnings.append("no_chunks")
        elif chunk_count == 1:
            warnings.append("single_chunk")
        elif _low_chunk_density(chunk_count, int(stats.get("content_char_count") or 0)):
            warnings.append("low_chunk_density")
    warnings.extend(_trust_warnings(trust))

    if not warnings:
        label = "ready"
    elif "not_indexed" in warnings or "no_chunks" in warnings or "rejected_source" in warnings:
        label = "not_ready"
    else:
        label = "review"

    return {
        "label": label,
        "warnings": warnings,
        "record_count": int(stats.get("record_count") or 0),
        "chunk_count": int(stats.get("chunk_count") or 0),
        "summary_count": int(stats.get("summary_count") or 0),
        "content_char_count": int(stats.get("content_char_count") or 0),
        "page_start": int(stats.get("page_start") or 0),
        "page_end": int(stats.get("page_end") or 0),
        **markdown,
    }


def _pdf_entry_for_response(
    *,
    source_hash: str,
    filename: str,
    status: str = "",
    upload_path: str = "",
    source_pdf_path: str = "",
    processed_markdown_path: str = "",
    created_at: str = "",
    updated_at: str = "",
    last_interrupted_at: str = "",
    last_interrupted_job_id: str = "",
    last_error: str = "",
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    raw_path = upload_path or source_pdf_path
    can_download = False
    markdown_available = False
    path_error = ""
    if raw_path:
        try:
            can_download = _resolve_pdf_path(raw_path, root_dir=root_dir, data_dir=data_dir).exists()
        except FileNotFoundError:
            path_error = "missing_path"
        except PermissionError:
            path_error = "unsafe_path"
        except OSError:
            path_error = "invalid_path"
    if processed_markdown_path:
        try:
            markdown_available = _resolve_markdown_path(
                processed_markdown_path, root_dir=root_dir, data_dir=data_dir
            ).exists()
        except (FileNotFoundError, PermissionError, OSError):
            markdown_available = False
    return {
        "hash": source_hash,
        "filename": filename or Path(raw_path).name,
        "status": status,
        "upload_path": upload_path,
        "source_pdf_path": source_pdf_path,
        "processed_markdown_path": processed_markdown_path,
        "created_at": created_at,
        "updated_at": updated_at,
        "last_interrupted_at": last_interrupted_at,
        "last_interrupted_job_id": last_interrupted_job_id,
        "last_error": last_error,
        "can_download": can_download,
        "markdown_available": markdown_available,
        "download_url": _pdf_download_url(source_hash) if can_download else "",
        "path_error": path_error,
    }


def _pdf_source_fields(
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Merge registry and source-map entries into lightweight rows keyed by hash.

    This does no per-document file I/O; callers resolve paths and compute
    quality only for the rows they actually return.
    """
    registry_path = registry_path or PDF_REGISTRY_PATH
    processed_dir = processed_dir or PROCESSED_DIR
    fields: dict[str, dict[str, str]] = {}

    payload = PdfRegistry(registry_path).load()
    for source_hash, entry in payload.get("pdfs", {}).items():
        if not isinstance(entry, dict):
            continue
        fields[str(source_hash)] = {
            "filename": str(entry.get("filename", "")),
            "status": str(entry.get("status", "")),
            "upload_path": str(entry.get("upload_path", "")),
            "processed_markdown_path": str(entry.get("processed_markdown_path", "")),
            "created_at": str(entry.get("created_at", "")),
            "updated_at": str(entry.get("updated_at", "")),
            "last_interrupted_at": str(entry.get("last_interrupted_at", "")),
            "last_interrupted_job_id": str(entry.get("last_interrupted_job_id", "")),
            "last_error": str(entry.get("last_error", "")),
        }

    source_map = load_source_map(processed_dir)
    for entry in source_map.get("documents", {}).values():
        if not isinstance(entry, dict):
            continue
        source_hash = str(entry.get("source_hash", ""))
        if not source_hash:
            continue
        current = fields.get(source_hash, {})
        fields[source_hash] = {
            "filename": str(current.get("filename") or entry.get("source_pdf_name", "")),
            "status": str(current.get("status") or "indexed"),
            "upload_path": str(current.get("upload_path") or ""),
            "source_pdf_path": str(entry.get("source_pdf_path", "")),
            "processed_markdown_path": str(entry.get("processed_markdown_path", "")),
            "created_at": str(current.get("created_at", "") or entry.get("updated_at", "")),
            "updated_at": str(entry.get("updated_at", current.get("updated_at", ""))),
            "last_interrupted_at": str(current.get("last_interrupted_at", "")),
            "last_interrupted_job_id": str(current.get("last_interrupted_job_id", "")),
            "last_error": str(current.get("last_error", "")),
        }

    for item in fields.values():
        raw_path = str(item.get("upload_path") or item.get("source_pdf_path") or "")
        item["filename"] = str(item.get("filename") or "") or Path(raw_path).name
    return fields


# Quality labels need one markdown stat per document, and the Library asks for
# facets on every listing. Cache the hash->label map keyed on every store a
# label depends on (registry, source map, trust registry, general + per-
# category manifests, workspace dirs) so repeat polls are dict lookups and any
# ingest/trust/index change recomputes exactly once.
_QUALITY_LABEL_CACHE: dict[str, dict[str, str]] = {}
_QUALITY_LABEL_CACHE_LOCK = threading.Lock()
_QUALITY_LABEL_CACHE_MAX = 4


def _quality_label_cache_key(
    *,
    registry_path: Path,
    processed_dir: Path,
    root_dir: Path,
    data_dir: Path,
    scope: str,
) -> str:
    category_manifest_sigs: list[str] = []
    try:
        for entry in sorted((DB_DIR / "categories").iterdir()):
            category_manifest_sigs.append(_file_signature(entry / INDEX_MANIFEST_FILENAME))
    except OSError:
        pass
    return "|".join(
        (
            f"reg:{registry_state_version(registry_path)}",
            f"srcmap:{source_map_state_version(processed_dir)}",
            # The per-category manifest signatures are already opaque strings;
            # they join into this key directly (feeding them back into
            # _file_signature would stat() the strings and crash).
            _file_signature(DOCUMENT_TRUST_PATH, DB_DIR / INDEX_MANIFEST_FILENAME),
            *category_manifest_sigs,
            f"cats:{_category_store().state_version()}",
            f"root:{root_dir}",
            f"data:{data_dir}",
            f"scope:{scope}",
        )
    )


def _quality_labels_cached(key: str) -> dict[str, str] | None:
    with _QUALITY_LABEL_CACHE_LOCK:
        cached = _QUALITY_LABEL_CACHE.get(key)
        return dict(cached) if cached is not None else None


def _quality_labels_store(key: str, labels: dict[str, str]) -> None:
    with _QUALITY_LABEL_CACHE_LOCK:
        _QUALITY_LABEL_CACHE[key] = dict(labels)
        while len(_QUALITY_LABEL_CACHE) > _QUALITY_LABEL_CACHE_MAX:
            _QUALITY_LABEL_CACHE.pop(next(iter(_QUALITY_LABEL_CACHE)))


def list_pdf_documents(
    *,
    search: str = "",
    offset: int = 0,
    limit: int | None = None,
    source_group: str = "",
    trust_status: str = "",
    category: str = "",
    status: str = "",
    quality: str = "",
    facets: bool = False,
    sort: str = "",
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
    enrich: bool = True,
    allowed_categories: set[str] | None = None,
) -> dict[str, Any]:
    # ``allowed_categories`` (permission-set scope): ``None`` lists everything;
    # a set restricts rows, totals, and facet counts to those category keys.
    # Read-only listing: skip the defensive deep copy (rows are normalized into
    # fresh dicts per entry anyway); the corpus-scale JSON round trip ran on
    # every Library poll.
    manifest = _load_index_manifest(DB_DIR)
    trust_payload = _load_trust_registry(copy=False)
    trust_documents = trust_payload.get("documents", {}) if isinstance(trust_payload.get("documents"), dict) else {}

    fields = _pdf_source_fields(registry_path=registry_path, processed_dir=processed_dir)
    # Category membership ("general" when no row exists) resolves once for the
    # whole corpus so the row field and the facet filter can never disagree.
    # The store anchors at the module DATA_DIR (call-time global, like
    # registry_path below) so tests can redirect the workspace.
    try:
        category_by_hash = _category_store().memberships_for(list(fields.keys()))
    except Exception:
        category_by_hash = {}

    # Per-category manifests: a category-indexed document's stats live in its
    # category dir's manifest, not the General one; checking only the General
    # manifest flipped every category document to "not_indexed" in the Library.
    # Loaded lazily per category actually present in the corpus.
    category_manifests: dict[str, dict[str, Any]] = {}

    def _manifest_for(row: dict[str, Any]) -> dict[str, Any]:
        cat = str(row.get("category") or GENERAL_CATEGORY_KEY)
        if cat == GENERAL_CATEGORY_KEY:
            return manifest
        if cat not in category_manifests:
            category_manifests[cat] = _load_index_manifest(category_db_dir(DB_DIR, cat))
        return category_manifests[cat]

    rows: list[dict[str, Any]] = []
    trust_by_hash: dict[str, dict[str, Any]] = {}
    for source_hash, item in fields.items():
        row = {"hash": source_hash, **item}
        row["category"] = category_by_hash.get(source_hash, GENERAL_CATEGORY_KEY)
        if str(row.get("status") or "") == "indexed" and not _index_manifest_stats(row, _manifest_for(row)):
            row["status"] = "not_indexed"
        trust_by_hash[source_hash] = _normalize_trust_entry(source_hash, trust_documents.get(source_hash))
        rows.append(row)

    # Quality labels cost a markdown stat + manifest lookup per row, so they
    # are memoized per call: the quality facet, the quality filter, and the
    # enriched page rows share one computation per document.
    quality_labels: dict[str, str] = {}

    def _row_quality_label(item: dict[str, Any]) -> str:
        source_hash = str(item.get("hash") or "")
        label = quality_labels.get(source_hash)
        if label is None:
            trust = trust_by_hash.get(source_hash) or _normalize_trust_entry(
                source_hash, trust_documents.get(source_hash)
            )
            label = str(
                _document_quality(
                    item, manifest=_manifest_for(item), trust=trust, root_dir=root_dir
                ).get("label")
                or "review"
            )
            quality_labels[source_hash] = label
        return label

    # Filter before sorting: the common single-hash lookup would otherwise
    # sort the entire corpus only to keep one row.
    if allowed_categories is not None:
        rows = [
            item
            for item in rows
            if str(item.get("category") or GENERAL_CATEGORY_KEY) in allowed_categories
        ]

    def _count_rows(key_fn) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in rows:
            key = key_fn(item)
            counts[key] = counts.get(key, 0) + 1
        return counts

    # Quality labels for the whole visible corpus are needed whenever the
    # caller asks for facets or the quality filter. Seed from the
    # signature-keyed cache so repeat polls skip the per-document stat walk;
    # on a miss compute once and store.
    quality_filter = (quality or "").strip().lower()
    needs_quality_labels = bool(facets) or bool(quality_filter and quality_filter != "all")
    if needs_quality_labels:
        scope = (
            ",".join(sorted(allowed_categories)) if allowed_categories is not None else "all"
        )
        cache_key = _quality_label_cache_key(
            registry_path=registry_path or PDF_REGISTRY_PATH,
            processed_dir=processed_dir or PROCESSED_DIR,
            root_dir=root_dir,
            data_dir=data_dir,
            scope=scope,
        )
        cached_labels = _quality_labels_cached(cache_key)
        if cached_labels is not None:
            quality_labels.update(cached_labels)
        else:
            for item in rows:
                _row_quality_label(item)
            _quality_labels_store(cache_key, quality_labels)

    # Facet counts answer "what would I see if I picked this value alone": they
    # cover the permission-scoped corpus (after the filter above, before the
    # search and facet filters below), so dropdown numbers stay stable while
    # filtering and a restricted identity never sees out-of-scope counts.
    facet_counts: dict[str, dict[str, int]] = {}
    if facets:
        facet_counts = {
            "status": _count_rows(lambda item: str(item.get("status") or "none")),
            "source_group": _count_rows(
                lambda item: str(
                    trust_by_hash[str(item.get("hash") or "")].get("source_group")
                    or SOURCE_GROUP_UNGROUPED
                )
            ),
            "trust_status": _count_rows(
                lambda item: str(
                    trust_by_hash[str(item.get("hash") or "")].get("review_status")
                    or "unreviewed"
                )
            ),
            "category": _count_rows(
                lambda item: str(item.get("category") or GENERAL_CATEGORY_KEY)
            ),
            "quality": _count_rows(_row_quality_label),
        }

    query = search.strip().lower()
    if query:
        rows = [
            item
            for item in rows
            if query in str(item.get("filename", "")).lower()
            or query in str(item.get("hash", "")).lower()
        ]

    def _trust_value(item: dict[str, Any], key: str) -> str:
        return str(trust_by_hash[str(item.get("hash") or "")].get(key) or "")

    # Default order keeps ungrouped rows first (the review queue); explicit
    # sorts take over from the Library column headers. "-x" reverses.
    sort_key = (sort or "").strip()
    reverse = sort_key.startswith("-")
    if reverse:
        sort_key = sort_key[1:]
    if sort_key == "filename":
        rows.sort(key=lambda item: str(item.get("filename") or "").lower(), reverse=reverse)
    elif sort_key == "updated":
        rows.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=reverse)
    elif sort_key == "created":
        rows.sort(key=lambda item: str(item.get("created_at") or ""), reverse=reverse)
    elif sort_key == "chunks":
        rows.sort(
            key=lambda item: int(
                (_index_manifest_stats(item, _manifest_for(item)) or {}).get("chunk_count") or 0
            ),
            reverse=reverse,
        )
    elif sort_key == "group":
        rows.sort(
            key=lambda item: _trust_value(item, "source_group") or SOURCE_GROUP_UNGROUPED,
            reverse=reverse,
        )
    elif sort_key == "trust":
        rows.sort(
            key=lambda item: _trust_value(item, "review_status") or "unreviewed",
            reverse=reverse,
        )
    elif sort_key == "category":
        # Library category column: group by category key, ties by filename so
        # each category block reads in a stable order.
        rows.sort(
            key=lambda item: (
                str(item.get("category") or GENERAL_CATEGORY_KEY),
                str(item.get("filename") or "").lower(),
            ),
            reverse=reverse,
        )
    else:
        rows.sort(
            key=lambda item: (
                0 if _trust_value(item, "source_group") == SOURCE_GROUP_UNGROUPED else 1,
                str(item.get("filename") or ""),
                str(item.get("hash") or ""),
            )
        )
    # Trust facet filters resolve against the same normalized trust entries the
    # response rows carry, so the Library filters and the rendered badges can
    # never disagree. Untagged rows expose review_status "unreviewed".
    group_filter = (source_group or "").strip().lower()
    if group_filter and group_filter != "all":
        rows = [
            item
            for item in rows
            if str(trust_by_hash[str(item.get("hash") or "")].get("source_group") or SOURCE_GROUP_UNGROUPED)
            == group_filter
        ]
    status_filter = (trust_status or "").strip().lower()
    if status_filter and status_filter != "all":
        rows = [
            item
            for item in rows
            if str(trust_by_hash[str(item.get("hash") or "")].get("review_status") or "unreviewed")
            == status_filter
        ]
    category_filter = (category or "").strip().lower()
    if category_filter and category_filter != "all":
        rows = [
            item
            for item in rows
            if str(item.get("category") or GENERAL_CATEGORY_KEY) == category_filter
        ]
    # Pipeline-status facet: matches the raw registry status the Status column
    # renders, including the listing-time "not_indexed" rewrite above. "none"
    # selects rows with no registry status at all (source-map-only entries).
    status_filter = (status or "").strip().lower()
    if status_filter and status_filter != "all":
        expected_status = "" if status_filter == "none" else status_filter
        rows = [item for item in rows if str(item.get("status") or "") == expected_status]
    # Quality facet (ready/review/not_ready): label semantics live in
    # _document_quality; here it only narrows the listing.
    if quality_filter and quality_filter != "all":
        rows = [item for item in rows if _row_quality_label(item) == quality_filter]
    page = _page_slice(rows, offset=offset, limit=limit, cap=PDFS_MAX_PAGE_SIZE)

    # Enrich (path stats, trust, markdown quality) only the rows on the page so
    # listing cost stays O(page) in disk I/O instead of O(total documents).
    # enrich=False returns the raw rows untouched for internal callers that
    # only need registry/source-map fields (paths, status, filename).
    page_rows: list[dict[str, Any]] = []
    for row in page["rows"]:
        if not enrich:
            page_rows.append(dict(row))
            continue
        source_hash = str(row.get("hash") or "")
        trust = trust_by_hash.get(source_hash) or _normalize_trust_entry(source_hash, trust_documents.get(source_hash))
        item = _pdf_entry_for_response(
            source_hash=source_hash,
            filename=str(row.get("filename", "")),
            status=str(row.get("status", "")),
            upload_path=str(row.get("upload_path", "")),
            source_pdf_path=str(row.get("source_pdf_path", "")),
            processed_markdown_path=str(row.get("processed_markdown_path", "")),
            created_at=str(row.get("created_at", "")),
            updated_at=str(row.get("updated_at", "")),
            last_interrupted_at=str(row.get("last_interrupted_at", "")),
            last_interrupted_job_id=str(row.get("last_interrupted_job_id", "")),
            last_error=str(row.get("last_error", "")),
            root_dir=root_dir,
            data_dir=data_dir,
        )
        item["trust"] = trust
        item["category"] = str(row.get("category") or GENERAL_CATEGORY_KEY)
        # Same manifest the listing-time status rewrite and the quality facet
        # use: a category document's stats live in its category manifest, so
        # the row badge, the filter counts, and the filter itself can never
        # disagree about a document's quality.
        item["quality"] = _document_quality(
            item, manifest=_manifest_for(row), trust=trust, root_dir=root_dir
        )
        page_rows.append(item)
    result: dict[str, Any] = {
        "pdfs": page_rows,
        "total": page["total"],
        "offset": page["offset"],
        "limit": page["limit"],
    }
    if facets:
        result["facets"] = facet_counts
    return result


def _job_scope_category(job: dict[str, Any]) -> str:
    """The category key a job touches, for permission-set scoping (""=General).

    Upload/index jobs carry ``options.category``; transfer jobs carry
    ``options.target_category``. Unparseable values fall back to General so a
    malformed job never widens a restricted identity's view.
    """
    options = job.get("options") if isinstance(job.get("options"), dict) else {}
    raw = str(options.get("target_category") or options.get("category") or "").strip().lower()
    if not raw:
        return GENERAL_CATEGORY_KEY
    try:
        return normalize_category_key(raw)
    except ValueError:
        return GENERAL_CATEGORY_KEY


def list_job_rows(
    *,
    offset: int = 0,
    limit: int | None = 10,
    search: str = "",
    status_filter: str = "all",
    allowed_categories: set[str] | None = None,
) -> dict[str, Any]:
    jobs = job_queue.list_jobs()
    # active_count stays unfiltered: it drives the 2s active-job poll cadence
    # and the global jobs strip, neither of which cares about the table filter.
    active_count = sum(
        1
        for job in jobs
        if str(job.get("status") or "") in {"queued", "running", "paused_for_queries"}
    )
    if status_filter and status_filter != "all":
        if status_filter == "active":
            jobs = [
                job
                for job in jobs
                if str(job.get("status") or "") in {"queued", "running", "paused_for_queries"}
            ]
        else:
            jobs = [job for job in jobs if str(job.get("status") or "") == status_filter]
    query = search.strip().lower()
    if query:
        jobs = [
            job
            for job in jobs
            if query in str(job.get("id", "")).lower()
            or query in str(job.get("status", "")).lower()
            or query in str(job.get("phase", "")).lower()
            or query in str(job.get("error", "")).lower()
            or query in ", ".join(str(name) for name in (job.get("filenames") or [])).lower()
        ]
    if allowed_categories is not None:
        jobs = [job for job in jobs if _job_scope_category(job) in allowed_categories]
    page = _page_slice(jobs, offset=offset, limit=limit, cap=JOBS_MAX_PAGE_SIZE)
    # log_tail (200 lines per job) is excluded from the list response: the 2s
    # active-job poll used to re-ship every visible job's whole tail. The UI
    # hydrates open log panels from GET /api/jobs/{id} instead.
    for job in page["rows"]:
        job.pop("log_tail", None)
    return {
        "jobs": page["rows"],
        "total": page["total"],
        "offset": page["offset"],
        "limit": page["limit"],
        "active_count": active_count,
    }


def resolve_pdf_download_path(
    source_hash: str,
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> tuple[Path, str]:
    # Single-hash lookup against the lightweight merged fields; a full corpus
    # listing here made downloads (and full reingest, which loops over every
    # hash) O(total documents) in path stats per call.
    fields = _pdf_source_fields(registry_path=registry_path, processed_dir=processed_dir)
    match = fields.get(str(source_hash))
    if match is None:
        raise FileNotFoundError(f"PDF not found for source hash: {source_hash}")
    raw_path = str(match.get("upload_path") or match.get("source_pdf_path") or "")
    path = _resolve_pdf_path(raw_path, root_dir=root_dir, data_dir=data_dir)
    if not path.exists():
        raise FileNotFoundError(f"PDF file is missing for source hash: {source_hash}")
    return path, str(match.get("filename") or "") or path.name


def _pdf_document_by_hash(
    source_hash: str,
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    documents = list_pdf_documents(
        search="",
        offset=0,
        limit=None,
        registry_path=registry_path,
        processed_dir=processed_dir,
        root_dir=root_dir,
        data_dir=data_dir,
        # Raw rows: the delete path only reads registry/source-map fields, and
        # enriching the WHOLE corpus (markdown quality reads + path stats per
        # document) just to delete one document is O(corpus) disk I/O.
        enrich=False,
    )["pdfs"]
    match = next((item for item in documents if item.get("hash") == source_hash), None)
    if match is None:
        raise FileNotFoundError(f"PDF not found for source hash: {source_hash}")
    return match, documents


def _legacy_delete_identifiers(
    source_hash: str,
    document: dict[str, Any],
    source_entries: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    legacy_paths: list[str] = []
    legacy_doc_ids: list[str] = []
    for value in (
        document.get("processed_markdown_path"),
        document.get("source_pdf_path"),
        document.get("upload_path"),
        document.get("filename"),
    ):
        text = str(value or "")
        if text:
            legacy_paths.append(text)
    for entry in source_entries:
        for key in ("processed_markdown_path", "source_pdf_path", "source_pdf_name"):
            value = str(entry.get(key, ""))
            if value:
                legacy_paths.append(value)
        markdown_path = Path(str(entry.get("processed_markdown_path", "")))
        if markdown_path.name:
            from src.sectioning import stable_id

            legacy_doc_ids.append(stable_id("doc", markdown_path.stem))
    return sorted(set(legacy_paths)), sorted(set(legacy_doc_ids))


def _source_entries_for_hash(processed_dir: Path, source_hash: str) -> list[dict[str, Any]]:
    documents = load_source_map(processed_dir).get("documents", {})
    return [
        dict(entry)
        for entry in documents.values()
        if isinstance(entry, dict) and str(entry.get("source_hash") or "") == source_hash
    ]


def _delete_source_vectors(
    source_hash: str,
    *,
    document: dict[str, Any],
    source_entries: list[dict[str, Any]],
    db_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_db_dir = Path(db_dir or DB_DIR)
    legacy_paths, legacy_doc_ids = _legacy_delete_identifiers(source_hash, document, source_entries)
    # Sweep every category index: a source's rows live in exactly one category
    # in steady state, but a mid-transfer crash can leave copies in two, and a
    # delete must not leave either behind.
    deleted_total = 0
    remaining_total = 0
    with INDEX_LOCK:
        for sweep_dir in _all_index_db_dirs(resolved_db_dir):
            store = _index_store(sweep_dir)
            if not store.exists():
                continue
            result = store.delete_records_by_source_hash(
                source_hashes=[source_hash],
                legacy_file_paths=legacy_paths,
                legacy_doc_ids=legacy_doc_ids,
            )
            if int(result.get("deleted") or 0):
                model, dim = store.metadata()
                update_index_manifest_sources(
                    sweep_dir,
                    {source_hash: []},
                    embedding_model=model,
                    embedding_dim=dim,
                )
            deleted_total += int(result.get("deleted") or 0)
            remaining_total += int(result.get("remaining") or 0)
    return {"deleted": deleted_total, "remaining": remaining_total}


def _delete_processed_markdown_files(
    source_entries: list[dict[str, Any]],
    *,
    processed_dir: Path,
    root_dir: Path = ROOT_DIR,
) -> int:
    deleted = 0
    processed_root = processed_dir.resolve()
    paths: set[Path] = set()
    for entry in source_entries:
        path = _resolve_workspace_path(str(entry.get("processed_markdown_path", "")), root_dir=root_dir)
        if path is not None:
            paths.add(path)
    for path in paths:
        try:
            resolved = path.resolve()
            resolved.relative_to(processed_root)
        except (OSError, ValueError):
            continue
        if not resolved.exists():
            continue
        try:
            resolved.unlink()
        except PermissionError:
            # Windows: the file may be held open (editor/AV/indexer), which
            # typically denies write sharing too -- the truncation fallback
            # then raises as well and would abort the whole delete mid-way
            # (vectors already gone, registry/trust cleanup never runs).
            # Best-effort truncation keeps the delete traceable in logs
            # without failing the request.
            try:
                resolved.write_text("", encoding="utf-8")
            except OSError:
                logger.warning("Could not delete or truncate locked markdown %s", resolved)
        except OSError:
            continue
        # The page-text sidecar is derived data and must not accumulate after
        # deleting/replacing a source PDF.
        sidecar = resolved.with_suffix(".pages.json")
        try:
            sidecar.relative_to(processed_root)
            sidecar.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        deleted += 1
    return deleted


def _remove_document_trust(source_hash: str, *, trust_path: Path | None = None) -> bool:
    with TRUST_LOCK:
        payload = _load_trust_registry(trust_path)
        documents = payload.setdefault("documents", {})
        removed = documents.pop(source_hash, None)
        if removed is not None:
            _write_trust_registry(payload, trust_path)
            return True
        return False


def _shared_pdf_paths(
    source_hash: str,
    documents: list[dict[str, Any]],
    *,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> set[Path]:
    shared: set[Path] = set()
    for document in documents:
        if str(document.get("hash") or "") == source_hash:
            continue
        for raw_path in (document.get("upload_path"), document.get("source_pdf_path")):
            try:
                shared.add(_resolve_pdf_path(str(raw_path or ""), root_dir=root_dir, data_dir=data_dir).resolve())
            except (FileNotFoundError, PermissionError, OSError):
                continue
    return shared


def _delete_document_pdf_files(
    document: dict[str, Any],
    *,
    shared_paths: set[Path],
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> tuple[int, list[str]]:
    deleted = 0
    errors: list[str] = []
    candidates: set[Path] = set()
    for raw_path in (document.get("upload_path"), document.get("source_pdf_path")):
        try:
            candidates.add(_resolve_pdf_path(str(raw_path or ""), root_dir=root_dir, data_dir=data_dir).resolve())
        except (FileNotFoundError, PermissionError, OSError):
            continue
    for path in candidates:
        if path in shared_paths or not path.exists():
            continue
        try:
            path.unlink()
            deleted += 1
        except OSError as exc:
            errors.append(f"{path}: {exc}")
            continue
        parent = path.parent
        try:
            if _path_is_relative_to(parent, data_dir) and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass
    return deleted, errors


def delete_pdf_document(
    source_hash: str,
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    db_dir: Path | None = None,
    trust_path: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    source_hash = str(source_hash or "").strip()
    if not source_hash:
        raise ValueError("source_hash is required.")
    registry_path = registry_path or PDF_REGISTRY_PATH
    processed_dir = processed_dir or PROCESSED_DIR
    trust_path = trust_path or DOCUMENT_TRUST_PATH
    document, documents = _pdf_document_by_hash(
        source_hash,
        registry_path=registry_path,
        processed_dir=processed_dir,
        root_dir=root_dir,
        data_dir=data_dir,
    )
    source_entries = _source_entries_for_hash(processed_dir, source_hash)
    if document.get("processed_markdown_path") and not source_entries:
        source_entries = [
            {
                "source_hash": source_hash,
                "processed_markdown_path": str(document.get("processed_markdown_path") or ""),
                "source_pdf_path": str(document.get("source_pdf_path") or document.get("upload_path") or ""),
                "source_pdf_name": str(document.get("filename") or ""),
            }
        ]
    vector_result = _delete_source_vectors(
        source_hash,
        document=document,
        source_entries=source_entries,
        db_dir=db_dir,
    )
    clear_overrides_for_sources(Path(db_dir or DB_DIR), {source_hash})
    try:
        # Drop the membership row too; a deleted document belongs to no category.
        _category_store().set_memberships([source_hash], GENERAL_CATEGORY_KEY)
    except ValueError:
        pass
    markdown_deleted = _delete_processed_markdown_files(
        source_entries,
        processed_dir=processed_dir,
        root_dir=root_dir,
    )
    from src.asset_store import ImageAssetStore

    assets_deleted = ImageAssetStore(ASSET_DIR).remove_source_assets(source_hash)
    shared_paths = _shared_pdf_paths(source_hash, documents, root_dir=root_dir, data_dir=data_dir)
    pdfs_deleted, pdf_delete_errors = _delete_document_pdf_files(
        document,
        shared_paths=shared_paths,
        root_dir=root_dir,
        data_dir=data_dir,
    )
    removed_source_entries = remove_source_entries_by_hash(processed_dir, {source_hash})
    registry_entry = PdfRegistry(registry_path).delete_source(source_hash)
    trust_deleted = _remove_document_trust(source_hash, trust_path=trust_path)
    return {
        "source_hash": source_hash,
        "deleted": True,
        "vectors": vector_result,
        "markdown_deleted": markdown_deleted,
        "source_map_deleted": len(removed_source_entries),
        "assets_deleted": assets_deleted,
        "pdfs_deleted": pdfs_deleted,
        "pdf_delete_errors": pdf_delete_errors,
        "registry_deleted": registry_entry is not None,
        "trust_deleted": trust_deleted,
    }


def _reprocess_options_for_source(source_hash: str, *, registry_path: Path = PDF_REGISTRY_PATH) -> dict[str, Any]:
    payload = PdfRegistry(registry_path).load()
    entry = payload.get("pdfs", {}).get(source_hash, {})
    options = entry.get("options") if isinstance(entry, dict) else {}
    return _upload_options_from_form(options if isinstance(options, dict) else {})


def enqueue_source_reprocess(
    source_hash: str,
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    staging_root: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> QueueJob:
    registry_path = registry_path or PDF_REGISTRY_PATH
    processed_dir = processed_dir or PROCESSED_DIR
    staging_root = staging_root or STAGING_DIR
    path, filename = resolve_pdf_download_path(
        source_hash,
        registry_path=registry_path,
        processed_dir=processed_dir,
        root_dir=root_dir,
        data_dir=data_dir,
    )
    actual_hash = sha256_file(path)
    job_id = uuid.uuid4().hex
    staging_dir = staging_root / job_id
    staging_dir.mkdir(parents=True, exist_ok=False)
    staged_name = _safe_filename(filename or path.name)
    staged_path = staging_dir / staged_name
    try:
        shutil.copy2(path, staged_path)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    upload = {
        "filename": staged_name,
        "hash": actual_hash,
        "staging_path": str(staged_path),
    }
    options = _reprocess_options_for_source(source_hash, registry_path=registry_path)
    PdfRegistry(registry_path).register_queued(
        job_id=job_id,
        files=[upload],
        forced_hashes={actual_hash},
        options=options,
    )
    return job_queue.enqueue_upload(
        staging_dir=staging_dir,
        filenames=[staged_name],
        uploads=[upload],
        force_duplicate_hashes=[source_hash],
        job_id=job_id,
        options=options,
    )


def _known_source_hashes(
    *,
    registry_path: Path = PDF_REGISTRY_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> list[str]:
    """All distinct source hashes known from the upload registry and source map."""
    hashes: list[str] = []
    seen: set[str] = set()
    registry_payload = PdfRegistry(registry_path).load()
    for source_hash, entry in registry_payload.get("pdfs", {}).items():
        source_hash = str(source_hash or "")
        if source_hash and source_hash not in seen and isinstance(entry, dict):
            seen.add(source_hash)
            hashes.append(source_hash)
    for entry in load_source_map(processed_dir).get("documents", {}).values():
        if not isinstance(entry, dict):
            continue
        source_hash = str(entry.get("source_hash", ""))
        if source_hash and source_hash not in seen:
            seen.add(source_hash)
            hashes.append(source_hash)
    return hashes


def enqueue_full_reingest(
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    staging_root: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> QueueJob:
    """Queue a full PDF -> Markdown -> index re-run for every known source.

    Re-runs ingestion (PDF extraction) and indexing for all registered PDFs in a
    single upload job. Useful after changing OCR/parser/vision settings or when
    extracted Markdown looks wrong across the board. Existing per-source vectors,
    assets, overrides, and source-map entries for each hash are dropped by the
    upload job's forced-duplicate handling before the fresh extraction runs.
    """
    registry_path = registry_path or PDF_REGISTRY_PATH
    processed_dir = processed_dir or PROCESSED_DIR
    staging_root = staging_root or STAGING_DIR

    source_hashes = _known_source_hashes(
        registry_path=registry_path,
        processed_dir=processed_dir,
    )
    if not source_hashes:
        raise FileNotFoundError("No PDFs are registered to re-ingest.")

    job_id = uuid.uuid4().hex
    staging_dir = staging_root / job_id
    staging_dir.mkdir(parents=True, exist_ok=False)
    filenames: list[str] = []
    uploads: list[dict[str, Any]] = []
    used_names: set[str] = set()

    try:
        # One merged registry+source-map load for the whole loop: calling
        # resolve_pdf_download_path per hash re-read both stores N times
        # (O(n^2) for an N-document corpus).
        fields = _pdf_source_fields(registry_path=registry_path, processed_dir=processed_dir)
        for source_hash in source_hashes:
            match = fields.get(source_hash)
            if match is None:
                continue
            raw_path = str(match.get("upload_path") or match.get("source_pdf_path") or "")
            path = _resolve_pdf_path(raw_path, root_dir=root_dir, data_dir=data_dir)
            if not path.exists():
                continue
            filename = str(match.get("filename") or "") or path.name
            staged_name = _safe_filename(filename or path.name)
            base = staged_name
            counter = 1
            while staged_name.lower() in used_names:
                stem = Path(base).stem
                staged_name = f"{stem}-{counter}.pdf"
                counter += 1
            used_names.add(staged_name.lower())
            staged_path = staging_dir / staged_name
            shutil.copy2(path, staged_path)
            filenames.append(staged_name)
            uploads.append(
                {
                    "filename": staged_name,
                    "hash": source_hash,
                    "staging_path": str(staged_path),
                }
            )
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    if not uploads:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise FileNotFoundError("No source PDF files could be located to re-ingest.")

    options = _upload_options_from_form({})
    file_uploads = [
        {
            "filename": str(upload["filename"]),
            "hash": str(upload["hash"]),
            "staging_path": str(upload["staging_path"]),
            "source_group": SOURCE_GROUP_UNGROUPED,
        }
        for upload in uploads
    ]
    PdfRegistry(registry_path).register_queued(
        job_id=job_id,
        files=file_uploads,
        forced_hashes=set(source_hashes),
        options=options,
    )
    return job_queue.enqueue_upload(
        staging_dir=staging_dir,
        filenames=filenames,
        uploads=file_uploads,
        force_duplicate_hashes=sorted(source_hashes),
        job_id=job_id,
        options=options,
    )


def _source_markdown_path(
    source_hash: str,
    *,
    processed_dir: Path | None = None,
    root_dir: Path = ROOT_DIR,
) -> Path | None:
    """Resolve the processed Markdown file backing a source hash, if any."""
    processed_dir = processed_dir or PROCESSED_DIR
    documents = load_source_map(processed_dir).get("documents", {})
    for entry in documents.values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("source_hash", "")) != str(source_hash):
            continue
        path = _resolve_workspace_path(str(entry.get("processed_markdown_path", "")), root_dir=root_dir)
        if path is not None:
            return path
    return None


def enqueue_source_reindex(
    source_hash: str,
    *,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
    root_dir: Path = ROOT_DIR,
    data_dir: Path = DATA_DIR,
) -> QueueJob:
    """Queue an index-only rebuild for a source using its existing Markdown.

    Unlike ``enqueue_source_reprocess``, ingestion (PDF -> Markdown) is skipped;
    the source's processed Markdown must already exist. Existing vectors for the
    source are dropped by the job so the index is genuinely rebuilt.
    """
    registry_path = registry_path or PDF_REGISTRY_PATH
    processed_dir = processed_dir or PROCESSED_DIR
    markdown_path = _source_markdown_path(source_hash, processed_dir=processed_dir, root_dir=root_dir)
    if markdown_path is None or not markdown_path.exists():
        raise FileNotFoundError(f"No processed Markdown to re-index for source hash: {source_hash}")
    options = _reprocess_options_for_source(source_hash, registry_path=registry_path)
    return job_queue.enqueue_reindex_source(source_hashes=[source_hash], options=options)


QueueJob = import_split_class("src.web_app_classes.queue_job", "QueueJob")
QueueJob.__module__ = __name__


RagJobQueue = import_split_class("src.web_app_classes.rag_job_queue", "RagJobQueue")
RagJobQueue.__module__ = __name__


ChatRequest = import_split_class("src.web_app_classes.chat_request", "ChatRequest")
ChatRequest.__module__ = __name__


ChatTurn = import_split_class("src.web_app_classes.chat_request", "ChatTurn")
ChatTurn.__module__ = __name__


IndexUpdateRequest = import_split_class("src.web_app_classes.index_update_request", "IndexUpdateRequest")
IndexUpdateRequest.__module__ = __name__


IndexDeleteRequest = import_split_class("src.web_app_classes.index_delete_request", "IndexDeleteRequest")
IndexDeleteRequest.__module__ = __name__


IndexVectorSearchRequest = import_split_class("src.web_app_classes.index_vector_search_request", "IndexVectorSearchRequest")
IndexVectorSearchRequest.__module__ = __name__


ReindexRequest = import_split_class("src.web_app_classes.reindex_request", "ReindexRequest")
ReindexRequest.__module__ = __name__


RestoreBackupRequest = import_split_class("src.web_app_classes.restore_backup_request", "RestoreBackupRequest")
RestoreBackupRequest.__module__ = __name__


DocumentTrustRequest = import_split_class("src.web_app_classes.document_trust_request", "DocumentTrustRequest")
DocumentTrustRequest.__module__ = __name__

AutoTagRequest = import_split_class("src.web_app_classes.auto_tag_request", "AutoTagRequest")
AutoTagRequest.__module__ = __name__


AdminApiKeyCreateRequest = import_split_class("src.web_app_classes.admin_api_key_request", "AdminApiKeyCreateRequest")
AdminApiKeyCreateRequest.__module__ = __name__


AdminApiKeyStatusRequest = import_split_class("src.web_app_classes.admin_api_key_request", "AdminApiKeyStatusRequest")
AdminApiKeyStatusRequest.__module__ = __name__


AdminApiKeyRoleRequest = import_split_class("src.web_app_classes.admin_api_key_request", "AdminApiKeyRoleRequest")
AdminApiKeyRoleRequest.__module__ = __name__


AdminApiKeyPermissionSetRequest = import_split_class("src.web_app_classes.admin_api_key_request", "AdminApiKeyPermissionSetRequest")
AdminApiKeyPermissionSetRequest.__module__ = __name__


PermissionSetCreateRequest = import_split_class("src.web_app_classes.admin_api_key_request", "PermissionSetCreateRequest")
PermissionSetCreateRequest.__module__ = __name__


PermissionSetUpdateRequest = import_split_class("src.web_app_classes.admin_api_key_request", "PermissionSetUpdateRequest")
PermissionSetUpdateRequest.__module__ = __name__


class BulkDocumentTrustRequest(BaseModel):
    source_hashes: list[str] = Field(default_factory=list)
    # Either a group tag or a review verdict (or both) must be supplied.
    source_group: str | None = None
    review_status: str | None = None
    reviewed_by: str | None = None


class BulkPdfHashesRequest(BaseModel):
    source_hashes: list[str] = Field(default_factory=list)


RenderRequest = import_split_class("src.web_app_classes.render_request", "RenderRequest")
RenderRequest.__module__ = __name__


def _model_dump(model: BaseModel) -> dict[str, Any]:
    dumper = getattr(model, "model_dump", None)
    if callable(dumper):
        return dumper()
    return model.dict()


# Lazily constructed, module-level markdown renderer + LaTeX converter.
# ``/api/render`` is hit ~10x/second during chat streaming, so constructing a fresh
# ``MarkdownIt`` and re-resolving the converter import on every call is wasteful.
_MARKDOWN_RENDERER: Any = None
_LATEX_TO_MATHML: Any = None
_MATH_PATTERN = re.compile(
    r"(?s)\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$(?!\s)(.+?)(?<!\s)(?<!\\)\$"
)


def _ensure_markdown_renderer() -> None:
    global _MARKDOWN_RENDERER, _LATEX_TO_MATHML
    if _MARKDOWN_RENDERER is None:
        from latex2mathml.converter import convert as latex_to_mathml
        from markdown_it import MarkdownIt

        _LATEX_TO_MATHML = latex_to_mathml
        _MARKDOWN_RENDERER = MarkdownIt("commonmark", {"html": False, "linkify": False})


def render_markdown_text(text: str) -> str:
    _ensure_markdown_renderer()

    math_blocks: list[str] = []
    # Per-call random token so a document that literally contains a
    # placeholder-shaped string ("@@RAG_MATH_0@@") cannot hijack the
    # substitution loop and swap in a different formula.
    token = uuid.uuid4().hex[:8]

    def replace_math(match: re.Match[str]) -> str:
        latex = next(group for group in match.groups() if group is not None)
        display = "block" if match.group(1) is not None or match.group(2) is not None else "inline"
        placeholder = f"@@RAG_MATH_{token}_{len(math_blocks)}@@"
        try:
            math_blocks.append(_LATEX_TO_MATHML(latex.strip(), display=display))
        except Exception:
            math_blocks.append(html.escape(match.group(0)))
        return placeholder

    protected = _MATH_PATTERN.sub(replace_math, text)
    rendered = _MARKDOWN_RENDERER.render(protected)
    for index, math_html in enumerate(math_blocks):
        rendered = rendered.replace(f"@@RAG_MATH_{token}_{index}@@", math_html)
    return rendered


job_queue = RagJobQueue(
    max_workers=SERVER_CONFIG.get("job_workers", DEFAULT_JOB_WORKERS),
    query_wait_timeout_seconds=SERVER_CONFIG.get(
        "query_wait_timeout_seconds", DEFAULT_QUERY_WAIT_TIMEOUT_SECONDS
    ),
)


def recover_pending_upload_jobs_on_startup() -> dict[str, Any]:
    return job_queue.recover_pending_uploads()


# Server shutdown ("stop the machine" button).
#
# POST /api/server/shutdown is strictly loopback-only -- deliberately stricter
# than the update endpoints (which also honor the configured bind host):
# stopping the server is the one capability that must never be reachable over
# the LAN, regardless of API-key role. The request only ARMS the shutdown; a
# countdown thread then finalizes active jobs (terminal bookkeeping so startup
# recovery cannot resurrect them) and asks uvicorn for a graceful stop via
# SIGINT, whose lifespan shutdown re-runs the (idempotent) finalization.
_SERVER_SHUTDOWN_MIN_DELAY_SECONDS = 5.0
_SERVER_SHUTDOWN_MAX_DELAY_SECONDS = 300.0
# Default countdown >= the default health-poll interval (60s), so every open
# UI is guaranteed to see the shutdown banner before the server stops.
_SERVER_SHUTDOWN_DEFAULT_DELAY_SECONDS = 60.0
# Graceful shutdown can hang on a stuck in-flight response (e.g. a wedged chat
# stream holding its connection). Job finalization has already run by the time
# the exit is requested, so a hard exit at the deadline is safe.
_SERVER_SHUTDOWN_WATCHDOG_SECONDS = 30.0

_SERVER_SHUTDOWN_LOCK = threading.Lock()
_SERVER_SHUTDOWN_STATE: dict[str, Any] = {"active": False}


def _server_shutdown_public_state() -> dict[str, Any] | None:
    with _SERVER_SHUTDOWN_LOCK:
        return dict(_SERVER_SHUTDOWN_STATE) if _SERVER_SHUTDOWN_STATE.get("active") else None


def _trigger_graceful_exit() -> None:
    # uvicorn installs a SIGINT handler (signal.signal fallback on Windows);
    # raising it from this worker thread runs that handler in the main thread
    # at the next interpreter checkpoint (the serve loop wakes every ~100ms)
    # and starts the normal graceful shutdown: stop accepting connections,
    # drain in-flight requests, run the lifespan shutdown section, exit.
    signal.raise_signal(signal.SIGINT)


def _perform_server_shutdown(delay_seconds: float) -> None:
    deadline = time.monotonic() + delay_seconds
    # Sleep in slices against the live state so the countdown stays observable
    # (and a future "abort shutdown" could flip it off before the point of no
    # return, e.g. from tests).
    while True:
        with _SERVER_SHUTDOWN_LOCK:
            if not _SERVER_SHUTDOWN_STATE.get("active"):
                return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.25, remaining))
    with _SERVER_SHUTDOWN_LOCK:
        if not _SERVER_SHUTDOWN_STATE.get("active"):
            return
    logger.warning("Shutdown countdown elapsed: finalizing active jobs before exit.")
    try:
        finalized = job_queue.shutdown_finalize()
        if finalized.get("finalized"):
            logger.info(
                "Shutdown finalized %d active job(s) (%d forced).",
                finalized["finalized"], finalized["forced"],
            )
    except Exception:  # noqa: BLE001 - never leave the exit trigger un-armed
        logger.exception("Shutdown job finalization failed; exiting anyway.")
    watchdog = threading.Timer(_SERVER_SHUTDOWN_WATCHDOG_SECONDS, os._exit, args=(0,))
    watchdog.daemon = True
    watchdog.start()
    _trigger_graceful_exit()


def request_server_shutdown(delay_seconds: float) -> dict[str, Any]:
    """Arm the shutdown countdown (idempotent; the first request wins)."""
    now = datetime.now(timezone.utc)
    shutdown_at = now + timedelta(seconds=delay_seconds)
    with _SERVER_SHUTDOWN_LOCK:
        if _SERVER_SHUTDOWN_STATE.get("active"):
            return dict(_SERVER_SHUTDOWN_STATE)
        state = {
            "active": True,
            "requested_at": now.isoformat(timespec="seconds"),
            "shutdown_at": shutdown_at.isoformat(timespec="seconds"),
            "delay_seconds": delay_seconds,
        }
        _SERVER_SHUTDOWN_STATE.update(state)
    threading.Thread(
        target=_perform_server_shutdown,
        args=(delay_seconds,),
        daemon=True,
        name="server-shutdown",
    ).start()
    return dict(state)


def _start_local_chat_model_warmup() -> None:
    """Pre-load the local Ollama chat model in a background thread.

    A cold model load on a small GPU can take minutes; without warm-up the
    first user query pays that load inside its request timeout and times out.
    Fires for the chat model and, when it resolves to a different local tag,
    the planner model as well. Fire-and-forget: any failure just means the
    first query loads the model.
    """
    try:
        from src import llm_api

        if llm_api.active_backend() != "ollama":
            return
        # [models].llm_model is what /api/chat requests carry; planner_model
        # only matters when the planner resolves to a distinct local model.
        chat_model = llm_api.resolve_local_model(CHAT_CONFIG.get("llm_model") or "")
        planner_model = llm_api.resolve_local_model(CHAT_CONFIG.get("planner_model") or "")
        models = [m for m in dict.fromkeys((chat_model, planner_model)) if m]
        if not models:
            return
        keep_alive = str(CHAT_CONFIG.get("ollama_keep_alive") or "")

        def _warm(model: str) -> None:
            try:
                payload = json.dumps(
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": "Ready?"}],
                        "stream": False,
                        **({"keep_alive": keep_alive} if keep_alive else {}),
                    }
                ).encode("utf-8")
                request = urllib.request.Request(
                    f"{str(CHAT_CONFIG.get('ollama_host') or 'http://127.0.0.1:11434').rstrip('/')}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=600.0) as response:
                    response.read()
            except Exception:
                logger.debug("Local chat model warm-up skipped/failed", exc_info=True)

        def _warm_all() -> None:
            for model in models:
                # Serial loads: two models loading concurrently on one small
                # GPU thrash VRAM and can push each other into CPU offload.
                _warm(model)

        threading.Thread(target=_warm_all, daemon=True, name="ollama-chat-warmup").start()
    except Exception:
        logger.debug("Could not start local chat model warm-up", exc_info=True)


def _acquire_web_ui_instance_lock():
    """Hold an exclusive lock file for this web-UI process's whole lifetime.

    Two uvicorn instances sharing one data directory is not supported: both
    run job-recovery and both spawn queue workers, which is how concurrent
    indexing/publish races (and stale reader handles) happened historically.
    Set RAG_ALLOW_MULTIPLE_WEB_INSTANCES=1 to opt out explicitly.
    """
    import portalocker

    if os.environ.get("RAG_ALLOW_MULTIPLE_WEB_INSTANCES", "").strip() == "1":
        return None
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = DATA_DIR / ".web_ui_instance.lock"
    handle = open(lock_path, "a+", encoding="utf-8")
    lock = portalocker.Lock(str(lock_path), timeout=0, flags=portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING)
    try:
        lock.acquire()
    except Exception:
        handle.close()
        return None
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}")
        handle.flush()
    except OSError:
        pass
    return {"lock": lock, "handle": handle}


_STARTUP_NOTICES: list[str] = []
_METRICS_SAMPLER_STOP = threading.Event()
_BACKUP_SCHEDULER_STOP = threading.Event()


def _collect_startup_notices() -> None:
    """Record leftover interrupted-swap components for the Admin dashboard.

    Startup already repairs these automatically; surfacing them tells the
    operator the index needed repair instead of hiding the event in a log.
    """
    try:
        for candidate in Path(DB_DIR).parent.glob(".index_rollover_*"):
            _STARTUP_NOTICES.append(
                f"Interrupted index swap recovered from {candidate.name}; "
                "verify retrieval works, then delete the directory."
            )
            break
    except OSError:
        pass


def _sweep_old_job_logs(*, keep_days: int = 30) -> int:
    """Delete job log files older than keep_days. Returns removed count."""
    removed = 0
    cutoff = time.time() - keep_days * 86400
    try:
        for log_file in (ROOT_DIR / "logs").glob("job_*.log"):
            try:
                if log_file.stat().st_mtime < cutoff:
                    log_file.unlink()
                    removed += 1
            except OSError:
                continue
    except OSError:
        pass
    return removed


def _newest_backup_age_hours() -> float | None:
    backups_dir = DB_DIR / "backups"
    try:
        candidates = [entry for entry in backups_dir.iterdir() if entry.is_dir()]
    except OSError:
        return None
    if not candidates:
        return None
    # A concurrently pruned/renamed backup can vanish between iterdir() and
    # stat(); skipping vanished entries keeps this a snapshot instead of a
    # FileNotFoundError that would kill the scheduler thread (auto-backup
    # would then stay silently disabled until restart).
    mtimes: list[float] = []
    for entry in candidates:
        try:
            mtimes.append(entry.stat().st_mtime)
        except OSError:
            continue
    if not mtimes:
        return None
    return (time.time() - max(mtimes)) / 3600.0


def _backup_scheduler_loop(stop_event: threading.Event, interval_hours: int) -> None:
    # Check hourly; enqueue a backup when the newest one is older than the
    # configured interval. enqueue_backup applies its own blockers (active work).
    while not stop_event.is_set():
        stop_event.wait(3600)
        if stop_event.is_set() or interval_hours <= 0:
            continue
        try:
            age = _newest_backup_age_hours()
            if age is not None and age < interval_hours:
                continue
            job = job_queue.enqueue_backup()
            logger.info("Auto-backup enqueued: job %s", getattr(job, "id", "?"))
        except Exception:  # noqa: BLE001 - scheduler must never crash the app
            logger.exception("Auto-backup enqueue failed; will retry next hour.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    instance_lock = _acquire_web_ui_instance_lock()
    if instance_lock is None and os.environ.get("RAG_ALLOW_MULTIPLE_WEB_INSTANCES", "").strip() != "1":
        raise RuntimeError(
            "Another web UI instance already holds the lock on this data directory "
            f"({DATA_DIR / '.web_ui_instance.lock'}). Stop it first, or set "
            "RAG_ALLOW_MULTIPLE_WEB_INSTANCES=1 to opt out of the guard."
        )
    # Configure a persistent server log so background-worker errors and
    # startup recovery are diagnosable after a crash (the in-memory job-log
    # tail is lost on restart). Best-effort: a read-only workspace won't fail.
    # When [logging].file already points here, setup_job_logging reuses the
    # system logger's rotating handler for the same file instead of opening a
    # second one.
    try:
        setup_job_logging(ROOT_DIR / "logs" / "server.log")
    except OSError:
        pass
    logger.info(
        "Web server starting: pid=%d host=%s port=%s data_dir=%s db_dir=%s",
        os.getpid(),
        SERVER_CONFIG["host"],
        SERVER_CONFIG["port"],
        DATA_DIR,
        DB_DIR,
    )
    # Recover crash-orphaned publish components BEFORE the GC sweep and
    # before job recovery re-enqueues interrupted builds, so the repair can
    # never race a live one.
    try:
        _repair_preserved_components(DB_DIR)
        _warn_stranded_rollover_dirs(DB_DIR)
        _collect_startup_notices()
    except Exception:  # noqa: BLE001 - repair must never block startup
        logger.exception("Preserved-component repair failed; continuing.")
    removed_logs = _sweep_old_job_logs()
    if removed_logs:
        logger.info("Swept %d job log(s) older than 30 days.", removed_logs)
    # Reclaim abandoned staged index builds BEFORE job recovery re-enqueues
    # interrupted builds, so the sweep can never race a live one.
    try:
        _gc_staged_build_dirs(DB_DIR)
    except Exception:  # noqa: BLE001 - GC must never block startup
        logger.exception("Staged index dir GC failed; continuing.")
    recover_pending_upload_jobs_on_startup()
    _start_local_chat_model_warmup()
    _METRICS_SAMPLER_STOP.clear()
    threading.Thread(
        target=_metrics_sampler_loop, args=(_METRICS_SAMPLER_STOP,), daemon=True
    ).start()

    try:
        from src.config import load_config

        auto_backup_hours = int(
            getattr(load_config(_default_config_path()).backups, "auto_backup_hours", 0) or 0
        )
    except Exception:
        auto_backup_hours = 0
    _BACKUP_SCHEDULER_STOP.clear()
    if auto_backup_hours > 0:
        threading.Thread(
            target=_backup_scheduler_loop,
            args=(_BACKUP_SCHEDULER_STOP, auto_backup_hours),
            daemon=True,
        ).start()
        logger.info("Auto-backup enabled: every %d h (when the newest is older).", auto_backup_hours)

    yield
    _METRICS_SAMPLER_STOP.set()
    _BACKUP_SCHEDULER_STOP.set()
    # Graceful-shutdown job finalization: a deliberate stop must not look like
    # a crash. Without this, startup recovery re-enqueues every job that was
    # still queued/running and re-runs indexing from scratch on the next boot.
    # Hard kills (power loss, TerminateProcess) skip this section entirely, so
    # genuine crash recovery still works.
    try:
        finalized = job_queue.shutdown_finalize()
        if finalized.get("finalized"):
            logger.info(
                "Shutdown finalized %d active job(s) (%d forced).",
                finalized["finalized"], finalized["forced"],
            )
    except Exception:  # noqa: BLE001 - finalization must never block shutdown
        logger.exception("Job finalization during shutdown failed; continuing.")
    try:
        terminate_child_subprocesses(grace_seconds=5.0)
    except Exception:  # noqa: BLE001 - best effort, mirrors the update path
        pass
    # Persist any in-flight API-key usage counters so a restart does not lose
    # the tail of usage accounting (the tracker only flushes on a throttle).
    authenticator = globals().get("api_authenticator")
    if authenticator is not None:
        try:
            authenticator.usage.flush()
        except Exception:
            pass
    logger.info("Web server stopped cleanly: pid=%d", os.getpid())


app = FastAPI(title="Local FSAE RAG Pipeline", lifespan=lifespan)
class _RevalidatingStaticFiles(StaticFiles):
    """StaticFiles that always revalidate in the browser.

    Without Cache-Control, Chromium heuristic-caches JS/CSS for minutes to
    hours, so working-tree edits (and any deploy not changing the git sha)
    serve stale modules that the site-version prompt cannot detect. no-cache
    keeps the efficient 304 revalidation via ETag/Last-Modified while never
    hiding fresh content -- the right trade for a single-host local app.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", _RevalidatingStaticFiles(directory=WEB_DIR), name="static")


# API-token / API-key auth middleware.
#
# Two credential types, same transport (``X-API-Token`` header or ``?token=``
# query param):
#   1. The legacy single shared ``[server] api_token`` -- still honored as an
#      admin/owner *master bypass* (no per-key identity needed). Kept as the
#      ``_API_TOKEN`` module global so existing tests can monkeypatch it.
#   2. Per-user API keys issued by ``scripts/manage_api_keys.py`` and validated
#      against the hashed-key store (``data/.api_keys.json``) via the
#      ``api_authenticator`` module global.
#
# Gating matches the established posture: only state-changing requests
# (POST/PUT/DELETE/PATCH) to /api/* are gated; all GETs and the root/static
# paths stay open so the UI loads and health/poll endpoints work. The only GET
# that requires auth is the admin endpoint ``GET /api/admin/api-keys``, which is
# gated explicitly inside its handler. ``/api/render`` stays exempt (it is POST
# but read-only). ``/api/chat/stream`` IS gated: it is the most expensive
# endpoint in the app (LLM + GPU + corpus answers), the browser fetch that
# establishes the stream carries the X-API-Token header just fine
# (web/js/chat.js applyApiKeyHeaders), and leaving it open would let any
# reachable host burn model compute and read corpus-derived answers while
# bypassing the per-key rate limiter.
#
# AUTH IS ALWAYS ON: there is no open mode. Requests from the local machine
# (effective client IP loopback) are auto-authenticated as a full-admin
# localhost identity before any credential check. Every other client must
# present the master ``[server] api_token`` or a valid per-key API key, whose
# permission set scopes category access (see _identity_allowed_categories).
# ``GET /api/pdfs/{hash}/download|/view`` are gated too (media navigation
# cannot send headers, so those links carry ``?token=``; see core.js). The
# per-PDF asset routes (``/api/assets/``) stay open -- <img> tags cannot carry
# credentials and the individual extracted images are low-value next to the
# full corpus; a documented limitation, not an oversight.
_API_TOKEN = str(SERVER_CONFIG.get("api_token") or "").strip()
# Loopback clients are auto-authenticated as full admin unless this is switched
# off in config. Read dynamically (like _API_TOKEN) so tests can flip it.
_LOCALHOST_AUTO_AUTH = bool(API_KEYS_CONFIG.get("localhost_auto_auth", True))
_MUTATING_METHODS = {"POST", "PUT", "DELETE", "PATCH"}
# POST routes treated as read-only (Markdown render). They read nothing
# sensitive and never mutate server state, so they stay ungated even when auth
# is configured.
_NON_MUTATING_POST_PATHS = {"/api/render"}
# GET routes that exfiltrate bulk data or server internals and so are gated.
# Most GETs (health, update status) stay open; these stream the entire index or
# expose filesystem paths/config and are full-corpus or server-recon surfaces.
_SENSITIVE_GET_PATHS = {"/api/index/stream", "/api/metrics", "/api/metrics/history", "/api/feedback"}

# Prefix-gated GETs: these routes expose the corpus (full chunk text, PDF
# registry, job history). They are fetch-based, so the UI carries its
# credential in the X-API-Token header and keeps working.
_SENSITIVE_GET_PREFIXES = (
    "/api/pdfs",
    "/api/index",
    "/api/jobs",
    "/api/uploads/check-hash",
    # Categories expose labels plus absolute per-category db_dir paths, and
    # chunk_status discloses staged filenames for a known upload id.
    "/api/categories",
    "/api/uploads/chunk_status",
)
# Media navigations for full-document content (<a href> download/view) cannot
# carry headers, so those links carry ``?token=`` instead (core.js appends it
# for non-loopback use). Asset images (<img src> inside rendered answers) stay
# open: documented limitation.
_SENSITIVE_GET_EXEMPT_PREFIXES = ("/api/assets/",)

# Endpoints that count toward per-key usage stats: real work only (queries and
# uploads). Everything else that requires auth -- above all the /api/jobs and
# /api/categories GETs that every open UI tab polls -- stays gated and
# rate-limited, but polling no longer inflates the usage counter.
_TRACKED_USAGE_PATHS = frozenset(
    {
        "/api/chat/stream",
        "/api/index/vector-search",
        "/api/uploads",
        "/api/uploads/direct",
        "/api/uploads/chunk",
        "/api/uploads/complete",
    }
)


def _is_sensitive_get(path: str) -> bool:
    if path in _SENSITIVE_GET_PATHS:
        return True
    if path.startswith(_SENSITIVE_GET_EXEMPT_PREFIXES):
        return False
    return path.startswith(_SENSITIVE_GET_PREFIXES)

api_authenticator: ApiKeyAuthenticator | None = (
    create_default_authenticator(
        DATA_DIR,
        default_rate_limit=API_KEYS_CONFIG["rate_limit_per_minute"],
        persist_interval=API_KEYS_CONFIG["usage_persist_interval"],
        window_seconds=RATE_WINDOW_SECONDS,
    )
    if API_KEYS_CONFIG["enabled"]
    else None
)


def _client_ip(request: Request) -> str | None:
    """Client IP for usage attribution.

    ``X-Forwarded-For`` is honored only from loopback clients (a local
    reverse proxy); a direct LAN client can otherwise spoof another
    identity's usage attribution.
    """
    forwarded = request.headers.get("X-Forwarded-For")
    client_host = request.client.host if request.client else ""
    if forwarded and _is_loopback_host(client_host):
        return forwarded.split(",")[0].strip() or None
    return client_host or None


def _resolve_api_credential(request: Request) -> str:
    """Extract the supplied credential from the header or ``?token=`` query.

    The query fallback exists for EventSource-style consumers that cannot set
    headers; those are GET-only, so mutating methods must present the header.
    (A token embedded in a URL also leaks into access logs and browser
    history, so it is never accepted for state-changing requests.)
    """
    header = request.headers.get("X-API-Token")
    if header:
        return header
    if request.method in {"GET", "HEAD"}:
        return request.query_params.get("token") or ""
    return ""


def _origin_allowed(origin: str | None, request: Request) -> bool:
    """Same-origin check for state-changing browser requests (CSRF guard).

    A malicious page can fire bodyless ``fetch(..., {mode: "no-cors"})`` POSTs
    at loopback endpoints with no preflight, so the auth middleware is the only
    line of defense in the zero-config state; its loopback checks cannot help
    because a CSRF POST arrives FROM the victim's browser on 127.0.0.1.
    Browsers attach an ``Origin`` header to cross-site POSTs, and same-origin
    fetches carry the server's own origin, so rejecting mismatches closes the
    hole. Non-browser clients (curl, scripts, reverse-proxied same-origin
    traffic) send no ``Origin`` and are unaffected.
    """
    if not origin:
        return True
    try:
        parts = urllib.parse.urlsplit(origin)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    host_header = (request.headers.get("host") or "").strip().lower()
    if not host_header:
        return False
    origin_netloc = (parts.netloc or "").lower()

    def _strip_default_port(netloc: str, scheme: str) -> str:
        if scheme == "http" and netloc.endswith(":80"):
            return netloc[:-3]
        if scheme == "https" and netloc.endswith(":443"):
            return netloc[:-4]
        return netloc

    return (
        _strip_default_port(origin_netloc, parts.scheme)
        == _strip_default_port(host_header, parts.scheme)
    )


@app.middleware("http")
async def _enforce_api_token(request: Request, call_next):
    path = request.url.path
    # Only /api/* is gated; static assets and the root page are always open.
    if not path.startswith("/api/"):
        return await call_next(request)
    # Gate state-changing methods plus sensitive GETs (full-corpus index
    # stream, metrics + history, and the fetch-based corpus/job listings -- see
    # _is_sensitive_get). Health, update status, the read-only POST
    # (/api/render), and asset images stay open; PDF download/view are gated
    # and carried by ?token= links. The admin GET /api/admin/api-keys is gated
    # inside its own handler (role-restricted). Chat streaming is a POST, so it
    # is gated like every other state-changing route.
    is_mutating = request.method in _MUTATING_METHODS and path not in _NON_MUTATING_POST_PATHS
    is_sensitive_get = request.method == "GET" and _is_sensitive_get(path)
    # CSRF guard: a cross-origin browser request must never reach a
    # state-changing endpoint, regardless of auth state. This also covers the
    # localhost identity below: a CSRF POST arrives FROM the victim's browser
    # on 127.0.0.1 and must not inherit its admin powers.
    if is_mutating and not _origin_allowed(request.headers.get("origin"), request):
        return JSONResponse(
            status_code=403,
            content={"detail": "Cross-origin request rejected."},
        )
    if not (is_mutating or is_sensitive_get):
        return await call_next(request)

    # Localhost auto-auth: the operator on the server machine is trusted with
    # the full-admin identity (category management, key issuing). XFF is only
    # honored from loopback peers, so a reverse-proxied external client
    # resolves to its real address and does NOT get the local identity.
    if globals().get("_LOCALHOST_AUTO_AUTH", True) and _is_loopback_host(_client_ip(request) or ""):
        request.state.api_identity = local_auth_result(
            default_rate_limit=int(API_KEYS_CONFIG["rate_limit_per_minute"])
        )
        return await call_next(request)

    # Read the master token dynamically (not via closure) so tests can patch it.
    master_token = (globals().get("_API_TOKEN") or "").strip()
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        # Per-key auth is disabled ([api_keys] enabled = false). Remote clients
        # can only pass with the master token, when one is configured.
        supplied = _resolve_api_credential(request)
        if (
            master_token
            and supplied
            and hmac.compare_digest(supplied.encode("utf-8"), master_token.encode("utf-8"))
        ):
            request.state.api_identity = AuthResult(
                key_id=MASTER_KEY_ID,
                role=ROLE_ADMIN,
                label="master",
                rate_limit_per_minute=int(API_KEYS_CONFIG["rate_limit_per_minute"]),
                is_master=True,
                permission_set=PERMSET_ADMIN,
            )
            return await call_next(request)
        return JSONResponse(
            status_code=401,
            content={"detail": "API key authentication is disabled on this server; "
                               "access is limited to the local machine."},
        )

    supplied = _resolve_api_credential(request)
    try:
        result, rejection = authenticator.authenticate(
            supplied,
            master_token=master_token,
            client_ip=_client_ip(request),
            # Rate limiting still applies to every gated request, but only the
            # real-work endpoints above are metered into the usage counters.
            track=path in _TRACKED_USAGE_PATHS,
        )
    except RateLimitExceeded as exc:
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Try again shortly."},
            headers={"Retry-After": str(exc.retry_after)},
        )
    if result is None:
        # Auth is active but the credential is invalid/expired/disabled.
        # (authenticate no longer has an "auth disabled" pass-through mode.)
        detail = rejection.detail if rejection is not None else "Invalid or missing API key."
        status = rejection.status_code if rejection is not None else 401
        return JSONResponse(status_code=status, content={"detail": detail})
    # Authenticated (master bypass or a valid API key). Stash the identity for
    # the category-scoping and admin helpers downstream.
    request.state.api_identity = result
    return await call_next(request)


# Request body-size cap middleware.
#
# uvicorn has no `limit_max_request_bytes` option (that kwarg crashes startup).
# Starlette has no built-in body limit either, so we enforce it here: any
# request whose declared Content-Length exceeds the cap -- or whose streamed
# body exceeds it when Content-Length is absent -- is rejected with 413 before
# the handler buffers the full body into memory. GETs and other bodyless
# methods pass through. This protects the multipart upload endpoints; the
# chunked-upload endpoint additionally enforces its own app-level cap.
@app.middleware("http")
async def _enforce_request_body_limit(request: Request, call_next):
    method = request.method.upper()
    if method in {"GET", "HEAD", "OPTIONS"}:
        return await call_next(request)
    configured = globals().get("MAX_REQUEST_BYTES")
    max_bytes = _default_max_request_bytes() if configured is None else int(configured)
    if max_bytes <= 0:  # 0 (or negative) disables the cap entirely
        return await call_next(request)

    # Fast path: reject up front when the client declared an oversized body.
    try:
        declared = int(request.headers.get("content-length") or 0)
    except (TypeError, ValueError):
        declared = 0
    if declared and declared > max_bytes:
        return JSONResponse(
            status_code=413,
            content={"detail": f"Request body exceeds limit ({declared} > {max_bytes} bytes)."},
        )

    # Slow path: no Content-Length (chunked transfer). Wrap the receive callable
    # so we accumulate body size as it streams and abort once it exceeds.
    received = request._receive
    total = 0
    oversize = False

    async def sized_receive():
        nonlocal total, oversize
        message = await received()
        if message.get("type") == "http.request":
            body = message.get("body", b"") or b""
            total += len(body)
            if total > max_bytes:
                oversize = True
                # Drain the rest with an empty terminal message so the ASGI
                # server doesn't keep the connection stuck mid-request.
                return {"type": "http.request", "body": b"", "more_body": False}
        return message

    request._receive = sized_receive
    response = await call_next(request)
    if oversize:
        return JSONResponse(
            status_code=413,
            content={"detail": f"Request body exceeds limit ({total} > {max_bytes} bytes)."},
        )
    return response


# Structured access-log middleware.
#
# Registered LAST, so it is the OUTERMOST middleware and observes the final
# status even when an inner layer short-circuits the request (auth 401/403/
# 429, body-limit 413). One JSON line per request lands in the access log
# ([logging] access_file, default logs/access.log) carrying the client IP --
# X-Forwarded-For honored only from loopback peers, mirroring usage
# attribution -- plus method, path, the token-redacted query string, status,
# duration, user agent, and the API-key identity when the request carried
# one. Streaming endpoints log when response HEADERS are produced (call_next
# returns before the body streams), so long chat streams report
# time-to-first-byte rather than total generation time.
ACCESS_LOG_ENABLED = bool(LOGGING_SETTINGS["access_file"])


def _emit_access_record(request: Request, status: int, elapsed_s: float) -> None:
    identity = getattr(request.state, "api_identity", None)
    payload = {
        "ip": _client_ip(request),
        "method": request.method,
        "path": request.url.path,
        "query": redact_token_query(request.url.query),
        "status": status,
        "duration_ms": round(elapsed_s * 1000.0, 1),
        "user_agent": (request.headers.get("user-agent") or "")[:200],
        "key_id": getattr(identity, "key_id", None),
        "role": getattr(identity, "role", None),
    }
    try:
        log_access_event(payload)
    except Exception:  # noqa: BLE001 - access logging must never break a request
        pass


@app.middleware("http")
async def _access_log_request(request: Request, call_next):
    # Read dynamically so tests (and future config reloads) can flip it.
    if not globals().get("ACCESS_LOG_ENABLED", True):
        return await call_next(request)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        _emit_access_record(request, 500, time.perf_counter() - started)
        raise
    _emit_access_record(request, response.status_code, time.perf_counter() - started)
    return response


@app.get("/")
def root():
    index_path = WEB_DIR / "index.html"
    try:
        text = index_path.read_text(encoding="utf-8")
    except OSError:
        return FileResponse(index_path)
    version = _file_signature(WEB_DIR / "styles.css", WEB_DIR / "app.js", WEB_DIR / "vendor" / "fflate.min.js")
    text = text.replace('/static/styles.css"', f'/static/styles.css?v={version}"')
    text = text.replace('/static/vendor/fflate.min.js"', f'/static/vendor/fflate.min.js?v={version}"')
    text = text.replace('/static/app.js"', f'/static/app.js?v={version}"')
    return Response(content=text, media_type="text/html; charset=utf-8")


def _request_identity(request: Request) -> AuthResult | None:
    """The identity the auth middleware stashed for this request, if any.

    Gated requests always carry one (localhost, master, or API key). Ungated
    open endpoints (health, static) have none and are not scoped.
    """
    return getattr(request.state, "api_identity", None)


def _identity_permission_set_record(request: Request) -> dict[str, Any] | None:
    """The live permission-set record behind this request's identity.

    Read per call (the store caches on file mtime) so an admin editing a set's
    categories or flags takes effect on the next request without a restart.
    Localhost/master identities resolve to the implicit full-power admin set.
    """
    identity = _request_identity(request)
    if identity is None:
        return None
    if identity.is_local or identity.is_master:
        return {
            "name": PERMSET_ADMIN,
            "label": "Administrator",
            "categories": [PERMSET_WILDCARD],
            "can_write": True,
            "admin": True,
        }
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return None
    return authenticator.get_permission_set(identity.permission_set)


def _identity_is_admin(request: Request) -> bool:
    record = _identity_permission_set_record(request)
    if record is None:
        return False
    return bool(record.get("admin"))


def _identity_can_write(request: Request) -> bool:
    """Upload/edit/delete inside the allowed categories (localhost/master always)."""
    record = _identity_permission_set_record(request)
    if record is None:
        return False
    return bool(record.get("can_write"))


def _identity_allowed_categories(request: Request) -> set[str] | None:
    """The category keys this identity may see and query.

    ``None`` means unrestricted (localhost/master or a wildcard set). A set
    otherwise returns its explicit allowlist; categories deleted after the set
    was written simply never match the registry. Fail closed to an empty set
    when the identity's set record cannot be resolved.
    """
    record = _identity_permission_set_record(request)
    if record is None:
        return set()
    categories = record.get("categories") or [PERMSET_WILDCARD]
    if PERMSET_WILDCARD in categories:
        return None
    return {str(key) for key in categories}


def _require_admin_identity(request: Request) -> None:
    if not _identity_is_admin(request):
        raise HTTPException(status_code=403, detail="Admin role required.")


def _require_write_identity(request: Request) -> None:
    if not _identity_can_write(request):
        raise HTTPException(
            status_code=403,
            detail="This API key's permission set is read-only.",
        )


def _require_category_allowed(request: Request, key: str) -> None:
    """403 unless ``key`` ("" = General) is inside the identity's allowlist."""
    allowed = _identity_allowed_categories(request)
    if allowed is None:
        return
    text = str(key or "").strip().lower()
    try:
        normalized = normalize_category_key(text) if text else GENERAL_CATEGORY_KEY
    except ValueError:
        return  # malformed keys are rejected by the callers' own validation
    if normalized not in allowed:
        raise HTTPException(
            status_code=403,
            detail="This API key's permission set does not include that category.",
        )


def _filter_category_entries(request: Request, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Restrict a category listing (and everything derived from it) to the
    identity's allowlist. Visibility, not just query scoping."""
    allowed = _identity_allowed_categories(request)
    if allowed is None:
        return entries
    return [entry for entry in entries if str(entry.get("key")) in allowed]


def _identity_scope_signature(request: Request) -> str:
    """Stable token for the identity's category scope, folded into ETag seeds
    so two identities with different permissions never share a cached body."""
    allowed = _identity_allowed_categories(request)
    if allowed is None:
        return "scope:all"
    return "scope:" + ",".join(sorted(allowed))


def _require_admin(request: Request, *, mutation: bool = False) -> JSONResponse | None:
    """Auth gate for admin endpoints. Returns an error response or ``None``.

    Admin powers: the localhost identity, the master token, or any key whose
    permission set carries the admin flag. Mutating admin endpoints are
    middleware-gated, so ``request.state.api_identity`` is already set for
    them; the one ungated admin GET re-authenticates the credential itself.
    """
    # Local operator: trusted full admin (mirror of the middleware bypass) --
    # this is also the bootstrap path that mints the first key.
    if globals().get("_LOCALHOST_AUTO_AUTH", True) and _is_loopback_host(_client_ip(request) or ""):
        return None
    identity = _request_identity(request)
    if identity is not None:
        if identity.is_master or identity.is_local or identity.role == ROLE_ADMIN:
            return None
        return JSONResponse(status_code=403, content={"detail": "Admin role required."})
    supplied = _resolve_api_credential(request)
    authenticator = globals().get("api_authenticator")
    if authenticator is not None:
        try:
            result, rejection = authenticator.authenticate(
                supplied, master_token=(globals().get("_API_TOKEN") or "").strip(),
                client_ip=_client_ip(request), track=False
            )
        except RateLimitExceeded as exc:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again shortly."},
                headers={"Retry-After": str(exc.retry_after)},
            )
        if rejection is not None:
            return JSONResponse(status_code=rejection.status_code, content={"detail": rejection.detail})
        if result is not None and (result.is_master or result.role == ROLE_ADMIN):
            return None
        if result is not None:
            return JSONResponse(status_code=403, content={"detail": "Admin role required."})
    elif (globals().get("_API_TOKEN") or "").strip():
        if hmac.compare_digest(supplied.encode("utf-8"), (globals().get("_API_TOKEN") or "").strip().encode("utf-8")):
            return None
        return JSONResponse(status_code=401, content={"detail": "Invalid or missing API token."})
    return JSONResponse(status_code=401, content={"detail": "Admin authentication required."})


@app.get("/api/admin/api-keys")
def admin_list_api_keys(request: Request):
    """List API keys and live usage (admin/master only).

    Returns the non-secret store records (prefix, label, role, status, expiry,
    usage counts). The plaintext secret is never stored or returned -- identify
    keys by their ``prefix``. This is the in-app complement to
    ``scripts/manage_api_keys.py list``.
    """
    denied = _require_admin(request)
    if denied is not None:
        return denied
    authenticator = globals().get("api_authenticator")
    keys: list[dict[str, Any]] = []
    if authenticator is not None:
        # Flush pending usage so the listing reflects the latest counts.
        try:
            authenticator.usage.flush()
        except Exception:
            pass
        for record in authenticator.store.list_keys():
            keys.append(_admin_key_public_record(record))
    return {"keys": keys, "master_configured": bool((globals().get("_API_TOKEN") or "").strip())}


def _admin_key_public_record(record: dict[str, Any]) -> dict[str, Any]:
    """Non-secret view of a key record for admin listings and mutation results."""
    permission_set = str(
        record.get("permission_set")
        or (PERMSET_ADMIN if record.get("role") == ROLE_ADMIN else PERMSET_USER)
    )
    return {
        "prefix": record.get("prefix", ""),
        "label": record.get("label", ""),
        "role": record.get("role", ROLE_USER),
        "permission_set": permission_set,
        "status": record.get("status", STATUS_ACTIVE),
        "created_at": record.get("created_at"),
        "expires_at": record.get("expires_at"),
        "rate_limit_per_minute": record.get("rate_limit_per_minute"),
        "usage": record.get("usage", {}),
    }


def _admin_key_context(
    request: Request, prefix: str, *, mutation: bool = True
) -> tuple[JSONResponse | None, Any, dict[str, Any] | None]:
    """Shared gate for per-key admin mutations: admin check + prefix lookup."""
    denied = _require_admin(request, mutation=mutation)
    if denied is not None:
        return denied, None, None
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return (
            JSONResponse(
                status_code=400,
                content={"detail": "API key auth is disabled in this deployment ([api_keys] enabled = false)."},
            ),
            None,
            None,
        )
    record = authenticator.store.find_by_prefix(prefix)
    if record is None:
        return JSONResponse(status_code=404, content={"detail": f"No API key with prefix {prefix!r}."}), None, None
    return None, authenticator, record


@app.post("/api/admin/api-keys")
def admin_create_api_key(request: Request, payload: AdminApiKeyCreateRequest):
    """Issue a new API key (admin/master only).

    The plaintext secret is returned here exactly once -- the store keeps only
    the hash, so a lost secret must be replaced via rotate/re-issue. Label,
    permission set (or legacy role), expiry, and rate limit mirror
    ``scripts/manage_api_keys.py create``.
    """
    denied = _require_admin(request, mutation=True)
    if denied is not None:
        return denied
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return JSONResponse(
            status_code=400,
            content={"detail": "API key auth is disabled in this deployment ([api_keys] enabled = false)."},
        )
    permission_set = str(payload.permission_set or "").strip()
    if permission_set:
        # The permission set carries the authorization semantics; the legacy
        # role argument is ignored when a set is named explicitly.
        payload.role = ROLE_USER
    elif payload.role not in {ROLE_ADMIN, ROLE_USER}:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Invalid role {payload.role!r}; expected 'user' or 'admin'."},
        )
    expires_at: str | None = None
    try:
        if payload.expires_in_days is not None:
            expires_at = (
                datetime.now(timezone.utc) + timedelta(days=float(payload.expires_in_days))
            ).isoformat(timespec="seconds")
        elif payload.expires_at:
            expires_at = payload.expires_at
        full_key, record = authenticator.create_key(
            label=payload.label[:120],
            role=payload.role,
            expires_at=expires_at,
            rate_limit_per_minute=payload.rate_limit_per_minute,
            permission_set=permission_set or None,
        )
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    log_event(
        "admin.api_key_created",
        prefix=record.get("prefix", ""),
        role=record.get("role", ROLE_USER),
        permission_set=record.get("permission_set", PERMSET_USER),
    )
    return {"key": full_key, "record": _admin_key_public_record(record)}


@app.post("/api/admin/api-keys/{prefix}/status")
def admin_set_api_key_status(request: Request, prefix: str, payload: AdminApiKeyStatusRequest):
    """Enable or disable a key (admin/master only). Disabled keys fail auth."""
    # Gate before payload validation so unauthenticated callers get a uniform
    # 401 instead of a 400 that reveals endpoint semantics.
    denied, authenticator, record = _admin_key_context(request, prefix)
    if denied is not None:
        return denied
    if payload.status not in {STATUS_ACTIVE, STATUS_DISABLED}:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Invalid status {payload.status!r}; expected 'active' or 'disabled'."},
        )
    updated = authenticator.set_status(record["key_id"], payload.status)
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": f"No API key with prefix {prefix!r}."})
    return {"record": _admin_key_public_record(updated)}


@app.post("/api/admin/api-keys/{prefix}/role")
def admin_set_api_key_role(request: Request, prefix: str, payload: AdminApiKeyRoleRequest):
    """Change a key's role (admin/master only). 'admin' grants the admin endpoints."""
    # Gate before payload validation (uniform 401 for unauthenticated callers).
    denied, authenticator, record = _admin_key_context(request, prefix)
    if denied is not None:
        return denied
    if payload.role not in {ROLE_ADMIN, ROLE_USER}:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Invalid role {payload.role!r}; expected 'user' or 'admin'."},
        )
    updated = authenticator.set_role(record["key_id"], payload.role)
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": f"No API key with prefix {prefix!r}."})
    return {"record": _admin_key_public_record(updated)}


@app.post("/api/admin/api-keys/{prefix}/permission-set")
def admin_set_api_key_permission_set(request: Request, prefix: str, payload: AdminApiKeyPermissionSetRequest):
    """Assign a key to a permission set (admin/master only).

    The set defines the key's category allowlist plus its write/admin flags;
    the legacy ``role`` field is kept in sync with the set's admin flag.
    """
    # Gate before payload validation (uniform 401 for unauthenticated callers).
    denied, authenticator, record = _admin_key_context(request, prefix)
    if denied is not None:
        return denied
    try:
        updated = authenticator.set_permission_set(record["key_id"], payload.permission_set)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    if updated is None:
        return JSONResponse(status_code=404, content={"detail": f"No API key with prefix {prefix!r}."})
    log_event(
        "admin.api_key_permission_set",
        prefix=record.get("prefix", ""),
        permission_set=payload.permission_set,
    )
    return {"record": _admin_key_public_record(updated)}


@app.get("/api/admin/permission-sets")
def admin_list_permission_sets(request: Request):
    """List permission sets with their key counts (admin/master only)."""
    denied = _require_admin(request)
    if denied is not None:
        return denied
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return JSONResponse(
            status_code=400,
            content={"detail": "API key auth is disabled in this deployment ([api_keys] enabled = false)."},
        )
    counts = authenticator.permission_set_key_counts()
    sets = [
        {**record, "key_count": int(counts.get(str(record.get("name")), 0))}
        for record in authenticator.list_permission_sets()
    ]
    return {"permission_sets": sets}


@app.post("/api/admin/permission-sets")
def admin_create_permission_set(request: Request, payload: PermissionSetCreateRequest):
    """Create a permission set (admin/master only).

    A set names a category allowlist (``["*"]`` = all categories) plus
    ``can_write`` and ``admin`` flags. Keys assigned the set inherit exactly
    that scope; edits apply to every member key on their next request.
    """
    denied = _require_admin(request, mutation=True)
    if denied is not None:
        return denied
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return JSONResponse(
            status_code=400,
            content={"detail": "API key auth is disabled in this deployment ([api_keys] enabled = false)."},
        )
    try:
        record = authenticator.create_permission_set(
            name=payload.name,
            label=payload.label,
            categories=payload.categories,
            can_write=payload.can_write,
            admin=payload.admin,
        )
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    log_event("admin.permission_set_created", name=record.get("name", ""))
    return {"permission_set": record}


@app.post("/api/admin/permission-sets/{name}")
def admin_update_permission_set(request: Request, name: str, payload: PermissionSetUpdateRequest):
    """Update a permission set's label/categories/flags (admin/master only).

    The builtin ``admin`` set keeps its powers (all categories, admin, write);
    other sets -- including ``user`` -- are fully editable. Changes take effect
    for member keys on their next request.
    """
    denied = _require_admin(request, mutation=True)
    if denied is not None:
        return denied
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return JSONResponse(
            status_code=400,
            content={"detail": "API key auth is disabled in this deployment ([api_keys] enabled = false)."},
        )
    mutate = {key: value for key, value in _model_dump(payload).items() if value is not None}
    try:
        record = authenticator.update_permission_set(name, mutate)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    if record is None:
        return JSONResponse(status_code=404, content={"detail": f"No permission set named {name!r}."})
    log_event("admin.permission_set_updated", name=name)
    return {"permission_set": record}


@app.delete("/api/admin/permission-sets/{name}")
def admin_delete_permission_set(request: Request, name: str):
    """Delete a custom permission set (admin/master only).

    Builtins and sets still assigned to at least one key are refused (409):
    deleting an in-use set would orphan its keys' authorization.
    """
    denied = _require_admin(request, mutation=True)
    if denied is not None:
        return denied
    authenticator = globals().get("api_authenticator")
    if authenticator is None:
        return JSONResponse(
            status_code=400,
            content={"detail": "API key auth is disabled in this deployment ([api_keys] enabled = false)."},
        )
    try:
        deleted = authenticator.delete_permission_set(name)
    except ValueError as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    if not deleted:
        return JSONResponse(status_code=404, content={"detail": f"No permission set named {name!r}."})
    log_event("admin.permission_set_deleted", name=name)
    return {"deleted": True, "name": name}


@app.delete("/api/admin/api-keys/{prefix}")
def admin_delete_api_key(request: Request, prefix: str):
    """Permanently remove a key (admin/master only). The secret stops working."""
    denied, authenticator, record = _admin_key_context(request, prefix)
    if denied is not None:
        return denied
    deleted = authenticator.delete_key(record["key_id"])
    if not deleted:
        return JSONResponse(status_code=404, content={"detail": f"No API key with prefix {prefix!r}."})
    log_event("admin.api_key_deleted", prefix=record.get("prefix", ""))
    return {"deleted": True}


@app.get("/api/health")
def health(request: Request):
    path = lancedb_path(DB_DIR)
    store = _index_store()
    record_count = 0
    index_exists = store.exists()
    if index_exists:
        try:
            # Read-only count: no INDEX_LOCK. The store's _table() re-stats the
            # version-hint file on every call and re-opens the handle after a
            # publish, so this is consistent with the (lock-free) chat read
            # path. A race with the staged-index publish swap is absorbed by
            # the except clause below. Holding INDEX_LOCK here would serialize
            # the health poll against an in-progress index mutation -- the UI
            # polls health every few seconds during a long ingest, so dropping
            # the lock keeps the dashboard responsive without sacrificing
            # correctness (a transient error just reports count=0).
            record_count = store.count()
        except Exception:
            record_count = 0
    ollama_snap = _llm_status_snapshot()
    try:
        auth_enabled = bool(
            (globals().get("_API_TOKEN") or "").strip()
            or (
                globals().get("api_authenticator") is not None
                and globals()["api_authenticator"].store.has_any_key()
            )
        )
    except Exception:
        auth_enabled = False
    bind_all = bool(SERVER_CONFIG.get("bind_all") or SERVER_CONFIG.get("host") == "0.0.0.0")

    payload = {
        "ok": True,
        "security": {"auth_enabled": auth_enabled, "bind_all": bind_all},
        "startup_notices": list(_STARTUP_NOTICES),
        # Set while a shutdown countdown is running: every open UI polls this
        # endpoint, so it is the warning channel for "the server is stopping".
        "shutting_down": _server_shutdown_public_state(),
        "paths": {
            "data_dir": str(DATA_DIR),
            "upload_dir": str(UPLOAD_DIR),
            "processed_dir": str(PROCESSED_DIR),
            "db_dir": str(DB_DIR),
            "asset_dir": str(ASSET_DIR),
            "index_file": str(path),
        },
        "index_exists": index_exists,
        "record_count": record_count,
        # Redacted: /api/health is an open GET, and SERVER_CONFIG carries the
        # master api_token -- echoing it would hand the credential to every
        # LAN client able to read this endpoint.
        "server": {**SERVER_CONFIG, "api_token": "", "api_token_configured": bool(SERVER_CONFIG.get("api_token"))},
        "chat": {
            "context_window": CHAT_CONFIG["context_window"],
            "llm_num_predict": CHAT_CONFIG["llm_num_predict"],
            "retrieval_min_score": CHAT_CONFIG["retrieval_min_score"],
        },
        "queue": job_queue.summary(),
        "llm_backend": ollama_snap.get("llm_backend"),
        "llm_base_url": ollama_snap.get("llm_base_url"),
        "llm_api_key_configured": ollama_snap.get("llm_api_key_configured"),
        "llm_reachable": ollama_snap.get("reachable"),
        "ollama_active_host": ollama_snap.get("ollama_active_host"),
        "ollama_candidate_hosts": ollama_snap.get("ollama_candidate_hosts"),
        "ollama_reachability": ollama_snap.get("ollama_reachability"),
    }
    seed = _payload_signature(payload, _file_signature(_index_store().table_version_hint_path(), DB_DIR / INDEX_MANIFEST_FILENAME))
    return _conditional_json(request, payload, seed)


# _on_disk_bytes() recursively stats every file in the Lance table directory
# (thousands of files at corpus scale). Cache the total per table version --
# the version-hint signature changes on every publish, so a cached value is
# never served for a table that has since changed, and the TTL only bounds how
# often a same-version directory is re-walked.
_INDEX_DISK_BYTES_TTL_SECONDS = 30.0
_index_disk_bytes_lock = threading.Lock()
_index_disk_bytes_cache: dict[str, tuple[str, float, int]] = {}


def _cached_index_disk_bytes(store: Any) -> int:
    hint = Path(store.table_version_hint_path())
    signature = _file_signature(hint)
    key = str(hint)
    now = time.monotonic()
    with _index_disk_bytes_lock:
        cached = _index_disk_bytes_cache.get(key)
        if cached is not None and cached[0] == signature and now - cached[1] < _INDEX_DISK_BYTES_TTL_SECONDS:
            return cached[2]
    total = int(store._on_disk_bytes())
    with _index_disk_bytes_lock:
        _index_disk_bytes_cache[key] = (signature, now, total)
    return total


# Rolling operational history (timestamp, records, index bytes, queued, active)
# sampled by a daemon thread so the Admin dashboard can chart trends across a
# multi-day ingest rather than only showing the current snapshot.
_METRICS_HISTORY: deque = deque(maxlen=1440)
_METRICS_SAMPLE_SECONDS = 60.0


def _sample_metrics_once() -> None:
    try:
        store = _index_store()
        record_count = store.count() if store.exists() else 0
    except Exception:
        record_count = 0
    try:
        queue_summary = job_queue.summary()
        queued = int(queue_summary.get("queued_count") or 0)
        active = int(queue_summary.get("active_job_count") or 0)
    except Exception:
        queued = 0
        active = 0
    _METRICS_HISTORY.append(
        {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "records": record_count,
            "queued": queued,
            "active": active,
        }
    )


def _metrics_sampler_loop(stop_event: threading.Event) -> None:
    stop_event.wait(_METRICS_SAMPLE_SECONDS)
    while not stop_event.is_set():
        _sample_metrics_once()
        stop_event.wait(_METRICS_SAMPLE_SECONDS)


@app.get("/api/metrics/history")
def metrics_history():
    return {"samples": list(_METRICS_HISTORY), "interval_seconds": _METRICS_SAMPLE_SECONDS}


@app.get("/api/metrics")
def metrics(request: Request):
    """Lightweight operational metrics for monitoring a multi-day ingest.

    Cheap to gather: record count, index on-disk size, document/source count
    from the manifest, the queue summary, and (if available) embedding-cache
    hit stats. Read-only; safe to poll alongside /api/health. Intended for
    ad-hoc dashboards during a 100GB-scale ingestion where throughput, queue
    depth, and index growth are the signals that matter.
    """
    store = _index_store()
    index_exists = store.exists()
    record_count = 0
    index_bytes = 0
    if index_exists:
        try:
            # Read-only count + on-disk size: no INDEX_LOCK (same reasoning as
            # /api/health). This endpoint exists to be polled by a dashboard
            # during a multi-day ingest; serializing it on the index-write lock
            # would stall the dashboard whenever a mutation is in flight.
            record_count = store.count()
            index_bytes = _cached_index_disk_bytes(store)
        except Exception:
            record_count = 0
            index_bytes = 0
    # Document/source counts + embedded/reused tallies from the manifest.
    document_count = 0
    embedded_records = 0
    reused_records = 0
    try:
        manifest = _load_index_manifest(DB_DIR)
        documents = manifest.get("documents", {})
        document_count = len(documents) if isinstance(documents, dict) else 0
        embedded_records = int(manifest.get("embedded_records") or 0)
        reused_records = int(manifest.get("reused_records") or 0)
    except Exception:
        pass
    # Embedding cache stats: best-effort. The cache lives on the query engine's
    # EmbeddingEngine, which is built on first chat and not held at module scope,
    # so this is None until a chat has occurred. Kept as a hook so a future
    # engine-singleton can populate it without changing the endpoint shape.
    cache_stats: dict[str, Any] | None = None
    # Effective embedding config so an operator can see at a glance how the
    # dominant cost at corpus scale is configured (batch size, replica count,
    # concurrency, native vs Ollama). This is the primary scale-out lever.
    embedding_config = _embedding_config_snapshot()
    ollama_snap = _ollama_status_snapshot()
    disk_volumes = []
    for label, volume_path in (("data", DATA_DIR), ("db", DB_DIR), ("processed", PROCESSED_DIR)):
        try:
            usage = shutil.disk_usage(Path(volume_path).resolve())
            disk_volumes.append(
                {
                    "label": label,
                    "path": str(volume_path),
                    "free_bytes": int(usage.free),
                    "total_bytes": int(usage.total),
                }
            )
        except OSError:
            continue

    payload = {
        "ok": True,
        "disk": disk_volumes,
        "history": list(_METRICS_HISTORY),
        "index_exists": index_exists,
        "record_count": record_count,
        "document_count": document_count,
        "embedded_records": embedded_records,
        "reused_records": reused_records,
        "index_bytes": index_bytes,
        "embedding_cache": cache_stats,
        "embedding_config": embedding_config,
        "queue": job_queue.summary(),
        "ollama": ollama_snap,
        "ollama_active_host": ollama_snap.get("ollama_active_host"),
        "ollama_candidate_hosts": ollama_snap.get("ollama_candidate_hosts"),
        "ollama_reachability": ollama_snap.get("ollama_reachability"),
    }
    return _etagged_json(request, payload, _file_signature(_index_store().table_version_hint_path()))


def _embedding_config_snapshot() -> dict[str, Any]:
    """Effective embedding configuration for the metrics endpoint.

    Reports the resolved batch size, timeout, replica count, concurrency, and
    backend (native vs Ollama) so an operator monitoring a multi-day ingest can
    see how the throughput-critical knobs are set without reading the config
    file. Reads only the [embeddings]/[models] config and env vars; never
    constructs an EmbeddingEngine (which would load the model).
    """
    try:
        # Discovered config (repo config.toml / RAG_PIPELINE_CONFIG), not a
        # bare load: a bare load returns hardcoded defaults and the snapshot
        # would report a different model/batch than the engine actually uses.
        cfg = _pipeline_config()
        emb = cfg.embeddings
        models = cfg.models
        # The same precedence logic as EmbeddingEngine.__init__ (env > config).
        batch_size = _positive_int_or(
            os.environ.get("OLLAMA_EMBED_BATCH_SIZE"), emb.batch_size
        )
        hosts_env = os.environ.get("OLLAMA_EMBED_HOSTS", "").strip()
        hosts = (
            [h.strip() for h in hosts_env.split(",") if h.strip()]
            if hosts_env
            else list(emb.hosts or [])
        )
        concurrency = _positive_int_or(
            os.environ.get("OLLAMA_EMBED_CONCURRENCY"), emb.concurrency
        )
        return {
            "backend": "native" if models.native_embeddings else "ollama",
            "model": models.embedding_model,
            "batch_size": batch_size,
            "timeout_seconds": emb.timeout_seconds,
            "retries": emb.retries,
            "cache_max_entries": emb.cache_max_entries,
            "replica_count": max(1, len(hosts)) if hosts else 1,
            "concurrency": concurrency,
        }
    except Exception as exc:
        return {"error": str(exc)}


def _positive_int_or(value: Any, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def _llm_status_snapshot_uncached() -> dict[str, Any]:
    """Backend-aware LLM reachability snapshot for health and metrics endpoints.

    SoCLAaS (primary): probes ``/v1/models`` with the bearer key. Ollama
    (dormant fallback): probes ``/api/version`` across candidate hosts. The
    ``ollama_*`` keys are always populated (with the live endpoint under
    SoCLAaS) so the existing health/metrics contract and UI keep working; the
    ``llm_*`` keys expose the active backend.

    The additive ``embeddings_*`` keys report the PER-MODALITY embedding
    transport (``[embeddings].backend``), which may differ from the chat
    backend -- the default deployment keeps chat/vision on SoCLAaS while
    embedding locally (Ollama nomic-embed-text).
    """
    from src import llm_api

    try:
        if llm_api.is_soclaas():
            snap = llm_api.soclaas_status_snapshot(timeout=2.0)
            base_url = snap["base_url"]
            reachable = bool(snap["reachable"])
            snapshot = {
                "backend": "soclaas",
                "reachable": reachable,
                "llm_backend": "soclaas",
                "llm_base_url": base_url,
                "llm_api_key_configured": bool(snap["api_key_configured"]),
                "llm_detail": snap["detail"],
                "ollama_active_host": base_url,
                "ollama_candidate_hosts": [base_url],
                "ollama_reachability": {base_url: reachable},
            }
        else:
            from src.local_rag import (
                _ollama_host,
                _get_ollama_candidate_hosts,
                _ollama_server_healthy,
            )

            active_host = _ollama_host()
            candidate_hosts = _get_ollama_candidate_hosts()
            reachability: dict[str, bool] = {}
            for h in candidate_hosts:
                reachability[h] = bool(_ollama_server_healthy(h, timeout=1.5))
            snapshot = {
                "backend": "ollama",
                "reachable": reachability.get(active_host, False),
                "llm_backend": "ollama",
                "llm_base_url": active_host,
                "llm_api_key_configured": True,
                "llm_detail": "ok" if reachability.get(active_host, False) else "unreachable",
                "ollama_active_host": active_host,
                "ollama_candidate_hosts": candidate_hosts,
                "ollama_reachability": reachability,
            }
        # Per-modality embeddings transport. Isolated in its own try so a bad
        # EMBEDDINGS_BACKEND value cannot blank the whole snapshot.
        try:
            from src.embeddings import embeddings_use_soclaas, resolve_embeddings_backend

            snapshot["embeddings_backend"] = (
                resolve_embeddings_backend() or snapshot["llm_backend"]
            )
            if embeddings_use_soclaas():
                if snapshot["llm_backend"] == "soclaas":
                    # Same endpoint the chat probe just checked; reuse it.
                    snapshot["embeddings_reachable"] = bool(snapshot["reachable"])
                    snapshot["embeddings_detail"] = str(snapshot["llm_detail"])
                else:
                    emb = llm_api.soclaas_status_snapshot(timeout=2.0)
                    snapshot["embeddings_reachable"] = bool(emb["reachable"])
                    snapshot["embeddings_detail"] = str(emb["detail"])
            else:
                from src.local_rag import _ollama_host, _ollama_server_healthy

                emb_host = _ollama_host()
                emb_ok = bool(_ollama_server_healthy(emb_host, timeout=1.5))
                snapshot["embeddings_reachable"] = emb_ok
                snapshot["embeddings_detail"] = "ok" if emb_ok else f"unreachable at {emb_host}"
        except Exception as exc:
            snapshot.setdefault("embeddings_backend", snapshot["llm_backend"])
            snapshot["embeddings_reachable"] = False
            snapshot["embeddings_detail"] = f"status unavailable: {exc}"
        return snapshot
    except Exception as exc:
        try:
            backend = llm_api.active_backend()
        except Exception:
            backend = "soclaas"
        return {
            "backend": backend,
            "reachable": False,
            "llm_backend": backend,
            "embeddings_backend": backend,
            "embeddings_reachable": False,
            "ollama_active_host": "",
            "ollama_candidate_hosts": [],
            "ollama_reachability": {},
            "error": str(exc),
        }


# /api/health and /api/metrics both probe the LLM backend (1.5-2s network
# timeouts) before their ETag check. A short TTL cache keeps a slow/unreachable
# endpoint from burning a threadpool token on every poll; the snapshot copy
# protects the cache from caller mutation.
_LLM_STATUS_CACHE_TTL_SECONDS = 15.0
_llm_status_cache_lock = threading.Lock()
_llm_status_cache: tuple[float, dict[str, Any]] | None = None


def _llm_status_snapshot() -> dict[str, Any]:
    global _llm_status_cache
    with _llm_status_cache_lock:
        cached = _llm_status_cache
        if cached is not None and time.monotonic() - cached[0] < _LLM_STATUS_CACHE_TTL_SECONDS:
            return dict(cached[1])
    snapshot = _llm_status_snapshot_uncached()
    with _llm_status_cache_lock:
        _llm_status_cache = (time.monotonic(), snapshot)
    return dict(snapshot)


# Backwards-compatible alias; older code/internal references may use this name.
_ollama_status_snapshot = _llm_status_snapshot


# The UI polls /api/update/status every 5 minutes per open tab, and each
# uncached call spawns several git subprocesses plus a network fetch of the
# remote. Cache the result briefly so N tabs cost one fetch per TTL window;
# ?refresh=1 (and the apply path) bypass the cache for a guaranteed-fresh
# check.
UPDATE_STATUS_CACHE_TTL_SECONDS = 300.0
_update_status_cache_lock = threading.Lock()
_update_status_cache: tuple[float, dict[str, Any]] | None = None


def _cached_update_status(*, refresh: bool = False) -> dict[str, Any]:
    global _update_status_cache
    if not refresh:
        with _update_status_cache_lock:
            cached = _update_status_cache
            if cached is not None and time.monotonic() - cached[0] < UPDATE_STATUS_CACHE_TTL_SECONDS:
                return dict(cached[1])
    payload = get_update_status(fetch=True)
    with _update_status_cache_lock:
        _update_status_cache = (time.monotonic(), payload)
    return dict(payload)


@app.get("/api/update/status")
def update_status(request: Request, refresh: bool = False):
    # refresh=true forces a network git fetch. Restrict that to the local
    # machine so a LAN client (or a cross-origin page) cannot use the open
    # endpoint as an unauthenticated egress/amplification knob; everyone else
    # gets the cached snapshot.
    if refresh and not _is_local_update_host(request.client.host if request.client else ""):
        refresh = False
    return _cached_update_status(refresh=refresh)


@app.post("/api/update/apply")
def update_apply(request: Request, background_tasks: BackgroundTasks):
    _require_local_update_request(request)
    response = apply_available_update()
    background_tasks.add_task(_schedule_process_exit)
    return response


@app.post("/api/server/shutdown")
def server_shutdown(request: Request, delay_seconds: float = _SERVER_SHUTDOWN_DEFAULT_DELAY_SECONDS):
    """Stop the server after a short countdown. Loopback-only, no exceptions.

    Stricter than the update endpoints: only a raw loopback peer address may
    call this, regardless of API-key role -- an admin key from the LAN gets
    403 here. The peer address is read directly (never ``_client_ip()``), so a
    local reverse proxy cannot launder a remote client into loopback. The
    auth middleware's cross-origin check already blocks a malicious web page
    from firing a no-cors POST at this endpoint from the operator's browser.
    """
    client_host = request.client.host if request.client else ""
    if not _is_loopback_host(client_host):
        raise HTTPException(
            status_code=403,
            detail="Server shutdown is restricted to the local machine (loopback clients only).",
        )
    try:
        delay = float(delay_seconds)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="delay_seconds must be a number.")
    delay = max(_SERVER_SHUTDOWN_MIN_DELAY_SECONDS, min(_SERVER_SHUTDOWN_MAX_DELAY_SECONDS, delay))
    logger.warning("Server shutdown requested from %s; stopping in %.0fs.", client_host or "unknown", delay)
    state = request_server_shutdown(delay)
    return {"status": "shutting_down", **state}


@app.post("/api/render")
def render_markdown(payload: RenderRequest):
    return {"html": render_markdown_text(payload.text)}


def _upload_options_from_form(form: Any) -> dict[str, Any]:
    return {
        # Target category ("split databases"); "" = General. Validated here so
        # persisted registry options always carry a known key (or "").
        "category": _sanitize_upload_category(form.get("category")),
        # Client-supplied paths are contained to the workspace; the executable
        # path is NEVER client-controlled (it is executed by the OCR backend).
        "asset_dir": _contained_client_path(
            form.get("asset_dir"), INGESTION_CONFIG["asset_dir"]
        ),
        "parser_mode": str(form.get("parser_mode") or INGESTION_CONFIG["parser_mode"]),
        "accelerator": str(form.get("accelerator") or INGESTION_CONFIG["accelerator"]),
        "asset_triggers": str(form.get("asset_triggers") or INGESTION_CONFIG["asset_triggers"]),
        "code_enrichment": _bool_value(form.get("code_enrichment"), INGESTION_CONFIG["code_enrichment"]),
        "formula_enrichment": _bool_value(
            form.get("formula_enrichment"),
            INGESTION_CONFIG["formula_enrichment"],
        ),
        "vision_model": _safe_client_model(
            form.get("vision_model"), fallback=INGESTION_CONFIG["vision_model"]
        ),
        "vision_enabled": _bool_value(form.get("vision_enabled"), INGESTION_CONFIG["vision_enabled"]),
        "ocr_backend": str(form.get("ocr_backend") or INGESTION_CONFIG["ocr_backend"]),
        "ocr_langs": _string_list(form.get("ocr_langs"), tuple(INGESTION_CONFIG["ocr_langs"])),
        "ocr_force_full_page": _bool_value(
            form.get("ocr_force_full_page"),
            INGESTION_CONFIG["ocr_force_full_page"],
        ),
        "ocr_bitmap_area_threshold": _positive_float(
            form.get("ocr_bitmap_area_threshold"),
            INGESTION_CONFIG["ocr_bitmap_area_threshold"],
        ),
        "rapidocr_backend": str(form.get("rapidocr_backend") or INGESTION_CONFIG["rapidocr_backend"]),
        # Server config only: a request-supplied executable path would mean
        # arbitrary code execution at OCR time.
        "tesseract_cmd": str(INGESTION_CONFIG["tesseract_cmd"]),
        "tesseract_data_path": str(INGESTION_CONFIG["tesseract_data_path"]),
        "tesseract_psm": _optional_int(form.get("tesseract_psm"), INGESTION_CONFIG["tesseract_psm"]),
        "max_pages_whole_doc": _nonnegative_int(
            form.get("max_pages_whole_doc"), INGESTION_CONFIG.get("max_pages_whole_doc", 50)
        ),
        "embedding_model": _safe_client_model(
            form.get("embedding_model"), fallback=CONFIGURED_EMBEDDING_MODEL
        ),
        "embedding_batch_size": _positive_int(form.get("embedding_batch_size"), DEFAULT_EMBEDDING_BATCH_SIZE),
        "embedding_timeout": _positive_float(form.get("embedding_timeout"), DEFAULT_EMBEDDING_TIMEOUT),
        "index_backend": str(form.get("index_backend") or DEFAULT_INDEX_BACKEND),
        "summary_mode": str(form.get("summary_mode") or DEFAULT_SUMMARY_MODE),
        "chunk_target_tokens": _positive_int(form.get("chunk_target_tokens"), DEFAULT_CHUNK_TARGET_TOKENS),
        "chunk_overlap_tokens": _nonnegative_int(form.get("chunk_overlap_tokens"), DEFAULT_CHUNK_OVERLAP_TOKENS),
        "progress_enabled": False,
    }


def _default_upload_options() -> dict[str, Any]:
    """Upload options built from the active config (no form overrides).

    Used by the chunked-upload completion path, which has no multipart form.
    """
    return _upload_options_from_form({})


def _is_sha256_hash(value: Any) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", str(value or "").strip().lower()))


def _assign_upload_source_groups(
    uploads: list[dict[str, Any]],
    raw_groups: list[str],
    *,
    require_groups: bool,
) -> None:
    groups = [str(value or "").strip().lower() for value in raw_groups]
    if require_groups and len(groups) != len(uploads):
        raise HTTPException(status_code=400, detail="Each uploaded PDF must include a source group.")
    if not require_groups and groups and len(groups) != len(uploads):
        raise HTTPException(status_code=400, detail="source_groups count must match uploaded files when provided.")

    if not groups:
        for upload in uploads:
            upload["source_group"] = SOURCE_GROUP_UNGROUPED
        return

    valid_choices = ", ".join(sorted(TRUST_SOURCE_GROUPS))
    for upload, group in zip(uploads, groups):
        if group not in TRUST_SOURCE_GROUPS:
            raise HTTPException(status_code=400, detail=f"source_group must be one of: {valid_choices}")
        upload["source_group"] = group


def _apply_upload_source_groups(uploads: list[dict[str, Any]]) -> None:
    updates_by_hash: dict[str, dict[str, Any]] = {}
    for upload in uploads:
        source_hash = str(upload.get("hash") or "")
        if not source_hash:
            continue
        group = normalize_source_group(upload.get("source_group"))
        if group == SOURCE_GROUP_UNGROUPED or group not in TRUST_SOURCE_GROUPS:
            continue
        updates_by_hash[source_hash] = {"source_group": group}
    if updates_by_hash:
        update_documents_trust(updates_by_hash)


def _upload_hashes(files: list[dict[str, Any]]) -> list[str]:
    return sorted({str(item.get("hash", "")) for item in files if item.get("hash")})


def _duplicate_hashes(duplicates: list[dict[str, Any]]) -> list[str]:
    return sorted({str(item.get("hash", "")) for item in duplicates if item.get("hash")})


def _force_upload_token(
    *,
    upload_hashes: list[str],
    duplicate_hashes: list[str],
    now: datetime | None = None,
) -> str:
    issued_at = int((now or datetime.now(timezone.utc)).timestamp())
    payload = {
        "upload_hashes": sorted(upload_hashes),
        "duplicate_hashes": sorted(duplicate_hashes),
        "expires_at": issued_at + FORCE_UPLOAD_TOKEN_TTL_SECONDS,
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    signature = hmac.new(UPLOAD_FORCE_TOKEN_SECRET, payload_bytes, hashlib.sha256).digest()
    return ".".join(
        [
            base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("="),
            base64.urlsafe_b64encode(signature).decode("ascii").rstrip("="),
        ]
    )


def _decode_force_token_part(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def _force_upload_token_valid(
    token: str,
    *,
    upload_hashes: list[str],
    duplicate_hashes: list[str],
    now: datetime | None = None,
) -> bool:
    try:
        encoded_payload, encoded_signature = str(token or "").split(".", 1)
        payload_bytes = _decode_force_token_part(encoded_payload)
        signature = _decode_force_token_part(encoded_signature)
        expected_signature = hmac.new(UPLOAD_FORCE_TOKEN_SECRET, payload_bytes, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected_signature):
            return False
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return False

    if sorted(payload.get("upload_hashes") or []) != sorted(upload_hashes):
        return False
    if sorted(payload.get("duplicate_hashes") or []) != sorted(duplicate_hashes):
        return False
    expires_at = int(payload.get("expires_at") or 0)
    current_time = int((now or datetime.now(timezone.utc)).timestamp())
    return expires_at >= current_time


def _duplicate_response_detail(
    *,
    message: str,
    duplicates: list[dict[str, Any]],
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "message": message,
        "can_force": True,
        "force_token": _force_upload_token(
            upload_hashes=_upload_hashes(files),
            duplicate_hashes=_duplicate_hashes(duplicates),
        ),
        "force_token_expires_seconds": FORCE_UPLOAD_TOKEN_TTL_SECONDS,
        "duplicates": duplicates,
    }


def _duplicate_entries(
    files: list[dict[str, Any]],
    *,
    known_hashes: set[str],
    existing_by_hash: dict[str, dict[str, Any]],
    status: str,
) -> list[dict[str, Any]]:
    """Format duplicate-upload entries from a ``hash -> existing-info`` map.

    Shared tail of the three duplicate detectors (source map, vector store,
    data dir): every one of them only differs in how it builds
    ``existing_by_hash``; the file loop and entry shape are identical.
    """
    duplicates: list[dict[str, Any]] = []
    for item in files:
        file_hash = str(item.get("hash", ""))
        if not file_hash or file_hash in known_hashes:
            continue
        existing = existing_by_hash.get(file_hash)
        if not existing:
            continue
        duplicates.append(
            {
                "filename": str(item.get("filename", "")),
                "hash": file_hash,
                "existing_filename": str(existing.get("existing_filename", "")),
                "status": status,
                "job_id": "",
                **({"record_id": str(existing.get("record_id", ""))} if existing.get("record_id") else {}),
            }
        )
    return duplicates


def _indexed_source_duplicate_entries(
    files: list[dict[str, Any]],
    *,
    known_hashes: set[str],
    processed_dir: Path | None = None,
) -> list[dict[str, Any]]:
    processed_dir = processed_dir or PROCESSED_DIR
    source_documents = load_source_map(processed_dir).get("documents", {})
    indexed_by_hash: dict[str, dict[str, Any]] = {}
    for entry in source_documents.values():
        if not isinstance(entry, dict):
            continue
        source_hash = str(entry.get("source_hash", ""))
        if source_hash and source_hash not in indexed_by_hash:
            indexed_by_hash[source_hash] = {
                "existing_filename": str(entry.get("source_pdf_name", "")),
            }
    return _duplicate_entries(
        files, known_hashes=known_hashes, existing_by_hash=indexed_by_hash, status="indexed"
    )


def _vector_store_duplicate_entries(
    files: list[dict[str, Any]],
    *,
    known_hashes: set[str],
    db_dir: Path | None = None,
) -> list[dict[str, Any]]:
    store = _index_store(db_dir)
    if not store.exists():
        return []
    file_hashes = {str(item.get("hash", "")) for item in files if item.get("hash")}
    target_hashes = file_hashes - known_hashes
    if not target_hashes:
        return []

    try:
        rows = store.records_by_source_hash(sorted(target_hashes))
    except Exception:
        return []

    indexed_by_hash: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        source_hash = str(row.get("source_hash", ""))
        if source_hash in target_hashes and source_hash not in indexed_by_hash:
            indexed_by_hash[source_hash] = {
                "existing_filename": (
                    str(row.get("source_pdf_name", ""))
                    or Path(str(row.get("source_pdf_path") or row.get("file_path") or "")).name
                ),
                "record_id": str(row.get("id", "")),
            }
    return _duplicate_entries(
        files, known_hashes=known_hashes, existing_by_hash=indexed_by_hash, status="indexed"
    )


def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


_PDF_HASH_CACHE = BoundedLRU(maxsize=8192)


def _cached_pdf_hash(path: Path) -> str:
    stat = path.stat()
    signature = (stat.st_mtime_ns, stat.st_size)
    key = str(path.resolve())
    cached = _PDF_HASH_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    digest = sha256_file(path)
    _PDF_HASH_CACHE[key] = (signature, digest)
    return digest


def _copy_upload_file_to_path(
    upload: StarletteUploadFile,
    destination: Path,
    *,
    max_bytes: int = 0,
) -> str:
    """Stream ``upload`` to ``destination`` in 1 MiB chunks, hashing incrementally.

    When ``max_bytes > 0`` the copy aborts mid-stream if the file exceeds the
    cap, deleting the partial destination and raising ``ValueError``. This
    prevents a single oversized upload from exhausting disk before the copy
    finishes.
    """
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    upload.file.seek(0)
    total = 0
    with destination.open("wb") as handle:
        for chunk in iter(lambda: upload.file.read(1024 * 1024), b""):
            total += len(chunk)
            if max_bytes and total > max_bytes:
                handle.close()
                try:
                    destination.unlink()
                except OSError:
                    pass
                raise ValueError(
                    f"Uploaded file exceeds the per-file size limit "
                    f"({total} > {max_bytes} bytes)."
                )
            digest.update(chunk)
            handle.write(chunk)
    upload.file.seek(0)
    return digest.hexdigest()


def _is_zip_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() == ".zip"


def _ignored_zip_entry(name: str) -> bool:
    """Skip macOS/Windows junk and directory entries inside a zip."""
    if not name or name.endswith("/"):
        return True
    parts = name.replace("\\", "/").split("/")
    if any(part.startswith("__MACOSX") or part == ".DS_Store" for part in parts):
        return True
    return False


def _extract_pdfs_from_zip(
    zip_path: Path,
    staging_dir: Path,
    *,
    used_names: set[str],
    max_entries: int = MAX_ZIP_ENTRIES,
    max_bytes: int = 0,
) -> list[tuple[str, str]]:
    """Stream-extract PDFs from ``zip_path`` into ``staging_dir``.

    Returns ``[(filename, sha256), ...]`` for each extracted PDF. Guards against
    zip bombs: caps the entry count and (when ``max_bytes > 0``) per-entry size,
    and rejects path-traversal entries (absolute paths or ``..`` components).
    Each entry is written in 1 MiB chunks so memory stays flat regardless of zip
    size. This replaces the previous client-side ``fflate.unzipSync`` path that
    decompressed the entire archive into browser memory (OOM on multi-GB zips).
    """
    import zipfile

    results: list[tuple[str, str]] = []
    total_decompressed = 0
    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if len(infos) > max_entries:
                raise ValueError(
                    f"Zip contains {len(infos)} entries, exceeding the cap of {max_entries}."
                )
            for info in infos:
                name = info.filename.replace("\\", "/")
                if _ignored_zip_entry(name):
                    continue
                base = name.split("/")[-1]
                if not base.lower().endswith(".pdf"):
                    continue
                # Path-traversal guard: reject absolute paths and parent refs.
                if base.startswith(("/", "\\")) or ".." in Path(base).parts:
                    continue
                # De-duplicate within this upload.
                unique = base
                counter = 1
                while unique.lower() in used_names:
                    unique = f"{Path(base).stem}-{counter}.pdf"
                    counter += 1
                used_names.add(unique.lower())
                destination = staging_dir / unique
                digest = hashlib.sha256()
                total = 0
                with archive.open(info, "r") as src, destination.open("wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        total_decompressed += len(chunk)
                        if max_bytes and total > max_bytes:
                            dst.close()
                            try:
                                destination.unlink()
                            except OSError:
                                pass
                            raise ValueError(
                                f"Zip entry '{name}' exceeds the per-file size limit "
                                f"({total} > {max_bytes} bytes)."
                            )
                        if max_bytes and total_decompressed > max_bytes * MAX_ZIP_TOTAL_RATIO:
                            dst.close()
                            try:
                                destination.unlink()
                            except OSError:
                                pass
                            raise ValueError(
                                f"Zip decompresses to more than "
                                f"{max_bytes * MAX_ZIP_TOTAL_RATIO} bytes in total; "
                                "refusing (possible zip bomb)."
                            )
                        digest.update(chunk)
                        dst.write(chunk)
                results.append((unique, digest.hexdigest()))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Not a valid zip archive: {exc}") from exc
    return results


def _known_data_pdf_paths(
    *,
    data_dir: Path | None = None,
    registry_path: Path | None = None,
    processed_dir: Path | None = None,
) -> set[Path]:
    data_dir = data_dir or DATA_DIR
    registry_path = registry_path or PDF_REGISTRY_PATH
    processed_dir = processed_dir or PROCESSED_DIR
    known_paths: set[Path] = set()

    def add_path(raw_path: Any) -> None:
        text = str(raw_path or "")
        if not text:
            return
        try:
            known_paths.add(_resolve_pdf_path(text, data_dir=data_dir).resolve())
        except (OSError, PermissionError, FileNotFoundError):
            return

    registry_payload = PdfRegistry(registry_path).load()
    for source_hash, entry in registry_payload.get("pdfs", {}).items():
        if not source_hash or not isinstance(entry, dict):
            continue
        add_path(entry.get("upload_path"))
        add_path(entry.get("source_pdf_path"))

    source_map = load_source_map(processed_dir)
    for entry in source_map.get("documents", {}).values():
        if not isinstance(entry, dict) or not entry.get("source_hash"):
            continue
        add_path(entry.get("source_pdf_path"))

    return known_paths


def _data_pdf_duplicate_entries(
    files: list[dict[str, Any]],
    *,
    known_hashes: set[str],
    data_dir: Path | None = None,
    staging_dir: Path | None = None,
) -> list[dict[str, Any]]:
    data_dir = data_dir or DATA_DIR
    staging_dir = staging_dir or STAGING_DIR
    file_hashes = {str(item.get("hash", "")) for item in files if item.get("hash")}
    target_hashes = file_hashes - known_hashes
    if not target_hashes or not data_dir.exists():
        return []

    current_paths: set[Path] = set()
    for item in files:
        raw_path = str(item.get("staging_path", ""))
        if raw_path:
            try:
                current_paths.add(Path(raw_path).resolve())
            except OSError:
                pass

    known_pdf_paths = _known_data_pdf_paths(data_dir=data_dir)
    # Size gate: identical content implies identical size, so when the size of
    # every target file is known, candidates with a different size can be
    # skipped without a full-file SHA-256 read. Falls back to hashing every
    # candidate as soon as any target size is unknown.
    target_sizes: set[int] = set()
    for item in files:
        item_hash = str(item.get("hash", ""))
        if not item_hash or item_hash in known_hashes:
            continue
        raw_path = str(item.get("staging_path", "") or "")
        if not raw_path:
            target_sizes = set()
            break
        try:
            target_sizes.add(Path(raw_path).stat().st_size)
        except OSError:
            target_sizes = set()
            break
    existing_by_hash: dict[str, dict[str, Any]] = {}
    for candidate in data_dir.rglob("*.pdf"):
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in current_paths:
            continue
        if resolved in known_pdf_paths:
            continue
        if staging_dir.exists() and _path_is_relative_to(resolved, staging_dir):
            continue
        try:
            if target_sizes and resolved.stat().st_size not in target_sizes:
                continue
            digest = _cached_pdf_hash(resolved)
        except OSError:
            continue
        if digest in target_hashes and digest not in existing_by_hash:
            existing_by_hash[digest] = {"existing_filename": resolved.name}
    return _duplicate_entries(
        files, known_hashes=known_hashes, existing_by_hash=existing_by_hash, status="uploaded"
    )


def _blocking_duplicate_entries(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    registry = PdfRegistry(PDF_REGISTRY_PATH)
    duplicates = registry.blocking_duplicates(files)
    known_hashes = {str(entry.get("hash", "")) for entry in duplicates}

    source_duplicates = _indexed_source_duplicate_entries(files, known_hashes=known_hashes)
    duplicates.extend(source_duplicates)
    known_hashes.update(str(entry.get("hash", "")) for entry in source_duplicates)

    vector_duplicates = _vector_store_duplicate_entries(files, known_hashes=known_hashes)
    duplicates.extend(vector_duplicates)
    known_hashes.update(str(entry.get("hash", "")) for entry in vector_duplicates)

    data_duplicates = _data_pdf_duplicate_entries(files, known_hashes=known_hashes)
    duplicates.extend(data_duplicates)
    return duplicates


def _duplicate_entries_for_hash(file_hash: str) -> list[dict[str, Any]]:
    if not _is_sha256_hash(file_hash):
        raise HTTPException(status_code=400, detail="hash must be a 64-character SHA-256 hex string.")
    return _blocking_duplicate_entries([{"filename": "", "hash": str(file_hash or "").strip().lower()}])


# Corpus-cap check ([uploads] max_corpus_bytes). Sizing the corpus walks the
# db/ + processed/ trees, which is far too slow per upload on a large corpus,
# so the measurement is cached briefly; a just-finished job's growth is picked
# up at most one TTL later.
_CORPUS_BYTES_TTL_SECONDS = 300.0
_CORPUS_BYTES_CACHE: list[Any] = [0.0, 0]  # [monotonic_at_last_measure, bytes]


def _corpus_bytes_cached() -> int:
    now = time.monotonic()
    if _CORPUS_BYTES_CACHE[0] and now - _CORPUS_BYTES_CACHE[0] < _CORPUS_BYTES_TTL_SECONDS:
        return int(_CORPUS_BYTES_CACHE[1])
    total = estimate_dir_bytes(DB_DIR) + estimate_dir_bytes(PROCESSED_DIR)
    _CORPUS_BYTES_CACHE[0] = now
    _CORPUS_BYTES_CACHE[1] = int(total)
    return int(total)


def _check_corpus_capacity(incoming_bytes: int) -> None:
    """Reject an upload that would exceed the configured corpus cap.

    ``[uploads] max_corpus_bytes`` is documented as a shared-deployment cap;
    enforce it at the two upload entry points (multipart staging and the
    chunked-complete finalize). 0 disables.
    """
    max_corpus = UPLOADS_CONFIG["max_corpus_bytes"]
    if max_corpus <= 0 or incoming_bytes <= 0:
        return
    corpus_bytes = _corpus_bytes_cached()
    if corpus_bytes + incoming_bytes > max_corpus:
        raise HTTPException(
            status_code=507,
            detail=(
                f"Upload refused: the corpus cap would be exceeded "
                f"({corpus_bytes + incoming_bytes} > {max_corpus} bytes, "
                "[uploads] max_corpus_bytes)."
            ),
        )


async def _handle_upload_request(request: Request, *, require_source_groups: bool) -> dict[str, Any]:
    filenames: list[str] = []
    uploads: list[dict[str, Any]] = []
    used_names: set[str] = set()
    staging_dirs: dict[str, Path] = {}
    registered_jobs: list[tuple[str, list[dict[str, Any]]]] = []
    queued_job_ids: set[str] = set()

    try:
        form = await request.form()
        # Permission-set scope: uploading is a write, and the target category
        # must be inside the caller's allowlist. Unlike _sanitize_upload_category
        # (which leniently degrades stale/unknown keys), an out-of-scope
        # category is an authorization failure and fails the request.
        _require_write_identity(request)
        _require_category_allowed(request, str(form.get("category") or ""))
        force_duplicates = str(form.get("force_duplicates") or "").lower() in {"1", "true", "yes", "on"}
        job_id = uuid.uuid4().hex
        staging_dir = STAGING_DIR / job_id
        staging_dir.mkdir(parents=True, exist_ok=True)
        staging_dirs[job_id] = staging_dir
        raw_source_groups = [
            str(value or "")
            for key, value in form.multi_items()
            if key == "source_groups" and not isinstance(value, StarletteUploadFile)
        ]
        for _, value in form.multi_items():
            if not isinstance(value, StarletteUploadFile):
                continue

            filename = _safe_filename(value.filename or "")
            suffix = Path(filename).suffix.lower()

            if suffix == ".zip":
                # Server-side zip extraction (replaces browser-side fflate
                # unzipSync, which decompressed the whole archive into memory and
                # OOM'd on multi-GB zips). The zip is streamed to a temp file,
                # then PDF entries are extracted one at a time in 1 MiB chunks.
                zip_destination = staging_dir / f"{filename}.bin"
                try:
                    await run_in_threadpool(
                        _copy_upload_file_to_path,
                        value,
                        zip_destination,
                        max_bytes=UPLOADS_CONFIG["max_upload_bytes"],
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=413, detail=str(exc)) from exc
                finally:
                    await value.close()
                try:
                    extracted = await run_in_threadpool(
                        _extract_pdfs_from_zip,
                        zip_destination,
                        staging_dir,
                        used_names=used_names,
                        max_bytes=UPLOADS_CONFIG["max_upload_bytes"],
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=413, detail=str(exc)) from exc
                finally:
                    try:
                        zip_destination.unlink()
                    except OSError:
                        pass
                if not extracted:
                    raise HTTPException(
                        status_code=400,
                        detail=f"No PDF files were found inside {filename}.",
                    )
                for pdf_name, pdf_hash in extracted:
                    filenames.append(pdf_name)
                    uploads.append(
                        {
                            "filename": pdf_name,
                            "hash": pdf_hash,
                            "staging_path": str(staging_dir / pdf_name),
                            "staging_dir": str(staging_dir),
                            "job_id": job_id,
                        }
                    )
                continue

            if suffix != ".pdf":
                raise HTTPException(status_code=400, detail=f"Only PDF or ZIP uploads are supported: {filename}")

            base = filename
            counter = 1
            while filename.lower() in used_names:
                stem = Path(base).stem
                filename = f"{stem}-{counter}.pdf"
                counter += 1
            used_names.add(filename.lower())

            destination = staging_dir / filename
            try:
                digest = await run_in_threadpool(
                    _copy_upload_file_to_path,
                    value,
                    destination,
                    max_bytes=UPLOADS_CONFIG["max_upload_bytes"],
                )
            except ValueError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            finally:
                await value.close()
            filenames.append(filename)
            uploads.append(
                {
                    "filename": filename,
                    "hash": digest,
                    "staging_path": str(destination),
                    "staging_dir": str(staging_dir),
                    "job_id": job_id,
                }
            )

        if not filenames:
            raise HTTPException(status_code=400, detail="No PDF files were uploaded.")

        _assign_upload_source_groups(
            uploads,
            raw_source_groups,
            require_groups=require_source_groups,
        )

        # Counter instead of a per-item rescan: a max-size zip batch is
        # ~10k entries and the nested scan made this O(n^2) on the request
        # thread.
        hash_counts = Counter(item["hash"] for item in uploads)
        batch_duplicate_hashes = {
            item_hash for item_hash, count in hash_counts.items() if count > 1
        }
        if batch_duplicate_hashes:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Duplicate PDFs were selected in the same upload batch.",
                    "can_force": False,
                    "duplicates": [
                        {
                            "filename": item["filename"],
                            "hash": item["hash"],
                            "status": "selected_twice",
                        }
                        for item in uploads
                        if item["hash"] in batch_duplicate_hashes
                    ],
                },
            )

        registry = PdfRegistry(PDF_REGISTRY_PATH)
        duplicate_entries = await run_in_threadpool(_blocking_duplicate_entries, uploads)
        force_token = str(form.get("force_token") or "")
        force_token_valid = (
            force_duplicates
            and bool(duplicate_entries)
            and _force_upload_token_valid(
                force_token,
                upload_hashes=_upload_hashes(uploads),
                duplicate_hashes=_duplicate_hashes(duplicate_entries),
            )
        )
        if duplicate_entries and not force_token_valid:
            raise HTTPException(
                status_code=409,
                detail=_duplicate_response_detail(
                    message="One or more PDFs have already been uploaded or queued.",
                    duplicates=duplicate_entries,
                    files=uploads,
                ),
            )

        forced_hashes = {entry["hash"] for entry in duplicate_entries} if force_token_valid else set()
        options = _upload_options_from_form(form)
        _apply_upload_source_groups(uploads)
        # Enforce the corpus cap before anything is registered/queued: the
        # staged bytes are known exactly here.
        staged_bytes = 0
        for upload in uploads:
            try:
                staged_bytes += Path(str(upload["staging_path"])).stat().st_size
            except OSError:
                continue
        _check_corpus_capacity(staged_bytes)
        file_uploads = [
            {
                "filename": str(upload["filename"]),
                "hash": str(upload["hash"]),
                "staging_path": str(upload["staging_path"]),
                "source_group": normalize_source_group(upload.get("source_group")),
            }
            for upload in uploads
        ]
        registry.register_queued(
            job_id=job_id,
            files=file_uploads,
            forced_hashes=forced_hashes,
            options=options,
        )
        registered_jobs.append((job_id, file_uploads))
        job = job_queue.enqueue_upload(
            staging_dir=staging_dir,
            filenames=filenames,
            uploads=file_uploads,
            force_duplicate_hashes=sorted(forced_hashes),
            job_id=job_id,
            options=options,
        )
        queued_job_ids.add(job_id)
        # Background LLM tagging for PDFs the uploader left ungrouped.
        # Non-blocking: the job queue is unaffected and the trust registry
        # fills in as the model answers; a manual tag always wins later.
        _schedule_upload_auto_tag(file_uploads)

        job_payloads = [job.to_dict()]
        response = dict(job_payloads[0]) if job_payloads else {}
        response["jobs"] = job_payloads
        response["job_count"] = len(job_payloads)
        response["filenames"] = filenames
        return response
    except Exception:
        for registered_job_id, files in registered_jobs:
            if registered_job_id not in queued_job_ids:
                PdfRegistry(PDF_REGISTRY_PATH).mark_job_status(
                    job_id=registered_job_id,
                    files=files,
                    status="failed",
                    error="Upload was not queued.",
                )
        for staging_job_id, staging_dir in staging_dirs.items():
            if staging_job_id not in queued_job_ids:
                shutil.rmtree(staging_dir, ignore_errors=True)
        raise


@app.get("/api/uploads/check-hash")
def check_upload_hash(hash: str):
    duplicates = _duplicate_entries_for_hash(hash)
    return {
        "hash": str(hash or "").strip().lower(),
        "exists": bool(duplicates),
        "duplicates": duplicates,
    }


@app.post("/api/uploads")
async def upload_files(request: Request):
    return await _handle_upload_request(request, require_source_groups=True)


@app.post("/api/uploads/direct")
async def upload_files_direct(request: Request):
    return await _handle_upload_request(request, require_source_groups=False)


# --- Chunked / resumable uploads -------------------------------------------
# For large single files (multi-GB PDFs) a single multipart POST is unreliable:
# a network drop at 80% restarts from zero. This three-step protocol lets the
# client upload in configurable chunks, resuming from the last received offset
# after a dropout:
#   1. POST /api/uploads/chunk      -> append a chunk to a .part file
#   2. GET  /api/uploads/chunk_status -> query current offset (for resume)
#   3. POST /api/uploads/complete   -> finalize, hash, register, enqueue
# The .part files live in the staging dir and are cleaned up on complete/abort.

_CHUNK_UPLOADS: dict[str, dict[str, Any]] = {}
_CHUNK_UPLOADS_LOCK = threading.Lock()
# One lock per in-flight upload_id: the offset check + append pair must be
# atomic per upload or two concurrent chunk POSTs can interleave writes and
# corrupt the .part file. Entries are reference-counted (see
# _upload_append_lock) so a waiter can never be left serializing on an
# orphaned lock object that a concurrent completer/pruner removed from the
# registry while a third caller created a fresh entry.
_CHUNK_UPLOAD_APPEND_LOCKS: dict[str, tuple[threading.Lock, int]] = {}

# upload_id values are server-generated ``uuid4().hex`` tokens. They become
# path components (<staging>/<upload_id>/...), so anything that is not a bare
# 32-char hex token is rejected: this is the containment check that keeps a
# crafted upload_id (``..\\``, an absolute path, ...) from escaping the
# staging directory.
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _require_upload_id(value: Any) -> str:
    upload_id = str(value or "").strip().lower()
    if not _UPLOAD_ID_RE.match(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload_id format.")
    return upload_id


def _upload_append_lock(upload_id: str) -> threading.Lock:
    """Create-or-get the per-upload lock and register this caller as a user.

    The reference count is taken under the global lock BEFORE the caller
    blocks on the per-upload lock, so any concurrent user is always visible
    in the registry; the entry is dropped only when the last registered user
    releases.
    """
    with _CHUNK_UPLOADS_LOCK:
        entry = _CHUNK_UPLOAD_APPEND_LOCKS.get(upload_id)
        if entry is None:
            entry = (threading.Lock(), 0)
            _CHUNK_UPLOAD_APPEND_LOCKS[upload_id] = entry
        lock, refs = entry
        _CHUNK_UPLOAD_APPEND_LOCKS[upload_id] = (lock, refs + 1)
        return lock


def _drop_upload_append_lock(upload_id: str, lock: threading.Lock | None = None) -> None:
    """Release this caller's reference; remove the entry at zero refs."""
    with _CHUNK_UPLOADS_LOCK:
        entry = _CHUNK_UPLOAD_APPEND_LOCKS.get(upload_id)
        if entry is None:
            return
        if lock is not None and entry[0] is not lock:
            # A newer entry replaced the one this caller holds (should not
            # happen with correct refcounting); leave the registry alone.
            return
        refs = entry[1] - 1
        if refs <= 0:
            _CHUNK_UPLOAD_APPEND_LOCKS.pop(upload_id, None)
        else:
            _CHUNK_UPLOAD_APPEND_LOCKS[upload_id] = (entry[0], refs)


def _prune_abandoned_uploads(max_age_seconds: float = 86400.0) -> int:
    """Remove chunked upload state and .part files older than *max_age_seconds*."""
    now = datetime.now(timezone.utc)
    with _CHUNK_UPLOADS_LOCK:
        expired = [
            uid for uid, meta in _CHUNK_UPLOADS.items()
            if (now - datetime.fromisoformat(meta.get("started_at", now.isoformat()))).total_seconds() > max_age_seconds
        ]
    pruned = 0
    for uid in expired:
        # Take the per-upload append lock so a chunk POST cannot be mid-append
        # while the .part is removed. The lock reference is held by THIS caller
        # until the drop below, so the registry entry cannot vanish mid-use.
        append_lock = _upload_append_lock(uid)
        try:
            with append_lock:
                with _CHUNK_UPLOADS_LOCK:
                    meta = _CHUNK_UPLOADS.get(uid)
                    if meta is None:
                        continue
                    still_old = (
                        now - datetime.fromisoformat(meta.get("started_at", now.isoformat()))
                    ).total_seconds() > max_age_seconds
                    if not still_old:
                        continue  # a chunk landed since the snapshot; keep it
                    _CHUNK_UPLOADS.pop(uid, None)
                part = _chunk_part_path(uid)
                try:
                    if part.exists():
                        part.unlink()
                    if part.parent.exists() and not any(part.parent.iterdir()):
                        part.parent.rmdir()
                except OSError:
                    pass
        finally:
            _drop_upload_append_lock(uid, append_lock)
        pruned += 1
    return pruned


def _upload_cleanup_loop(interval: float = 3600.0) -> None:
    """Background daemon that prunes abandoned chunked uploads hourly."""
    while True:
        import time as _time
        _time.sleep(interval)
        try:
            count = _prune_abandoned_uploads()
            if count:
                logger.info("Pruned %d abandoned chunked upload(s)", count)
        except Exception:  # noqa: BLE001 - daemon must not crash
            pass


threading.Thread(target=_upload_cleanup_loop, daemon=True, name="upload-cleanup").start()


def _chunk_part_path(upload_id: str) -> Path:
    return STAGING_DIR / upload_id / f"{upload_id}.part"


@app.post("/api/uploads/chunk")
async def upload_chunk(request: Request):
    """Append one chunk to a resumable .part file.

    Accepts multipart with fields: ``upload_id``, ``filename``, ``offset``,
    ``total_size``, and ``chunk`` (the bytes). The chunk is appended to
    ``<staging>/<upload_id>/<upload_id>.part`` after validating the offset
    matches the current file size (sequential append). Returns the new offset
    so the client knows where to resume.
    """
    form = await request.form()
    upload_id = _require_upload_id(form.get("upload_id") or uuid.uuid4().hex)
    filename = _safe_filename(str(form.get("filename") or "upload.pdf"))
    try:
        total_size = int(form.get("total_size") or 0)
        offset = int(form.get("offset") or 0)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="total_size and offset must be integers.")
    if total_size < 0 or offset < 0:
        raise HTTPException(status_code=400, detail="total_size and offset must be non-negative.")
    chunk_field = form.get("chunk")
    if not isinstance(chunk_field, StarletteUploadFile):
        raise HTTPException(status_code=400, detail="Missing 'chunk' file field.")
    if Path(filename).suffix.lower() not in {".pdf", ".zip"}:
        raise HTTPException(status_code=400, detail=f"Only PDF or ZIP chunks are supported: {filename}")

    max_upload = UPLOADS_CONFIG["max_upload_bytes"]
    if max_upload and total_size > max_upload:
        raise HTTPException(status_code=413, detail=f"File exceeds size limit ({total_size} > {max_upload}).")

    part_path = _chunk_part_path(upload_id)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize the offset check + append per upload_id so concurrent chunk
    # POSTs cannot both pass the size check and interleave writes.
    append_lock = _upload_append_lock(upload_id)
    try:
        with append_lock:
            current_size = part_path.stat().st_size if part_path.exists() else 0
            if offset != current_size:
                # Offset mismatch: client is out of sync. Tell it the real offset.
                raise HTTPException(
                    status_code=409,
                    detail={"error": "offset_mismatch", "expected_offset": current_size},
                )

            # Append the chunk in 1 MiB pieces so memory stays flat. The client-
            # declared total_size is advisory only; the append is hard-capped at
            # max_upload against the REAL file size, or a crafted client could
            # declare a tiny total_size per chunk and grow the .part forever.
            chunk_field.file.seek(0)
            written = 0
            over_limit = False
            with part_path.open("ab") as handle:
                for piece in iter(lambda: chunk_field.file.read(1024 * 1024), b""):
                    if max_upload and current_size + written + len(piece) > max_upload:
                        over_limit = True
                        break
                    handle.write(piece)
                    written += len(piece)
            if over_limit:
                # Roll the partial append back so the stored offset stays
                # consistent for whoever inspects it next.
                try:
                    with part_path.open("r+b") as handle:
                        handle.truncate(current_size)
                except OSError:
                    pass
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds size limit ({max_upload} bytes).",
                )
    finally:
        _drop_upload_append_lock(upload_id, append_lock)
        # Close on every path: the 409/413 raises above would otherwise leave
        # the spooled upload file to GC.
        await chunk_field.close()

    new_size = current_size + written
    with _CHUNK_UPLOADS_LOCK:
        _CHUNK_UPLOADS[upload_id] = {
            "filename": filename,
            "total_size": total_size,
            "received": new_size,
            "started_at": _CHUNK_UPLOADS.get(upload_id, {}).get("started_at") or _utcnow(),
        }
    return {"upload_id": upload_id, "offset": new_size, "received": written}


@app.get("/api/uploads/chunk_status")
def chunk_status(upload_id: str):
    """Return the current received offset for a chunked upload (for resume)."""
    upload_id = _require_upload_id(upload_id)
    part_path = _chunk_part_path(upload_id)
    size = part_path.stat().st_size if part_path.exists() else 0
    meta = _CHUNK_UPLOADS.get(upload_id, {})
    return {
        "upload_id": upload_id,
        "offset": size,
        "filename": meta.get("filename", ""),
        "total_size": meta.get("total_size", 0),
        "complete": bool(meta.get("total_size")) and size >= int(meta.get("total_size") or 0),
    }


@app.post("/api/uploads/complete")
async def complete_chunked_upload(request: Request):
    """Finalize a chunked upload: rename .part, hash, and enqueue as an upload job.

    Accepts JSON: ``{upload_id, filename, source_groups?, force_duplicates?,
    force_token?, category?}``. The .part file is renamed to its final filename
    and processed exactly like a normal upload (dedupe, registry, ingest/index
    job). Forcing a duplicate requires the signed force token issued with the
    409, same as the multipart path.
    """
    payload = await _optional_json(request)
    # Permission-set scope: same write + category checks as the multipart path.
    _require_write_identity(request)
    _require_category_allowed(request, str(payload.get("category") or ""))
    upload_id = _require_upload_id(payload.get("upload_id"))
    filename = _safe_filename(str(payload.get("filename") or "upload.pdf"))
    part_path = _chunk_part_path(upload_id)
    if not part_path.exists():
        raise HTTPException(status_code=404, detail=f"No chunked upload found for {upload_id}.")
    if Path(filename).suffix.lower() not in {".pdf", ".zip"}:
        raise HTTPException(status_code=400, detail=f"Only PDF or ZIP uploads are supported: {filename}")

    # The .part file IS the whole upload, so this is the true per-file size.
    # The per-chunk endpoint can only check the client-declared total_size;
    # enforce the real cap here before anything is copied.
    max_upload = UPLOADS_CONFIG["max_upload_bytes"]
    part_size = part_path.stat().st_size
    if max_upload and part_size > max_upload:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds size limit ({part_size} > {max_upload} bytes).",
        )
    _check_corpus_capacity(part_size)

    job_id = uuid.uuid4().hex
    staging_dir = STAGING_DIR / job_id
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Hold the per-upload append lock across copy + delete + state cleanup so a
    # late chunk POST cannot append to the .part while it is being finalized,
    # and so this completion cannot swap the append lock out from under an
    # in-flight append. The existence check is INSIDE the lock: checking
    # outside would race a concurrent complete/prune that consumes the .part
    # between the check and the open (an unhandled FileNotFoundError -> 500).
    append_lock = _upload_append_lock(upload_id)
    try:
        with append_lock:
            if not part_path.exists():
                raise HTTPException(status_code=404, detail=f"No chunked upload found for {upload_id}.")
            digest = hashlib.sha256()
            final_path = staging_dir / filename
            try:
                with part_path.open("rb") as src, final_path.open("wb") as dst:
                    for piece in iter(lambda: src.read(1024 * 1024), b""):
                        digest.update(piece)
                        dst.write(piece)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=404,
                    detail=f"No chunked upload found for {upload_id}.",
                ) from exc
            try:
                part_path.unlink()
            except OSError:
                pass
            with _CHUNK_UPLOADS_LOCK:
                _CHUNK_UPLOADS.pop(upload_id, None)
    finally:
        _drop_upload_append_lock(upload_id, append_lock)

    file_hash = digest.hexdigest()
    uploads = [{
        "filename": filename,
        "hash": file_hash,
        "staging_path": str(final_path),
        "staging_dir": str(staging_dir),
        "job_id": job_id,
    }]
    force_duplicates = str(payload.get("force_duplicates") or "").lower() in {"1", "true", "yes", "on"}
    source_group = normalize_source_group(payload.get("source_groups") or "")

    # Inline registration: dedupe check then register + enqueue. Mirrors the
    # tail of _handle_upload_request but for a single already-on-disk file.
    # Forcing a duplicate requires the same signed, TTL-bound force token the
    # multipart path demands -- the boolean alone is not sufficient.
    duplicate_entries = await run_in_threadpool(_blocking_duplicate_entries, uploads)
    force_token = str(payload.get("force_token") or "")
    force_token_valid = (
        force_duplicates
        and bool(duplicate_entries)
        and _force_upload_token_valid(
            force_token,
            upload_hashes=_upload_hashes(uploads),
            duplicate_hashes=_duplicate_hashes(duplicate_entries),
        )
    )
    if duplicate_entries and not force_token_valid:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise HTTPException(
            status_code=409,
            detail=_duplicate_response_detail(
                message="This PDF has already been uploaded or queued.",
                duplicates=duplicate_entries,
                files=uploads,
            ),
        )
    forced_hashes = {entry["hash"] for entry in duplicate_entries} if force_token_valid else set()
    file_uploads = [{
        "filename": filename,
        "hash": file_hash,
        "staging_path": str(final_path),
        "source_group": source_group,
    }]
    # Persist the requested source group into the trust registry now, like the
    # multipart path does -- the registry entry alone is invisible to the
    # Library listing and to the auto-tagger's ungrouped filter.
    _apply_upload_source_groups(file_uploads)
    options = _default_upload_options()
    if payload.get("category") is not None:
        options["category"] = _sanitize_upload_category(payload.get("category"))
    try:
        PdfRegistry(PDF_REGISTRY_PATH).register_queued(
            job_id=job_id,
            files=file_uploads,
            forced_hashes=forced_hashes,
            options=options,
        )
        job = job_queue.enqueue_upload(
            staging_dir=staging_dir,
            filenames=[filename],
            uploads=file_uploads,
            force_duplicate_hashes=sorted(forced_hashes),
            job_id=job_id,
            options=options,
        )
    except Exception:
        PdfRegistry(PDF_REGISTRY_PATH).mark_job_status(
            job_id=job_id,
            files=file_uploads,
            status="failed",
            error="Chunked upload was not queued.",
        )
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    # Background LLM tagging for ungrouped uploads, same as the multipart
    # path. Non-blocking: the job queue is unaffected.
    _schedule_upload_auto_tag(file_uploads)
    # Copy before embedding the response in its own "jobs" list -- assigning
    # the dict into itself makes the response cyclic and the JSON encoder
    # RecursionErrors (a queued job whose client saw a 500).
    payload = job.to_dict()
    response = dict(payload)
    response["jobs"] = [payload]
    response["job_count"] = 1
    response["filenames"] = [filename]
    return response


async def _optional_json(request: Request) -> dict[str, Any]:
    body = await request.body()
    if not body:
        return {}
    try:
        value = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from exc
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    return value


def _request_validation_error(exc: ValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail=exc.errors())


@app.post("/api/reindex")
async def reindex(request: Request):
    # Whole-corpus maintenance: spans every category, so admin-level.
    _require_admin_identity(request)
    try:
        payload = ReindexRequest(**await _optional_json(request))
    except ValidationError as exc:
        raise _request_validation_error(exc) from exc
    job = job_queue.enqueue_reindex(options=_model_dump(payload))
    return job.to_dict()


@app.post("/api/reingest")
def reingest(request: Request):
    _require_admin_identity(request)
    _ensure_index_mutation_allowed()
    try:
        job = enqueue_full_reingest(
            registry_path=PDF_REGISTRY_PATH,
            processed_dir=PROCESSED_DIR,
            staging_root=STAGING_DIR,
            root_dir=ROOT_DIR,
            data_dir=DATA_DIR,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    response = job.to_dict()
    response["reingest"] = True
    return response


@app.get("/api/index/backups")
def index_backups(request: Request):
    # Check the client's ETag before building the payload: listing backups
    # stats and opens every snapshot, which a 304 would throw away.
    _require_admin_identity(request)
    seed = _file_signature(index_backup_root(DB_DIR))
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    payload = {"backups": list_index_backups(DB_DIR), "keep": LANCEDB_BACKUP_KEEP}
    return _etagged_json(request, payload, seed)


@app.post("/api/index/backup")
def backup_index(request: Request):
    _require_admin_identity(request)
    _ensure_index_mutation_allowed()
    job = job_queue.enqueue_backup()
    return job.to_dict()


@app.post("/api/index/rebuild")
def rebuild_index(request: Request):
    _require_admin_identity(request)
    _ensure_index_mutation_allowed()
    job = job_queue.enqueue_rebuild()
    return job.to_dict()


@app.post("/api/index/rebuild_vector_index")
def rebuild_vector_index(request: Request):
    """Re-train the ANN vector index on the live DB without re-embedding.

    Useful after many incremental reindex_source operations leave the IVF
    partitions suboptimal. Cheaper than a full rebuild (no embedding) but still
    blocks queries briefly while the index is rebuilt under the index lock.
    """
    _require_admin_identity(request)
    _ensure_index_mutation_allowed()
    job = job_queue.enqueue_rebuild_vector_index()
    return job.to_dict()


@app.post("/api/index/compact")
def compact_index(request: Request):
    """Compact the live LanceDB table to reclaim space from reindex cycles.

    Each incremental ``reindex_source`` leaves tombstoned (deleted) rows that
    accumulate on disk until a compaction merges fragments and drops them. At
    100GB scale, many incremental updates can leave the index bloated relative
    to its live row count. This triggers LanceDB's ``optimize`` under the index
    lock and reports bytes reclaimed. Safe to run periodically; the only cost is
    brief query blocking while the compaction runs.
    """
    _require_admin_identity(request)
    _ensure_index_mutation_allowed()
    job = job_queue.enqueue_compact()
    return job.to_dict()


@app.post("/api/index/restore")
async def restore_index(request: Request):
    _require_admin_identity(request)
    try:
        payload = RestoreBackupRequest(**await _optional_json(request))
    except ValidationError as exc:
        raise _request_validation_error(exc) from exc
    _ensure_index_mutation_allowed()
    try:
        job = job_queue.enqueue_restore(backup_name=payload.backup_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs(request: Request, offset: int = 0, limit: int = 10, search: str = "", status: str = "all"):
    status_filter = status.strip().lower() or "all"
    if status_filter not in {"all", "active", "queued", "running", "paused_for_queries", "done", "failed", "cancelled"}:
        raise HTTPException(status_code=400, detail=f"Unknown job status filter: {status}")
    # Seed the ETag from the queue's monotonically incremented state version
    # BEFORE building the payload, mirroring /api/pdfs: the 2s active-job poll
    # can then 304 without paying the O(all-jobs) serialization. The version
    # bumps on every observable queue change (status/progress/log/pool), so no
    # stale payload can be served.
    allowed_categories = _identity_allowed_categories(request)
    resolved_limit = JOBS_MAX_PAGE_SIZE if limit <= 0 else min(limit, JOBS_MAX_PAGE_SIZE)
    seed = _signature_from_parts(
        "jobs",
        job_queue.state_version(),
        offset,
        limit,
        search,
        status_filter,
        _identity_scope_signature(request),
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    payload = list_job_rows(
        offset=offset, limit=resolved_limit, search=search,
        status_filter=status_filter,
        allowed_categories=allowed_categories,
    )
    return _etagged_json(request, payload, seed)


@app.get("/api/jobs/{job_id}")
def get_job(request: Request, job_id: str):
    job = job_queue.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    _require_category_allowed(request, _job_scope_category(job))
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str):
    _require_write_identity(request)
    try:
        job = job_queue.get_job(job_id)
        if job is not None:
            _require_category_allowed(request, _job_scope_category(job))
        return job_queue.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# --- Categories ("split databases") -----------------------------------------


class BulkCategoryMoveRequest(BaseModel):
    source_hashes: list[str] = Field(min_length=1)
    category: str


def _category_listing() -> dict[str, Any]:
    """Category rows with per-index stats for the Admin/Library surfaces."""
    entries = _category_store().list_categories(anchor_db_dir=DB_DIR)
    counts = _category_store().membership_counts()
    total_sources = len(_pdf_source_fields(registry_path=PDF_REGISTRY_PATH, processed_dir=PROCESSED_DIR))
    listing: list[dict[str, Any]] = []
    with INDEX_LOCK:
        for entry in entries:
            item = dict(entry)
            key = str(item["key"])
            if key == GENERAL_CATEGORY_KEY:
                # General membership is the absence of a row.
                item["source_count"] = max(0, total_sources - sum(int(v) for v in counts.values()))
            else:
                item["source_count"] = int(counts.get(key, 0))
            dir_path = Path(item.get("db_dir") or "")
            store = _index_store(dir_path)
            if store.exists():
                try:
                    item["record_count"] = store.count()
                    model, dim = store.metadata()
                    item["embedding_model"] = model
                    item["embedding_dim"] = dim
                except Exception as exc:
                    # A category directory can vanish mid-poll (concurrent
                    # delete) or hold a locked/corrupt index; a routine listing
                    # poll must degrade, not 500. Keep the row shape complete
                    # so the UI never sees undefined fields.
                    logger.warning("Category index %s unreadable: %s", dir_path, exc)
                    item["record_count"] = 0
                    item.setdefault("embedding_model", "")
                    item.setdefault("embedding_dim", 0)
            else:
                item["record_count"] = 0
            listing.append(item)
    return {"categories": listing, "total_sources": total_sources}


@app.get("/api/categories")
def list_categories(request: Request):
    seed = _scoped_signature(
        _signature_from_parts(
            "cats:" + _category_store().state_version(),
            "reg:" + registry_state_version(PDF_REGISTRY_PATH),
            _file_signature(DB_DIR / INDEX_MANIFEST_FILENAME),
            # Two identities with different permission sets must never share a
            # cached 304 body.
            _identity_scope_signature(request),
        ),
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    payload = _category_listing()
    payload["categories"] = _filter_category_entries(request, payload["categories"])
    return _etagged_json(request, payload, seed)


@app.post("/api/categories")
async def create_category(request: Request):
    _require_admin_identity(request)
    payload = await _optional_json(request)
    try:
        # Free-form names are slugged ("Team A" -> "team-a"); the label keeps
        # the user's original text.
        entry = _category_store().create_category(
            slugify_category_key(payload.get("key")), payload.get("label")
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    entry = dict(entry)
    entry["db_dir"] = str(category_db_dir(DB_DIR, str(entry["key"])))
    entry["exists"] = False
    return {"category": entry}


@app.post("/api/categories/{key}/label")
async def rename_category(key: str, request: Request):
    _require_admin_identity(request)
    payload = await _optional_json(request)
    try:
        entry = _category_store().rename_category(key, payload.get("label"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"category": entry}


@app.post("/api/categories/{key}/weight")
async def update_category_weight(key: str, request: Request):
    """Update the category's retrieval multiplier (admin only)."""
    _require_admin_identity(request)
    payload = await _optional_json(request)
    try:
        entry = _category_store().update_weight(key, payload.get("weight"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"category": entry}


@app.delete("/api/categories/{key}")
def delete_category(key: str, request: Request):
    _require_admin_identity(request)
    _ensure_index_mutation_allowed()
    try:
        _category_store().delete_category(key)
    except ValueError as exc:
        text = str(exc)
        status = 404 if text.startswith("Unknown category") else 409
        raise HTTPException(status_code=status, detail=text) from exc
    normalized = normalize_category_key(key)
    dir_path = category_db_dir(DB_DIR, normalized)
    if dir_path != Path(DB_DIR) and dir_path.exists():
        # Drop the cached LanceDB store BEFORE removing the directory and
        # under INDEX_LOCK: on Windows an open (memory-mapped) dataset makes
        # the rmtree fail with a sharing violation, and because the registry
        # row is already gone a retry would 404 -- leaving the directory
        # permanently orphaned and undeletable through the API.
        with INDEX_LOCK:
            with _INDEX_CACHE_LOCK:
                _INDEX_STORE_CACHE.pop(str(dir_path), None)
            import gc as _gc

            _gc.collect()  # release lingering handles on the dropped store
            try:
                _remove_path(dir_path)
            except OSError as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Category removed from the registry, but its index directory "
                    f"could not be deleted: {exc}",
                ) from exc
    else:
        with _INDEX_CACHE_LOCK:
            _INDEX_STORE_CACHE.pop(str(dir_path), None)
    return {"deleted": True, "key": normalized}


@app.post("/api/pdfs/categories/bulk")
def move_pdf_categories(request: Request, payload: BulkCategoryMoveRequest):
    """Queue a transfer of documents into a category (reuses vectors, so a
    move costs no re-embedding). ``category`` "general" moves back to the
    default index."""
    # Admins move anything; write-capable keys only within their own category
    # scope (every source's current category AND the target must be allowed).
    _require_write_identity(request)
    _ensure_index_mutation_allowed()
    try:
        target_key = normalize_category_key(payload.category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if target_key != GENERAL_CATEGORY_KEY and _category_store().get_category(target_key) is None:
        raise HTTPException(status_code=400, detail=f"Unknown category: {target_key}")
    _require_category_allowed(request, target_key)

    hashes: list[str] = []
    seen: set[str] = set()
    failed: list[dict[str, str]] = []
    # One full-corpus listing shared by every hash in the request; per-hash
    # listings would be O(len(source_hashes) x corpus) on the merged
    # registry+source-map view (the UI's "select all" sends thousands).
    known_rows = _pdf_rows_by_hash()
    allowed = _identity_allowed_categories(request)
    if allowed is not None:
        memberships = _category_store().memberships_for(list(known_rows.keys()))
    else:
        memberships = {}
    for raw_hash in payload.source_hashes:
        source_hash = str(raw_hash or "").strip()
        if not source_hash:
            failed.append({"source_hash": source_hash, "error": "source_hash cannot be empty"})
            continue
        if source_hash in seen:
            continue
        seen.add(source_hash)
        if source_hash not in known_rows:
            failed.append({"source_hash": source_hash, "error": "Unknown source hash."})
            continue
        if allowed is not None:
            current = memberships.get(source_hash, GENERAL_CATEGORY_KEY)
            if current not in allowed:
                failed.append(
                    {"source_hash": source_hash, "error": "Category not permitted for this API key."}
                )
                continue
        hashes.append(source_hash)
    if not hashes:
        raise HTTPException(status_code=400, detail="At least one known source hash is required.")

    job = job_queue.enqueue_transfer_sources(source_hashes=hashes, target_category=target_key)
    response = job.to_dict()
    response["failed"] = failed
    return response


@app.get("/api/pdfs")
def pdf_documents(
    request: Request,
    search: str = "",
    offset: int = 0,
    limit: int = 10,
    source_group: str = "",
    trust_status: str = "",
    category: str = "",
    status: str = "",
    quality: str = "",
    facets: bool = False,
    sort: str = "",
):
    # An explicitly requested category outside the identity's permission set
    # is a visibility violation -> 403, never an empty-but-200 listing.
    allowed_categories = _identity_allowed_categories(request)
    if allowed_categories is not None and category.strip().lower() not in ("", "all"):
        _require_category_allowed(request, category)
    # The PDF list only changes when ingestion/indexing writes the registry,
    # source map, trust registry, or index manifest. Short-circuit unchanged
    # polls with a conditional 304 instead of rebuilding the whole list.
    # Registry/source-map freshness comes from their SQLite data_version
    # counters; those two stores are no longer stat-able JSON files. Category
    # membership contributes its own SQLite version token.
    seed = _scoped_signature(
        _signature_from_parts(
            "reg:" + registry_state_version(PDF_REGISTRY_PATH),
            "srcmap:" + source_map_state_version(PROCESSED_DIR),
            "cats:" + _category_store().state_version(),
            _file_signature(
                DOCUMENT_TRUST_PATH,
                DB_DIR / INDEX_MANIFEST_FILENAME,
            ),
            _identity_scope_signature(request),
        ),
        search=search,
        offset=offset,
        limit=limit,
        source_group=source_group,
        trust_status=trust_status,
        sort=sort,
        category=category,
        status=status,
        quality=quality,
        facets=int(facets),
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    resolved_limit = PDFS_MAX_PAGE_SIZE if limit <= 0 else min(limit, PDFS_MAX_PAGE_SIZE)
    payload = list_pdf_documents(
        search=search,
        offset=offset,
        limit=resolved_limit,
        source_group=source_group,
        trust_status=trust_status,
        sort=sort,
        category=category,
        status=status,
        quality=quality,
        facets=facets,
        allowed_categories=allowed_categories,
    )
    return _etagged_json(request, payload, seed)


def _pdf_rows_by_hash(*, enrich: bool = False) -> dict[str, dict[str, Any]]:
    """All PDF rows keyed by source hash from ONE listing call.

    ``list_pdf_documents`` merges registry + source map + trust + manifest
    stats for the whole corpus, so callers that need rows for several hashes
    (bulk trust updates, auto-tagging) must build this map once instead of
    re-listing per hash.

    Default is ``enrich=False`` plus the cheap in-memory trust attachment:
    callers that only read registry/trust/category fields (existence checks,
    auto-tag candidate selection) would otherwise pay a whole-corpus disk
    walk for path stats and markdown quality. Callers that re-render the
    rows in the UI (bulk trust update responses) pass ``enrich=True`` so
    cells backed by response-only fields (download_url, quality, ...) keep
    their values.
    """
    rows = list_pdf_documents(search="", offset=0, limit=None, enrich=enrich)["pdfs"]
    if enrich:
        return {str(item.get("hash") or ""): item for item in rows if item.get("hash")}
    documents = _load_trust_registry(copy=False).get("documents", {})
    if not isinstance(documents, dict):
        documents = {}
    rows_by_hash: dict[str, dict[str, Any]] = {}
    for item in rows:
        source_hash = str(item.get("hash") or "")
        if not source_hash:
            continue
        item["trust"] = _normalize_trust_entry(source_hash, documents.get(source_hash))
        rows_by_hash[source_hash] = item
    return rows_by_hash


def _pdf_row_for_hash(source_hash: str) -> dict[str, Any] | None:
    documents = list_pdf_documents(search=source_hash, offset=0, limit=None)["pdfs"]
    return next((item for item in documents if item.get("hash") == source_hash), None)


@app.get("/api/assets/{asset_id}")
def image_asset(asset_id: str):
    from src.asset_store import ImageAssetStore

    store = ImageAssetStore(ASSET_DIR)
    entry = store.get_asset(asset_id)
    path = store.asset_path(asset_id)
    if entry is None or path is None:
        raise HTTPException(status_code=404, detail="Image asset not found.")
    return FileResponse(
        path,
        media_type=str(entry.get("mime_type") or "image/png"),
        filename=path.name,
        content_disposition_type="inline",
        # Asset ids are content-addressed (asset_id embeds the image sha), so a
        # given id can never change bytes -- cache hard and skip the per-view
        # revalidation chatter that table re-renders otherwise trigger.
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


def _markdown_path_for_hash(source_hash: str) -> tuple[Path, str]:
    row = _pdf_row_for_hash(source_hash)
    raw_path = str(row.get("processed_markdown_path") or "") if row else ""
    if not raw_path:
        raise FileNotFoundError(f"No processed Markdown registered for {source_hash}.")
    path = _resolve_markdown_path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed Markdown is missing: {path}")
    return path, str(row.get("filename") or source_hash)


def _pdf_file_response(source_hash: str, *, inline: bool) -> FileResponse:
    try:
        path, filename = resolve_pdf_download_path(source_hash)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=filename,
        content_disposition_type="inline" if inline else "attachment",
    )


def _source_category_key(source_hash: str) -> str:
    """The category a registered document belongs to (General when unassigned)."""
    try:
        memberships = _category_store().memberships_for([source_hash])
    except Exception:
        return GENERAL_CATEGORY_KEY
    return memberships.get(source_hash) or GENERAL_CATEGORY_KEY


def _require_source_category_allowed(request: Request, source_hash: str) -> None:
    """403 unless the document's category is inside the identity's allowlist."""
    _require_category_allowed(request, _source_category_key(source_hash))


@app.get("/api/pdfs/{source_hash}/download")
def download_pdf(request: Request, source_hash: str):
    _require_source_category_allowed(request, source_hash)
    return _pdf_file_response(source_hash, inline=False)


@app.get("/api/pdfs/{source_hash}/view")
def view_pdf(request: Request, source_hash: str):
    _require_source_category_allowed(request, source_hash)
    return _pdf_file_response(source_hash, inline=True)


@app.get("/api/pdfs/{source_hash}/markdown")
def pdf_markdown_text(request: Request, source_hash: str):
    """Serve the processed Markdown for a source, for in-app text preview.

    Review must not depend on the original PDF being reachable (bulk corpora
    often live on another volume); the extracted Markdown is always the
    canonical reviewed artifact.
    """
    _require_source_category_allowed(request, source_hash)
    try:
        path, _filename = _markdown_path_for_hash(source_hash)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Processed Markdown is unreadable.") from exc
    return {"markdown": text}


def _delete_pdf_document_payload(source_hash: str) -> dict[str, Any]:
    """Delete one source (registry row, files, index records, trust entry).

    Shared by the single-doc DELETE and the bulk endpoint; raises the same
    HTTPException taxonomy per hash.
    """
    _ensure_index_mutation_allowed()
    try:
        return delete_pdf_document(
            source_hash,
            registry_path=PDF_REGISTRY_PATH,
            processed_dir=PROCESSED_DIR,
            db_dir=DB_DIR,
            trust_path=DOCUMENT_TRUST_PATH,
            root_dir=ROOT_DIR,
            data_dir=DATA_DIR,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/pdfs/{source_hash}")
def delete_pdf(request: Request, source_hash: str):
    _require_write_identity(request)
    _require_source_category_allowed(request, source_hash)
    return _delete_pdf_document_payload(source_hash)


def _bulk_pdf_job_op(
    request: Request,
    payload: BulkPdfHashesRequest,
    *,
    enqueue_one,
    verb: str,
) -> dict[str, Any]:
    """Enqueue a per-source job (reprocess/reindex) for many hashes at once.

    Permissions are resolved for the whole batch before anything is queued;
    per-hash failures (403/404) land in ``failed`` without aborting the rest.
    """
    _require_write_identity(request)
    hashes, failed = _bulk_scoped_hashes(request, payload.source_hashes)
    queued: list[dict[str, str]] = []
    for source_hash in hashes:
        try:
            job = enqueue_one(source_hash)
        except HTTPException as exc:
            failed.append({"source_hash": source_hash, "error": str(exc.detail)})
            continue
        except (PermissionError, FileNotFoundError, ValueError) as exc:
            failed.append({"source_hash": source_hash, "error": str(exc)})
            continue
        queued.append({"source_hash": source_hash, "job_id": str(getattr(job, "id", "") or "")})
    return {"verb": verb, "queued": queued, "failed": failed}


@app.post("/api/pdfs/delete-bulk")
def delete_pdf_bulk(request: Request, payload: BulkPdfHashesRequest):
    _require_write_identity(request)
    hashes, failed = _bulk_scoped_hashes(request, payload.source_hashes)
    deleted: list[str] = []
    for source_hash in hashes:
        try:
            _delete_pdf_document_payload(source_hash)
        except HTTPException as exc:
            failed.append({"source_hash": source_hash, "error": str(exc.detail)})
            continue
        deleted.append(source_hash)
    return {"deleted": deleted, "failed": failed}


@app.post("/api/pdfs/reprocess-bulk")
def reprocess_pdf_bulk(request: Request, payload: BulkPdfHashesRequest):
    return _bulk_pdf_job_op(
        request,
        payload,
        enqueue_one=lambda source_hash: enqueue_source_reprocess(
            source_hash,
            registry_path=PDF_REGISTRY_PATH,
            processed_dir=PROCESSED_DIR,
            staging_root=STAGING_DIR,
            root_dir=ROOT_DIR,
            data_dir=DATA_DIR,
        ),
        verb="reprocess",
    )


@app.post("/api/pdfs/reindex-bulk")
def reindex_pdf_bulk(request: Request, payload: BulkPdfHashesRequest):
    return _bulk_pdf_job_op(
        request,
        payload,
        enqueue_one=lambda source_hash: enqueue_source_reindex(
            source_hash,
            registry_path=PDF_REGISTRY_PATH,
            processed_dir=PROCESSED_DIR,
            root_dir=ROOT_DIR,
            data_dir=DATA_DIR,
        ),
        verb="reindex",
    )


@app.post("/api/pdfs/{source_hash}/reprocess")
def reprocess_pdf(request: Request, source_hash: str):
    _require_write_identity(request)
    _require_source_category_allowed(request, source_hash)
    try:
        job = enqueue_source_reprocess(
            source_hash,
            registry_path=PDF_REGISTRY_PATH,
            processed_dir=PROCESSED_DIR,
            staging_root=STAGING_DIR,
            root_dir=ROOT_DIR,
            data_dir=DATA_DIR,
        )
        return job.to_dict()
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/pdfs/{source_hash}/reindex")
def reindex_pdf(request: Request, source_hash: str):
    _require_write_identity(request)
    _require_source_category_allowed(request, source_hash)
    try:
        job = enqueue_source_reindex(
            source_hash,
            registry_path=PDF_REGISTRY_PATH,
            processed_dir=PROCESSED_DIR,
            root_dir=ROOT_DIR,
            data_dir=DATA_DIR,
        )
        return job.to_dict()
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/pdfs/{source_hash}/trust")
def update_pdf_trust(request: Request, source_hash: str, payload: DocumentTrustRequest):
    _require_write_identity(request)
    _require_source_category_allowed(request, source_hash)
    try:
        entry = update_document_trust(
            source_hash,
            {key: value for key, value in _model_dump(payload).items() if value is not None},
        )
        return {"trust": entry, "pdf": _pdf_row_for_hash(source_hash)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _bulk_scoped_hashes(request: Request, raw_hashes: list[Any]) -> tuple[list[str], list[dict[str, str]]]:
    """Dedupe/validate a bulk hash list and drop hashes the caller cannot touch.

    Returns ``(usable_hashes, failures)``. Fails closed for permission-set
    identities: a hash whose category is outside the allowlist lands in
    ``failures`` instead of being silently applied. Raises 400 for an empty
    list or an oversized batch so a client loop cannot wedge the server.
    """
    requested: list[str] = []
    seen: set[str] = set()
    for raw in raw_hashes:
        source_hash = str(raw or "").strip()
        if not source_hash:
            continue
        if source_hash in seen:
            continue
        seen.add(source_hash)
        requested.append(source_hash)
    if not requested:
        raise HTTPException(status_code=400, detail="At least one source hash is required.")
    if len(requested) > BULK_PDF_MAX_HASHES:
        raise HTTPException(
            status_code=400,
            detail=f"Bulk operations are capped at {BULK_PDF_MAX_HASHES} sources per request.",
        )
    allowed = _identity_allowed_categories(request)
    if allowed is None:
        return requested, []
    memberships = _category_store().memberships_for(requested)
    usable: list[str] = []
    failed: list[dict[str, str]] = []
    for source_hash in requested:
        if memberships.get(source_hash, GENERAL_CATEGORY_KEY) not in allowed:
            failed.append({"source_hash": source_hash, "error": "Category not permitted for this API key."})
            continue
        usable.append(source_hash)
    return usable, failed


@app.post("/api/pdfs/trust/bulk")
def update_pdf_trust_bulk(request: Request, payload: BulkDocumentTrustRequest):
    _require_write_identity(request)
    raw_group = str(payload.source_group or "").strip().lower()
    source_group = normalize_source_group(raw_group)
    review_status = str(payload.review_status or "").strip().lower()
    group_choices = ", ".join(sorted(group for group in TRUST_SOURCE_GROUPS if group != SOURCE_GROUP_UNGROUPED))
    if review_status and review_status not in TRUST_REVIEW_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="review_status must be one of: " + ", ".join(sorted(TRUST_REVIEW_STATUSES)),
        )
    if raw_group and source_group not in TRUST_SOURCE_GROUPS:
        raise HTTPException(status_code=400, detail=f"source_group must be one of: {group_choices}")
    if source_group == SOURCE_GROUP_UNGROUPED:
        if not review_status:
            raise HTTPException(
                status_code=400,
                detail=f"source_group must be one of: {group_choices} (or supply review_status).",
            )
        # Review-verdict-only update: no group tag to apply.
        source_group = ""

    hashes, failed = _bulk_scoped_hashes(request, payload.source_hashes)
    reviewed_by = str(payload.reviewed_by or "").strip()
    if review_status and not reviewed_by:
        raise HTTPException(
            status_code=400,
            detail="reviewed_by is required when setting review_status (record who made the decision).",
        )

    updates: dict[str, Any] = {}
    if source_group:
        updates["source_group"] = source_group
    if review_status:
        updates["review_status"] = review_status
    if reviewed_by:
        updates["reviewed_by"] = reviewed_by
    # One registry write + ONE full listing for the response rows. The old
    # per-hash loop re-serialized the whole trust registry and rebuilt the
    # whole corpus listing once per PDF, which made bulk-tagging (and every
    # concurrent /api/pdfs poll behind the trust lock) crawl at scale.
    try:
        entries = update_documents_trust({source_hash: dict(updates) for source_hash in hashes})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Enriched: the UI patches the visible rows in place from these payloads
    # (download/quality cells are response-only fields).
    rows_by_hash = _pdf_rows_by_hash(enrich=True)
    updated = []
    for source_hash in hashes:
        updated.append(
            {
                "source_hash": source_hash,
                "trust": entries.get(source_hash),
                "pdf": rows_by_hash.get(source_hash),
            }
        )
    return {"updated": updated, "failed": failed}


@app.get("/api/pdfs/trust/auto-tag")
def auto_tag_status():
    settings = _auto_tag_settings()
    with _AUTO_TAG_LOCK:
        state = dict(_AUTO_TAG_STATE)
    return {
        **state,
        "enabled": settings["enabled"],
        "model": settings["model"],
        "configured_model": settings["configured_model"],
        "min_confidence": settings["min_confidence"],
    }


@app.post("/api/pdfs/trust/auto-tag")
def auto_tag_pdfs(request: Request, payload: AutoTagRequest):
    _require_write_identity(request)
    settings = _auto_tag_settings()
    if not settings["enabled"]:
        raise HTTPException(
            status_code=409,
            detail="Auto-tagging is disabled in config ([auto_tag].enabled = false).",
        )

    allowed = _identity_allowed_categories(request)
    rows_by_hash = _pdf_rows_by_hash()
    requested = {
        str(raw_hash or "").strip()
        for raw_hash in (payload.source_hashes or [])
        if str(raw_hash or "").strip()
    }
    # Ungrouped only: auto-tagging must never overwrite a human decision
    # (manual entries carry auto_tagged = false by definition after a
    # human set them, but ungrouped is the cheap, unambiguous filter).
    # Restricted identities only ever tag inside their own categories.
    candidates = [
        row
        for row in rows_by_hash.values()
        if normalize_source_group((row.get("trust") or {}).get("source_group"))
        == SOURCE_GROUP_UNGROUPED
        and (not requested or str(row.get("hash")) in requested)
        and (allowed is None or str(row.get("category") or GENERAL_CATEGORY_KEY) in allowed)
    ]
    limit = payload.limit if payload.limit and int(payload.limit) > 0 else settings["max_items_per_run"]
    # Reported so the UI can say "tagging N of M" when this run is capped:
    # a constant-looking "200 PDFs" on a larger backlog reads as a canned
    # message rather than the per-run limit it is.
    total_ungrouped = len(candidates)
    candidates = candidates[: int(limit)]
    if not candidates:
        return {"queued": [], "status": "idle", "tagged": 0, "message": "No ungrouped PDFs to tag."}

    items = [
        {
            "hash": str(row.get("hash") or ""),
            "filename": str(row.get("filename") or ""),
            "upload_path": str(row.get("upload_path") or ""),
            "source_pdf_path": str(row.get("source_pdf_path") or ""),
        }
        for row in candidates
    ]
    if not _schedule_auto_tag(items, exclusive=True):
        raise HTTPException(status_code=409, detail="An auto-tag run is already in progress.")
    return {
        "queued": [item["hash"] for item in items],
        "status": "running",
        "model": settings["model"],
        "configured_model": settings["configured_model"],
        "total_ungrouped": total_ungrouped,
    }


def _index_content_signature(db_dir: Path | None = None) -> str:
    """Combined change signature of an index's table, manifest, and overrides.

    Single source of truth for the ETag seed shared by the /api/index*
    endpoints: rows only change when one of these three artifacts does.
    """
    resolved = Path(db_dir or DB_DIR)
    return _file_signature(
        _index_store(resolved).table_version_hint_path(),
        resolved / INDEX_MANIFEST_FILENAME,
        index_overrides_path(resolved),
    )


@app.get("/api/index")
def index_rows(
    request: Request,
    offset: int = 0,
    limit: int = 50,
    search: str = "",
    category: str = "",
):
    # Index rows only change when the LanceDB table is rewritten; key the ETag on
    # the table version-hint file so unchanged polls short-circuit to a 304.
    category_db_dir_path = _resolve_category_db_dir(category)
    _require_category_allowed(request, category)
    seed = _scoped_signature(
        _index_content_signature(category_db_dir_path),
        offset=offset,
        limit=limit,
        search=search,
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    try:
        payload = list_index_rows(offset=offset, limit=limit, search=search, db_dir=category_db_dir_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _etagged_json(request, payload, seed)


@app.get("/api/index/summaries")
def index_summary_rows(
    request: Request,
    offset: int = 0,
    limit: int = 20,
    search: str = "",
    category: str = "",
):
    category_dir = _resolve_category_db_dir(category)
    _require_category_allowed(request, category)
    seed = _scoped_signature(
        _index_content_signature(category_dir),
        offset=offset,
        limit=limit,
        search=search,
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    try:
        payload = list_index_summary_rows(offset=offset, limit=limit, search=search, db_dir=category_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _etagged_json(request, payload, seed)


@app.get("/api/index/children")
def index_child_rows(
    request: Request,
    parent_id: str,
    offset: int = 0,
    limit: int = INDEX_CHILD_DEFAULT_LIMIT,
    search: str = "",
    category: str = "",
):
    category_dir = _resolve_category_db_dir(category)
    _require_category_allowed(request, category)
    seed = _scoped_signature(
        _index_content_signature(category_dir),
        parent_id=parent_id,
        offset=offset,
        limit=limit,
        search=search,
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    try:
        payload = list_index_child_rows(
            parent_id=parent_id,
            offset=offset,
            limit=limit,
            search=search,
            db_dir=category_dir,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Record not found: {exc}") from exc
    return _etagged_json(request, payload, seed)


@app.get("/api/index/stream")
def index_rows_stream(
    request: Request,
    batch_size: int = INDEX_STREAM_DEFAULT_BATCH_SIZE,
    search: str = "",
    category: str = "",
):
    category_dir = _resolve_category_db_dir(category)
    _require_category_allowed(request, category)
    try:
        events = iter_index_row_events(batch_size=batch_size, search=search, db_dir=category_dir)
        first_event = next(events)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except StopIteration:
        first_event = {
            "type": "done",
            "received": 0,
            "total": 0,
            "embedding_model": CONFIGURED_EMBEDDING_MODEL,
            "embedding_dim": DEFAULT_EMBEDDING_DIM,
        }

    def generate():
        def encode_event(event: dict[str, Any]) -> str:
            return json.dumps(event, ensure_ascii=False) + "\n"

        yield encode_event(first_event)
        try:
            for event in events:
                yield encode_event(event)
        except Exception as exc:
            yield encode_event({"type": "error", "message": str(exc)})

    return StreamingResponse(generate(), media_type="application/x-ndjson; charset=utf-8")


@app.post("/api/index/update")
def update_index(request: Request, payload: IndexUpdateRequest):
    _require_write_identity(request)
    _ensure_index_mutation_allowed()
    _require_category_allowed(request, payload.category)
    try:
        row = update_index_record(
            record_id=payload.record_id,
            content=payload.content,
            embedding_model=_safe_client_model(payload.embedding_model, fallback=CONFIGURED_EMBEDDING_MODEL),
            embedding_batch_size=payload.embedding_batch_size,
            embedding_timeout=payload.embedding_timeout,
            db_dir=_resolve_category_db_dir(payload.category),
        )
        return {"row": row}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Record not found: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/index/delete")
def delete_index(request: Request, payload: IndexDeleteRequest):
    _require_write_identity(request)
    _ensure_index_mutation_allowed()
    _require_category_allowed(request, payload.category)
    try:
        return delete_index_records(
            record_ids=payload.record_ids,
            db_dir=_resolve_category_db_dir(payload.category),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Record not found: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/index/vector-search")
def vector_search_index(request: Request, payload: IndexVectorSearchRequest):
    _require_category_allowed(request, payload.category)
    try:
        return vector_search_index_rows(
            query=payload.query,
            relevance_floor=payload.relevance_floor,
            embedding_model=payload.embedding_model,
            embedding_batch_size=payload.embedding_batch_size,
            embedding_timeout=payload.embedding_timeout,
            db_dir=_resolve_category_db_dir(payload.category),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


MAX_CHAT_HISTORY_TURNS = 12


def _sanitize_chat_history(history: list[Any]) -> list[dict[str, str]]:
    """Normalize client-sent history: recent turns only, bounded size."""
    turns = []
    for turn in list(history or [])[-MAX_CHAT_HISTORY_TURNS:]:
        role = str(getattr(turn, "role", "") or "")
        content = str(getattr(turn, "content", "") or "").strip()
        if role in {"user", "assistant"} and content:
            turns.append({"role": role, "content": content[:4000]})
    return turns


@app.get("/api/index/document_records")
def index_document_records(request: Request, source_hash: str, offset: int = 0, limit: int = 50, search: str = ""):
    """One document's index records for document-first Review browsing.

    Ordered summary-first, then by chunk order, so expanding a document reads
    top-to-bottom regardless of physical row order.
    """
    source_hash = str(source_hash or "").strip()
    if not source_hash:
        raise HTTPException(status_code=400, detail="source_hash is required.")
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    category_param = request.query_params.get("category") or ""
    db_dir = _resolve_category_db_dir(category_param)
    _require_category_allowed(request, category_param)
    # Same change signature as the sibling /api/index* endpoints: a document's
    # records only change when the category index's table/manifest/overrides
    # do, so the Review expansion poll can short-circuit with a 304.
    seed = _scoped_signature(
        _index_content_signature(db_dir),
        source_hash=source_hash,
        offset=offset,
        limit=limit,
        search=search,
    )
    if not_modified := _not_modified_or_etag(request, seed):
        return not_modified
    store = _index_store(db_dir=db_dir)
    if not store.exists():
        raise HTTPException(status_code=404, detail="Index does not exist.")
    rows = store.records_by_source_hash([source_hash])
    rows.sort(key=_index_sort_key)
    query = search.strip().lower()
    if query:
        rows = [
            row
            for row in rows
            if query in str(row.get("content") or "").lower()
            or query in str(row.get("title") or "").lower()
            or query in str(row.get("section_path") or "").lower()
        ]
    total = len(rows)
    page = rows[offset : offset + limit]
    payload = {
        "source_hash": source_hash,
        "offset": offset,
        "limit": limit,
        "total": total,
        "rows": page,
    }
    return _etagged_json(request, payload, seed)


@app.post("/api/chat/stream")
def chat_stream(request: Request, payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    history = _sanitize_chat_history(payload.history)

    # Resolve the category selection at request time so an unknown key is a
    # clean 400 instead of a mid-stream error event. The selection is scoped
    # to the caller's permission set (explicit out-of-scope keys are a 403).
    selected_categories = _resolve_chat_categories(payload.categories, request)
    category_dirs = [str(entry.get("db_dir") or "") for entry in selected_categories]
    category_labels = [str(entry.get("label") or entry.get("key") or "") for entry in selected_categories]
    category_weights = {
        str(value): float(entry.get("weight") or 1.0)
        for entry in selected_categories
        for value in (entry.get("key"), entry.get("label"))
        if value
    }
    category_dirs = [d for d in category_dirs if d] or [str(DB_DIR)]
    category_labels = (category_labels[: len(category_dirs)] or [GENERAL_CATEGORY_KEY] * len(category_dirs))

    def generate():
        # Counted here (not in the handler) so the query drain-guard pairs
        # strictly with the generator's finally: if the client disconnects
        # before the generator ever starts, begin/finish both simply never
        # run, instead of begin running and finish never running (which used
        # to wedge index-mutating jobs until the watchdog timeout).
        job_queue.begin_query()

        def encode_event(event: dict[str, Any]) -> str:
            payload = dict(event)
            payload["type"] = str(payload.get("type") or "answer")
            return json.dumps(payload, ensure_ascii=False) + "\n"

        try:
            from src.query import QueryEngine

            # Category selection ("split databases"): a single category keeps
            # the historical single-store engine; several wrap in a
            # score-merged MultiVectorStore.
            engine = QueryEngine(
                working_dir=str(category_dirs[0]),
                working_dirs=category_dirs if len(category_dirs) > 1 else None,
                category_labels=category_labels,
                category_weights=category_weights,
                asset_dir=str(ASSET_DIR),
                trust_path=str(DOCUMENT_TRUST_PATH),
                model=_safe_client_model(payload.llm_model, fallback=CHAT_CONFIG["llm_model"]),
                embedding_model=_safe_client_model(payload.embedding_model, fallback=CONFIGURED_EMBEDDING_MODEL),
                embedding_batch_size=payload.embedding_batch_size,
                embedding_timeout=payload.embedding_timeout,
                llm_num_predict=payload.llm_num_predict,
                llm_timeout=payload.llm_timeout,
                temperature=payload.temperature,
                sampler_top_k=payload.max_k,
                context_window=payload.context_window,
                retrieval_candidate_k=payload.retrieval_candidate_k,
                retrieval_min_score=payload.retrieval_min_score,
                retrieval_relative_cutoff=payload.retrieval_relative_cutoff,
                retrieval_rrf_k=payload.retrieval_rrf_k,
                context_token_fraction=payload.context_token_fraction,
                web_search_enabled=payload.web_search_enabled,
                web_search_timeout=payload.web_search_timeout,
                web_search_max_results=payload.web_search_max_results,
                ollama_health_check_interval=payload.ollama_health_check_interval,
                ollama_max_lost_health_checks=payload.ollama_max_lost_health_checks,
                system_prompt=payload.system_prompt,
                planner_model=_safe_client_model(payload.planner_model, fallback=CHAT_CONFIG["planner_model"]),
                planner_enabled=payload.planner_enabled,
                planner_max_queries=payload.planner_max_queries,
                progress_enabled=False,
            )
            if hasattr(engine, "ask_stream_events"):
                for event in engine.ask_stream_events(question, history=history):
                    if event.get("text") or event.get("sources") or event.get("result") or event.get("content"):
                        yield encode_event(event)
            else:
                for chunk in engine.ask_stream(question):
                    if chunk:
                        yield encode_event({"type": "answer", "text": chunk})
        except Exception as exc:
            yield encode_event({"type": "error", "text": str(exc)})
        finally:
            job_queue.finish_query()

    return StreamingResponse(generate(), media_type="application/x-ndjson; charset=utf-8")


# -- Engineer usability: follow-up suggestions + answer feedback --------------
#
# Two small endpoints that keep engineers iterating on a design question:
#   * /api/chat/followups turns a finished Q/A into 3 clickable follow-up
#     questions (one cheap non-streaming LLM call, grounded in the answer).
#   * /api/feedback records per-answer 👍/👎 ratings (plus an optional note)
#     to data/feedback.jsonl so the team can see which answers held up.

FOLLOWUP_SUGGESTION_COUNT = 3
FOLLOWUP_MAX_ANSWER_CHARS = 6000
FOLLOWUP_MAX_TITLE_CHARS = 120

_feedback_write_lock = threading.Lock()


class FollowupRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=40_000)
    history: list[ChatTurn] = Field(default_factory=list)
    source_titles: list[str] = Field(default_factory=list, max_length=12)
    llm_model: str = DEFAULT_LLM_MODEL


class FeedbackRequest(BaseModel):
    rating: str = Field(pattern="^(up|down)$")
    question: str = Field(min_length=1, max_length=4000)
    answer_excerpt: str = Field(default="", max_length=8000)
    note: str = Field(default="", max_length=2000)
    chat_id: str = Field(default="", max_length=64)
    message_id: str = Field(default="", max_length=64)
    sources_count: int = Field(default=0, ge=0, le=10_000)
    llm_model: str = Field(default="", max_length=120)


def _parse_followup_suggestions(raw: Any) -> list[str]:
    """Extract up to N clean question strings from a model reply.

    The model is asked for a JSON array; fenced or prose-wrapped arrays are
    recovered with a bracket scan, and a numbered/bulleted line scan is the
    fallback. Every suggestion is whitespace-normalised, length-bounded, and
    de-duplicated (case-insensitive).
    """
    text = str(raw or "").strip()
    if not text:
        return []
    candidates: list[str] = []
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                candidates = [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
    if not candidates:
        for line in text.splitlines():
            marker = re.match(r"\s*(?:\d+[.)]|[-*•])\s+", line or "")
            stripped = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line or "").strip().strip('"').strip()
            if not stripped:
                continue
            # A bare prose reply (a preamble like "Here are three ideas:")
            # is not suggestions; require a list marker or a question mark.
            if not (marker or stripped.endswith("?")):
                continue
            candidates.append(stripped)
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        suggestion = re.sub(r"\s+", " ", str(item)).strip()
        if len(suggestion) < 8 or len(suggestion) > 200:
            continue
        key = suggestion.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(suggestion)
        if len(cleaned) == FOLLOWUP_SUGGESTION_COUNT:
            break
    return cleaned


def _generate_followup_suggestions(
    *,
    question: str,
    answer: str,
    history: list[dict[str, str]],
    source_titles: list[str],
    model: str,
) -> list[str]:
    from src.local_rag import _llm_chat, _ollama_response_content

    lines: list[str] = []
    if history:
        lines.append("Recent conversation:")
        for turn in history[-4:]:
            speaker = "Engineer" if turn["role"] == "user" else "Assistant"
            lines.append(f"{speaker}: {turn['content'][:500]}")
        lines.append("")
    lines.append(f"Question the engineer asked: {question}")
    lines.append("")
    lines.append("Answer that was given:")
    lines.append(answer[:FOLLOWUP_MAX_ANSWER_CHARS])
    if source_titles:
        lines.append("")
        lines.append("Cited sources: " + "; ".join(source_titles))
    lines.extend(
        [
            "",
            f"Suggest exactly {FOLLOWUP_SUGGESTION_COUNT} follow-up questions this engineer would most likely ask next.",
            "Each suggestion must be one self-contained sentence under 25 words that digs deeper into the design",
            "topic — concrete numbers, trade-offs, rules constraints, failure modes, or how to apply the finding.",
            'Respond with ONLY a JSON array of strings, e.g. ["...", "...", "..."].',
        ]
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You generate concise follow-up questions for a design engineer working with a local technical "
                "document library. Ground every suggestion in the question, the answer, and the cited sources; "
                "never invent facts."
            ),
        },
        {"role": "user", "content": "\n".join(lines)},
    ]
    response = _llm_chat(
        model=model,
        messages=messages,
        options={"temperature": 0.5, "num_predict": 400},
        stream=False,
        timeout=CHAT_CONFIG["llm_timeout"],
    )
    return _parse_followup_suggestions(_ollama_response_content(response))


@app.post("/api/chat/followups")
def chat_followups(payload: FollowupRequest):
    question = payload.question.strip()
    answer = payload.answer.strip()
    if not question or not answer:
        raise HTTPException(status_code=400, detail="Question and answer are required.")
    history = _sanitize_chat_history(payload.history)
    titles: list[str] = []
    for raw_title in payload.source_titles:
        title = str(raw_title or "").strip()[:FOLLOWUP_MAX_TITLE_CHARS]
        if title and title not in titles:
            titles.append(title)
        if len(titles) == 8:
            break
    model = _safe_client_model(payload.llm_model, fallback=CHAT_CONFIG["llm_model"])
    # Count the LLM call as a query so the index-job drain watchdog sees it,
    # exactly like /api/chat/stream.
    job_queue.begin_query()
    try:
        suggestions = _generate_followup_suggestions(
            question=question,
            answer=answer,
            history=history,
            source_titles=titles,
            model=model,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Follow-up suggestions unavailable: {exc}"
        ) from exc
    finally:
        job_queue.finish_query()
    return {"suggestions": suggestions}


def _read_feedback_records() -> list[dict[str, Any]]:
    if not FEEDBACK_LOG_PATH.exists():
        return []
    records: list[dict[str, Any]] = []
    with FEEDBACK_LOG_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


@app.post("/api/feedback")
def submit_answer_feedback(request: Request, payload: FeedbackRequest):
    identity = getattr(request.state, "api_identity", None)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rating": payload.rating,
        "question": payload.question.strip()[:4000],
        "answer_excerpt": payload.answer_excerpt.strip()[:8000],
        "note": payload.note.strip()[:2000],
        "chat_id": str(payload.chat_id or "").strip()[:64],
        "message_id": str(payload.message_id or "").strip()[:64],
        "sources_count": int(payload.sources_count or 0),
        "llm_model": str(payload.llm_model or "").strip()[:120] or str(CHAT_CONFIG["llm_model"]),
        "identity": str(getattr(identity, "label", "") or "") or (
            "local" if getattr(identity, "is_local", False) else ""
        ),
    }
    FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _feedback_write_lock:
        with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line)
    return {"ok": True, "record": record}


@app.get("/api/feedback")
def list_answer_feedback(offset: int = 0, limit: int = 50):
    records = _read_feedback_records()
    total = len(records)
    ups = sum(1 for record in records if record.get("rating") == "up")
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    newest_first = list(reversed(records))
    return {
        "total": total,
        "up": ups,
        "down": total - ups,
        "offset": offset,
        "limit": limit,
        "records": newest_first[offset : offset + limit],
    }


def _install_access_log_token_redaction() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(existing, _TokenRedactingLogFilter) for existing in access_logger.filters):
        access_logger.addFilter(_TokenRedactingLogFilter())


def _uvicorn_log_config() -> dict[str, Any]:
    """Uvicorn logging config that routes uvicorn's records into the system log.

    Uvicorn's default log config installs its own console handlers on its
    loggers, which keeps its startup/error/access records out of the system
    log file and out of the shared timestamped format. Emptying the handlers
    and setting propagate=True sends those records through the root logger
    (system file + console via setup_system_logging); the token-redaction
    filter on ``uvicorn.access`` applies to the records before propagation,
    so ``?token=`` secrets still never reach disk.
    """
    import copy

    try:
        import uvicorn.config
    except ImportError:
        # ``uvicorn`` resolved to a stub without a ``config`` submodule (the
        # run_server regression test fakes the module). Returning None makes
        # uvicorn.run skip logging configuration entirely -- harmless under
        # the fake, and unreachable with the real package.
        return None

    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    config["disable_existing_loggers"] = False
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        entry = config["loggers"].get(name)
        if entry is not None:
            entry["handlers"] = []
            entry["propagate"] = True
    return config


def run_server() -> None:
    import uvicorn

    _install_access_log_token_redaction()
    # Request body size is capped by the _enforce_request_body_limit middleware
    # (see above); uvicorn has no equivalent option.
    uvicorn.run(
        "src.web_app:app",
        host=str(SERVER_CONFIG["host"]),
        port=int(SERVER_CONFIG["port"]),
        log_config=_uvicorn_log_config(),
    )


if __name__ == "__main__":
    run_server()
