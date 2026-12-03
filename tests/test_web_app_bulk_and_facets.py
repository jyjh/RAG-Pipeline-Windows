"""Endpoint tests for the Review/Library usability backend work.

Covers the server-side bulk operations (delete / reprocess / reindex /
review-status trust), the /api/pdfs facet counts + quality filter, the
created/chunks sort keys, document_records search + ETag, and the explicit
reliability weight for rejected sources.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import src.local_rag as local_rag
import src.web_app as web_app
from conftest import _rmtree_with_retry
from src.pdf_registry import _store as registry_store
from src.pdf_registry import _write_documents as registry_write_documents
from src.pdf_registry import write_source_entry
from src.reliability import normalize_review_status, review_status_weight


@pytest.fixture
def workspace_tmp():
    path = Path.cwd() / f".tmp_test_web_app_bulk_{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        _rmtree_with_retry(path)


@pytest.fixture
def lancedb_tmp():
    path = Path(tempfile.gettempdir()) / f"rag_test_web_app_bulk_{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        _rmtree_with_retry(path)


def _write_registry_entries(registry_path: Path, entries: dict[str, dict]) -> None:
    """Seed the SQLite-backed registry with fully controlled entries."""
    with registry_store(registry_path) as conn:
        registry_write_documents(conn, f"reg:{registry_path}", entries)


def _registry_entry(
    hash_value: str,
    filename: str,
    *,
    status: str,
    created_at: str,
    markdown_path: str = "",
) -> dict:
    return {
        "hash": hash_value,
        "filename": filename,
        "status": status,
        "job_id": "seed-job",
        "staging_path": "",
        "upload_path": "",
        "processed_markdown_path": markdown_path,
        "created_at": created_at,
        "updated_at": created_at,
        "last_interrupted_at": "",
        "last_interrupted_job_id": "",
        "last_error": "",
    }


def _mount_workspace(monkeypatch, workspace_tmp):
    """Point the module globals the pdf endpoints read at a scratch workspace."""
    processed_dir = workspace_tmp / "processed"
    processed_dir.mkdir(exist_ok=True)
    registry_path = workspace_tmp / "registry.json"
    monkeypatch.setattr(web_app, "PDF_REGISTRY_PATH", registry_path)
    monkeypatch.setattr(web_app, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(web_app, "DOCUMENT_TRUST_PATH", workspace_tmp / "trust.json")
    monkeypatch.setattr(web_app, "DB_DIR", workspace_tmp / "db")
    return registry_path, processed_dir


# ---------------------------------------------------------------------------
# Bulk endpoints
# ---------------------------------------------------------------------------


def test_bulk_delete_removes_sources_and_reports_failures(monkeypatch, workspace_tmp):
    registry_path, _ = _mount_workspace(monkeypatch, workspace_tmp)
    web_app.PdfRegistry(registry_path).register_queued(
        job_id="job",
        files=[
            {"filename": "a.pdf", "hash": "hash-a", "staging_path": ""},
            {"filename": "b.pdf", "hash": "hash-b", "staging_path": ""},
        ],
    )

    response = TestClient(web_app.app).post(
        "/api/pdfs/delete-bulk",
        json={"source_hashes": ["hash-a", "hash-missing"]},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["deleted"] == ["hash-a"]
    assert len(payload["failed"]) == 1
    assert payload["failed"][0]["source_hash"] == "hash-missing"
    remaining = web_app.PdfRegistry(registry_path).load()["pdfs"]
    assert "hash-a" not in remaining
    assert "hash-b" in remaining


def test_bulk_delete_rejects_oversized_batch():
    hashes = [f"hash-{index}" for index in range(web_app.BULK_PDF_MAX_HASHES + 1)]
    response = TestClient(web_app.app).post("/api/pdfs/delete-bulk", json={"source_hashes": hashes})

    assert response.status_code == 400
    assert "capped at" in response.json()["detail"]


@pytest.mark.parametrize(
    ("route", "enqueue_name"),
    [
        ("/api/pdfs/reprocess-bulk", "enqueue_source_reprocess"),
        ("/api/pdfs/reindex-bulk", "enqueue_source_reindex"),
    ],
)
def test_bulk_job_endpoints_queue_per_source(monkeypatch, workspace_tmp, route, enqueue_name):
    _mount_workspace(monkeypatch, workspace_tmp)
    seen: list[str] = []

    def fake_enqueue(source_hash, **kwargs):
        if source_hash == "hash-missing":
            raise FileNotFoundError(f"PDF not found for source hash: {source_hash}")
        seen.append(source_hash)
        return SimpleNamespace(id=f"job-{len(seen)}")

    monkeypatch.setattr(web_app, enqueue_name, fake_enqueue)

    response = TestClient(web_app.app).post(
        route,
        json={"source_hashes": ["hash-a", "hash-missing", "hash-b"]},
    )

    assert response.status_code == 200
    payload = response.json()
    assert [item["source_hash"] for item in payload["queued"]] == ["hash-a", "hash-b"]
    assert [item["job_id"] for item in payload["queued"]] == ["job-1", "job-2"]
    assert payload["failed"] == [{"source_hash": "hash-missing", "error": "PDF not found for source hash: hash-missing"}]
    assert seen == ["hash-a", "hash-b"]


def test_bulk_job_endpoints_reject_empty_batch():
    response = TestClient(web_app.app).post("/api/pdfs/reindex-bulk", json={"source_hashes": ["", "  "]})

    assert response.status_code == 400
    assert "At least one source hash" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Bulk trust: review_status support
# ---------------------------------------------------------------------------


def test_bulk_trust_review_status_updates_entries(monkeypatch, workspace_tmp):
    registry_path, _ = _mount_workspace(monkeypatch, workspace_tmp)
    web_app.PdfRegistry(registry_path).register_queued(
        job_id="job",
        files=[
            {"filename": "a.pdf", "hash": "hash-a", "staging_path": ""},
            {"filename": "b.pdf", "hash": "hash-b", "staging_path": ""},
        ],
    )
    client = TestClient(web_app.app)

    missing_reviewer = client.post(
        "/api/pdfs/trust/bulk",
        json={"source_hashes": ["hash-a"], "review_status": "approved"},
    )
    response = client.post(
        "/api/pdfs/trust/bulk",
        json={"source_hashes": ["hash-a", "hash-b"], "review_status": "approved", "reviewed_by": "Amy"},
    )

    assert missing_reviewer.status_code == 400
    assert "reviewed_by is required" in missing_reviewer.json()["detail"]
    assert response.status_code == 200
    updated = {item["source_hash"]: item["trust"] for item in response.json()["updated"]}
    assert set(updated) == {"hash-a", "hash-b"}
    assert all(entry["review_status"] == "approved" for entry in updated.values())
    assert all(entry["reviewed_by"] == "Amy" for entry in updated.values())
    assert all(entry["reviewed_at"] for entry in updated.values())


def test_bulk_trust_rejects_invalid_review_status(monkeypatch, workspace_tmp):
    _mount_workspace(monkeypatch, workspace_tmp)

    response = TestClient(web_app.app).post(
        "/api/pdfs/trust/bulk",
        json={"source_hashes": ["hash-a"], "review_status": "bogus", "reviewed_by": "Amy"},
    )

    assert response.status_code == 400
    assert "review_status must be one of" in response.json()["detail"]


def test_bulk_trust_requires_group_or_status(monkeypatch, workspace_tmp):
    _mount_workspace(monkeypatch, workspace_tmp)

    response = TestClient(web_app.app).post(
        "/api/pdfs/trust/bulk",
        json={"source_hashes": ["hash-a"]},
    )

    assert response.status_code == 400
    assert "source_group must be one of" in response.json()["detail"]


# ---------------------------------------------------------------------------
# /api/pdfs facets + quality filter + sort keys
# ---------------------------------------------------------------------------


def _seed_quality_workspace(monkeypatch, workspace_tmp):
    """One 'ready' indexed document and one 'not_ready' queued document."""
    registry_path, processed_dir = _mount_workspace(monkeypatch, workspace_tmp)
    good_markdown = processed_dir / "good.md"
    good_markdown.write_text("# Good\n\n" + ("alpha context " * 80), encoding="utf-8")
    write_source_entry(
        processed_dir=processed_dir,
        markdown_path=good_markdown,
        source_hash="hash-good",
        source_pdf_name="good.pdf",
        source_pdf_path=web_app.DATA_DIR / "good.pdf",
    )
    local_rag.write_index_manifest(
        workspace_tmp / "db",
        [
            {
                "id": "chunk-good-1",
                "node_type": "chunk",
                "content": "alpha context",
                "source_hash": "hash-good",
                "source_pdf_name": "good.pdf",
                "source_pdf_path": str(web_app.DATA_DIR / "good.pdf"),
                "page_start": 1,
                "page_end": 1,
            },
            {
                "id": "chunk-good-2",
                "node_type": "chunk",
                "content": "beta context",
                "source_hash": "hash-good",
                "source_pdf_name": "good.pdf",
                "source_pdf_path": str(web_app.DATA_DIR / "good.pdf"),
                "page_start": 2,
                "page_end": 2,
            },
        ],
        embedding_model="fake-embed",
        embedding_dim=3,
    )
    _write_registry_entries(
        registry_path,
        {
            "hash-good": _registry_entry(
                "hash-good",
                "good.pdf",
                status="indexed",
                created_at="2026-01-01T00:00:00Z",
                markdown_path=str(good_markdown),
            ),
            "hash-bad": _registry_entry("hash-bad", "bad.pdf", status="queued", created_at="2026-02-01T00:00:00Z"),
        },
    )
    # "ready" requires an approved review: an unreviewed source always rates
    # at least the "review" label (unreviewed_source warning).
    web_app.update_document_trust("hash-good", {"review_status": "approved"})


def test_pdf_facets_and_quality_filter(monkeypatch, workspace_tmp):
    _seed_quality_workspace(monkeypatch, workspace_tmp)
    client = TestClient(web_app.app)

    plain = client.get("/api/pdfs")
    faceted = client.get("/api/pdfs", params={"facets": "1"})
    not_ready = client.get("/api/pdfs", params={"quality": "not_ready"})
    ready = client.get("/api/pdfs", params={"quality": "ready"})

    assert plain.status_code == 200
    assert "facets" not in plain.json()
    assert faceted.status_code == 200
    facets = faceted.json()["facets"]
    assert facets["status"] == {"indexed": 1, "queued": 1}
    assert facets["quality"] == {"ready": 1, "not_ready": 1}
    assert facets["source_group"] == {"ungrouped": 2}
    assert facets["trust_status"] == {"approved": 1, "unreviewed": 1}
    assert facets["category"] == {"general": 2}
    assert [row["hash"] for row in not_ready.json()["pdfs"]] == ["hash-bad"]
    assert [row["hash"] for row in ready.json()["pdfs"]] == ["hash-good"]


def test_pdf_facets_respect_permission_scope(monkeypatch, workspace_tmp):
    """A restricted identity's facet counts never include other categories."""
    _seed_quality_workspace(monkeypatch, workspace_tmp)
    # The category store anchors at the module DATA_DIR, which the mount
    # helper does not redirect — point it at a scratch dir so memberships
    # never touch the developer's real category registry.
    data_dir = workspace_tmp / "data"
    data_dir.mkdir()
    monkeypatch.setattr(web_app, "DATA_DIR", data_dir)
    # Move the queued document into a custom category.
    store = web_app._category_store()
    store.create_category("design", "Design Docs")
    store.set_memberships(["hash-bad"], "design")

    all_rows = web_app.list_pdf_documents(facets=True)
    scoped = web_app.list_pdf_documents(facets=True, allowed_categories={"general"})

    assert all_rows["facets"]["category"] == {"general": 1, "design": 1}
    assert scoped["facets"]["category"] == {"general": 1}
    assert scoped["facets"]["quality"] == {"ready": 1}
    assert scoped["total"] == 1


def test_pdf_facets_refresh_after_trust_change(monkeypatch, workspace_tmp):
    """The quality-label cache must invalidate when the trust registry moves."""
    registry_path, processed_dir = _mount_workspace(monkeypatch, workspace_tmp)
    markdown_path = processed_dir / "fresh.md"
    markdown_path.write_text("# Fresh\n\n" + ("alpha context " * 80), encoding="utf-8")
    write_source_entry(
        processed_dir=processed_dir,
        markdown_path=markdown_path,
        source_hash="hash-fresh",
        source_pdf_name="fresh.pdf",
        source_pdf_path=web_app.DATA_DIR / "fresh.pdf",
    )
    local_rag.write_index_manifest(
        workspace_tmp / "db",
        [
            {
                "id": f"chunk-fresh-{index}",
                "node_type": "chunk",
                "content": "alpha context",
                "source_hash": "hash-fresh",
                "source_pdf_name": "fresh.pdf",
                "source_pdf_path": str(web_app.DATA_DIR / "fresh.pdf"),
                "page_start": index + 1,
                "page_end": index + 1,
            }
            for index in range(2)
        ],
        embedding_model="fake-embed",
        embedding_dim=3,
    )
    _write_registry_entries(
        registry_path,
        {
            "hash-fresh": _registry_entry(
                "hash-fresh",
                "fresh.pdf",
                status="indexed",
                created_at="2026-02-01T00:00:00Z",
                markdown_path=str(markdown_path),
            ),
        },
    )
    client = TestClient(web_app.app)

    before = client.get("/api/pdfs", params={"facets": "1"}).json()["facets"]
    approved = client.post(
        "/api/pdfs/hash-fresh/trust",
        json={"review_status": "approved"},
    )
    after = client.get("/api/pdfs", params={"facets": "1"}).json()["facets"]

    assert approved.status_code == 200
    # A healthy but unreviewed source rates "review"; approving it promotes
    # the label to "ready", which proves the cached labels were recomputed
    # after the trust write instead of served stale.
    assert before["quality"] == {"review": 1}
    assert after["quality"] == {"ready": 1}
    assert after["trust_status"] == {"approved": 1}


def test_pdf_sort_by_created(monkeypatch, workspace_tmp):
    registry_path, _ = _mount_workspace(monkeypatch, workspace_tmp)
    _write_registry_entries(
        registry_path,
        {
            "hash-old": _registry_entry("hash-old", "old.pdf", status="queued", created_at="2026-01-01T00:00:00Z"),
            "hash-new": _registry_entry("hash-new", "new.pdf", status="queued", created_at="2026-02-01T00:00:00Z"),
        },
    )
    client = TestClient(web_app.app)

    ascending = client.get("/api/pdfs", params={"sort": "created"})
    descending = client.get("/api/pdfs", params={"sort": "-created"})

    assert [row["hash"] for row in ascending.json()["pdfs"]] == ["hash-old", "hash-new"]
    assert [row["hash"] for row in descending.json()["pdfs"]] == ["hash-new", "hash-old"]
    assert all(row["created_at"] for row in ascending.json()["pdfs"])


# ---------------------------------------------------------------------------
# document_records: search + ETag
# ---------------------------------------------------------------------------


def _write_document_records(db_dir: Path):
    from src.vector_store import LanceDBVectorStore

    records = []
    for index in range(5):
        records.append(
            {
                "id": f"doc:{index}",
                "doc_id": "doc",
                "parent_id": "",
                "node_type": "chunk",
                "file_path": "doc.pdf",
                "chunk_index": index,
                "content": f"chunk number {index}",
                "title": "Doc",
                "section_path": "Doc",
                "page_start": 1,
                "page_end": 1,
                "summary": "summary",
                "tags": [],
                "source_hash": "hash-doc",
                "vector": [1.0, 0.0, 0.0],
            }
        )
    LanceDBVectorStore(db_dir).write_records(records, embedding_model="fake-embed", embedding_dim=3)


def test_document_records_search_filters_server_side(monkeypatch, lancedb_tmp):
    db_dir = lancedb_tmp / "db"
    _write_document_records(db_dir)
    monkeypatch.setattr(web_app, "DB_DIR", db_dir)

    response = TestClient(web_app.app).get(
        "/api/index/document_records",
        params={"source_hash": "hash-doc", "search": "number 3"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 1
    assert payload["rows"][0]["content"] == "chunk number 3"


def test_document_records_supports_conditional_etag(monkeypatch, lancedb_tmp):
    db_dir = lancedb_tmp / "db"
    _write_document_records(db_dir)
    monkeypatch.setattr(web_app, "DB_DIR", db_dir)
    client = TestClient(web_app.app)

    first = client.get("/api/index/document_records", params={"source_hash": "hash-doc"})
    second = client.get(
        "/api/index/document_records",
        params={"source_hash": "hash-doc"},
        headers={"If-None-Match": first.headers["etag"]},
    )
    searched = client.get(
        "/api/index/document_records",
        params={"source_hash": "hash-doc", "search": "number 1"},
        headers={"If-None-Match": first.headers["etag"]},
    )

    assert first.status_code == 200
    assert second.status_code == 304
    # A different query is a different resource: the cached ETag must not 304.
    assert searched.status_code == 200


# ---------------------------------------------------------------------------
# Reliability: rejected sources get an explicit low weight
# ---------------------------------------------------------------------------


def test_rejected_review_status_ranks_below_stale():
    assert normalize_review_status("rejected") == "rejected"
    assert review_status_weight("rejected") < review_status_weight("stale")
    assert review_status_weight("stale") < review_status_weight("unreviewed")


# ---------------------------------------------------------------------------
# Regression: per-category manifests must not crash the PDF listing
# ---------------------------------------------------------------------------


def test_pdf_listing_survives_category_directories(monkeypatch, workspace_tmp):
    """_quality_label_cache_key collects per-category manifest signatures as
    strings; with any categories/<key>/ directory present the listing used to
    feed those strings back into _file_signature and 500 on str.stat()."""
    _seed_quality_workspace(monkeypatch, workspace_tmp)
    category_dir = web_app.DB_DIR / "categories" / "design-docs"
    category_dir.mkdir(parents=True)

    response = TestClient(web_app.app).get("/api/pdfs", params={"facets": "1"})

    assert response.status_code == 200
    payload = response.json()
    assert sorted(pdf["hash"] for pdf in payload["pdfs"]) == ["hash-bad", "hash-good"]
    assert payload["facets"]["status"] == {"indexed": 1, "queued": 1}
