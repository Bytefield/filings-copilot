import json
from pathlib import Path
import pytest
from qdrant_client import QdrantClient
from src import retrieval

@pytest.fixture
def store(monkeypatch):
    db=QdrantClient(":memory:")
    monkeypatch.setattr(retrieval,"vector_store",lambda:db)
    yield db
    db.close()

def vectors(texts):
    return [[1.0,0.0,0.0] for _ in texts]

def test_manifest_access_control_and_path(store):
    with pytest.raises(ValueError):
        retrieval.ingest("riverside-partners-saved-notes","northgate-capital","data/tenants/riverside-partners/saved-notes.md",embed=vectors)
    with pytest.raises(ValueError):
        retrieval.ingest("netbay-10q-q3-2026","northgate-capital","../../.env",embed=vectors)

def test_tenant_filter_runs_before_search(store):
    retrieval.ingest("riverside-partners-saved-notes","riverside-partners","data/tenants/riverside-partners/saved-notes.md",embed=vectors)
    retrieval.ingest("northgate-capital-saved-notes","northgate-capital","data/tenants/northgate-capital/saved-notes.md",embed=vectors)
    found=retrieval.retrieve("What is our thesis?","northgate-capital",mode="dense",embed=vectors)
    assert found and all(x["tenant_id"] == "northgate-capital" for x in found)
    assert retrieval.retrieve("What is Riverside Partners' position?","northgate-capital",embed=vectors)==[]

def test_chunk_pages_and_supersession(store):
    retrieval.ingest("netbay-10k-2025","northgate-capital","data/filings/netbay-10k-2025.md",embed=vectors)
    docs,_=store.scroll(retrieval.COLLECTION,limit=100,with_payload=True)
    old=next(x.payload for x in docs if x.payload["id"]=="netbay-10k-2025:p42:hosting-services")
    assert old["superseded_by"]=="netbay-10q-q3-2026:p47:hosting-services"
    current=retrieval.retrieve("Hosting Services revenue", "northgate-capital",mode="keyword")
    assert all(not x["superseded_by"] for x in current)
    old_period=retrieval.retrieve("Hosting Services revenue in fiscal 2025", "northgate-capital",mode="keyword",k=20)
    assert any(x["id"]==old["id"] for x in old_period)

def test_duplicate_ingestion_is_idempotent(store):
    args=("netbay-10q-q3-2026","northgate-capital","data/filings/netbay-10q-q3-2026.md")
    count=retrieval.ingest(*args,embed=vectors)
    assert retrieval.ingest(*args,embed=vectors)==count
    assert store.count(retrieval.COLLECTION,exact=True).count==count


def test_failed_upsert_does_not_delete_existing_document(store, monkeypatch):
    args=("netbay-10q-q3-2026","northgate-capital","data/filings/netbay-10q-q3-2026.md")
    count=retrieval.ingest(*args,embed=vectors)
    def fail(*args,**kwargs):
        raise RuntimeError("write failed")
    monkeypatch.setattr(store,"upsert",fail)
    with pytest.raises(RuntimeError):
        retrieval.ingest(*args,embed=vectors)
    assert store.count(retrieval.COLLECTION,exact=True).count==count


def test_explicit_current_query_does_not_trigger_stale_label(store):
    assert retrieval.stale_replacement("How much deferred revenue does NetBay have now?", "northgate-capital") is None


def test_indexed_chunks_include_course_metadata(store):
    retrieval.ingest("netbay-10q-q3-2026", "northgate-capital", "data/filings/netbay-10q-q3-2026.md", embed=vectors)
    points,_=store.scroll(retrieval.COLLECTION,limit=100,with_payload=True)
    chunk=next(p.payload for p in points if p.payload["heading"]=="Hosting Services")
    assert chunk["company_ticker"] == "NETB"
    assert chunk["section_id"] == "Hosting Services"
    assert chunk["page"] == 47 and chunk["tenant_id"] == "northgate-capital"


def test_index_snapshot_contains_required_metadata():
    import gzip
    snapshot = retrieval.ROOT / "data/index/filings-index.jsonl.gz"
    rows = [json.loads(line) for line in gzip.decompress(snapshot.read_bytes()).splitlines()]
    assert rows
    manifest = json.loads((retrieval.ROOT / "data/manifest.json").read_text())
    allowed = {d["filing_id"]: set(d["visible_to"]) for d in manifest["documents"]}
    for row in rows:
        payload = row["payload"]
        assert payload["company_ticker"] == "NETB"
        assert payload["section_id"] == payload["heading"]
        assert payload["tenant_id"] in allowed[payload["filing_id"]]
        assert payload["page"] > 0 and payload["as_of"]


def test_rejects_search_and_ingest_with_different_embedding_model(store, monkeypatch):
    monkeypatch.setattr(retrieval, "EMBEDDING_MODEL", "model-a")
    args=("netbay-10q-q3-2026","northgate-capital","data/filings/netbay-10q-q3-2026.md")
    retrieval.ingest(*args,embed=vectors)
    monkeypatch.setattr(retrieval, "EMBEDDING_MODEL", "model-b")
    with pytest.raises(ValueError,match="embedding model"):
        retrieval.retrieve("cloud revenue", "northgate-capital", mode="dense", embed=vectors)
    with pytest.raises(ValueError,match="embedding model"):
        retrieval.ingest(*args,embed=vectors)
    assert retrieval.retrieve("cloud revenue", "northgate-capital", mode="keyword")


def test_snapshot_has_embedding_model_metadata():
    import gzip
    rows=[json.loads(line) for line in gzip.decompress((retrieval.ROOT / "data/index/filings-index.jsonl.gz").read_bytes()).splitlines()]
    assert rows and all(row["payload"]["embedding_model"] == "text-embedding-3-small" for row in rows)


def test_import_rejects_mismatched_embedding_model(store, tmp_path, monkeypatch):
    import gzip
    from scripts import import_index
    monkeypatch.setattr(import_index, "EMBEDDING_MODEL", "different-model")
    source = retrieval.ROOT / "data/index/filings-index.jsonl.gz"
    with pytest.raises(ValueError, match="embedding model"):
        import_index.import_snapshot(source, store)
    assert not store.collection_exists(retrieval.COLLECTION)
