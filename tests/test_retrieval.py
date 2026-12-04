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
