from fastapi.testclient import TestClient
from src.app import app

def test_health_without_model():
    response=TestClient(app).get("/health")
    assert response.status_code==200 and response.json()=={"ok":True}

def test_bad_document_cannot_be_ingested():
    response=TestClient(app).post("/ingest",json={"filing_id":"missing","tenant_id":"northgate-capital","source_path":"../../.env"})
    assert response.status_code==400
