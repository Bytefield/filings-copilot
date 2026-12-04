import gzip
import json
import sys
from pathlib import Path
from qdrant_client import models
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.retrieval import COLLECTION, EMBEDDING_MODEL, ensure_embedding_model, vector_store


def import_snapshot(path, db):
    rows=[json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    if not rows:
        raise ValueError("Snapshot is empty")
    if any(row["payload"].get("embedding_model") != EMBEDDING_MODEL for row in rows):
        raise ValueError("Snapshot embedding model differs from configured embedding model")
    ensure_embedding_model(db)
    if not db.collection_exists(COLLECTION):
        db.create_collection(COLLECTION,vectors_config=models.VectorParams(size=len(rows[0]["vector"]),distance=models.Distance.COSINE))
    db.upsert(COLLECTION,points=[models.PointStruct(**row) for row in rows],wait=True)
    return len(rows)

if __name__ == "__main__":
    db=vector_store()
    try:
        count=import_snapshot(ROOT/"data/index/filings-index.jsonl.gz",db)
        print(f"Imported {count} indexed chunks")
    finally:
        db.close()
