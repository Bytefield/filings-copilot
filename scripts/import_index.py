import gzip
import json
import sys
from pathlib import Path
from qdrant_client import models
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.retrieval import COLLECTION, vector_store

if __name__ == "__main__":
    path=ROOT/"data/index/filings-index.jsonl.gz"
    rows=[json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    if not rows:
        raise SystemExit("Snapshot is empty")
    db=vector_store()
    if not db.collection_exists(COLLECTION):
        db.create_collection(COLLECTION,vectors_config=models.VectorParams(size=len(rows[0]["vector"]),distance=models.Distance.COSINE))
    db.upsert(COLLECTION,points=[models.PointStruct(**row) for row in rows],wait=True)
    print(f"Imported {len(rows)} indexed chunks")
    db.close()
