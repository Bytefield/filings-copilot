import gzip
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.retrieval import COLLECTION, vector_store

if __name__ == "__main__":
    db=vector_store()
    if not db.collection_exists(COLLECTION):
        raise SystemExit("No index found; run scripts/ingest_all.py first")
    points,_=db.scroll(COLLECTION,limit=10000,with_payload=True,with_vectors=True)
    target=ROOT/"data/index/filings-index.jsonl.gz"
    target.parent.mkdir(parents=True,exist_ok=True)
    content="".join(json.dumps({"id":p.id,"vector":p.vector,"payload":p.payload},separators=(",",":"))+"\n" for p in points).encode()
    target.write_bytes(gzip.compress(content,mtime=0))
    print(f"Exported {len(points)} indexed chunks to {target}")
    db.close()
