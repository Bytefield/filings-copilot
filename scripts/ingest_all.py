import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.retrieval import ingest

if __name__ == "__main__":
    docs=json.loads((ROOT/"data/manifest.json").read_text())["documents"]
    for doc in docs:
        for tenant in doc["visible_to"]:
            count=ingest(doc["filing_id"],tenant,doc["markdown"])
            print(f"{tenant}: {doc['filing_id']} — {count} chunks")
