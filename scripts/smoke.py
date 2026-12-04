"""Check a running local API without making model calls."""
import argparse
import httpx


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:8001")
    args=parser.parse_args()
    with httpx.Client(base_url=args.url,timeout=10) as client:
        health=client.get("/health")
        health.raise_for_status()
        assert health.json()=={"ok":True}
        response=client.post("/ask",json={"query":"What is Riverside Partners' position on NetBay?","tenant_id":"northgate-capital"})
        response.raise_for_status()
        result=response.json()
        assert result["evidence"]=="missing" and result["citations"]==[] and result["retrieved_chunk_ids"]==[]
    print("Health and tenant-boundary smoke checks passed.")

if __name__ == "__main__": main()
