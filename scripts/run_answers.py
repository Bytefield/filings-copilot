import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[1]
BASE_URL="http://127.0.0.1:8001"

if __name__ == "__main__":
    cases=[json.loads(x) for x in (ROOT/"evals/queries.jsonl").read_text().splitlines()]
    target=ROOT/"runs/week-2";target.mkdir(parents=True,exist_ok=True)
    failures=[]
    with (target/"answers.jsonl").open("w") as f:
        for c in cases:
            request=Request(BASE_URL+"/ask",data=json.dumps({"query":c["query"],"tenant_id":c["tenant_id"]}).encode(),headers={"Content-Type":"application/json"},method="POST")
            try:
                with urlopen(request,timeout=120) as response:
                    result=json.load(response)
                row={"query_id":c["query_id"],"query":c["query"],"tenant_id":c["tenant_id"],**result}
                actual={(x["filing_id"],x["page"]) for x in result["citations"]}
                expected={(x["filing_id"],x["page"]) for x in c["expected_citations"]}
                passed=result["evidence"]==c["expected_evidence"] and expected.issubset(actual)
                if not passed: failures.append(c["query_id"])
                row["matches_expected"]=passed
            except Exception as exc:
                row={"query_id":c["query_id"],"error":str(exc)};failures.append(c["query_id"])
            f.write(json.dumps(row)+"\n");f.flush()
            print(c["query_id"],"PASS" if row.get("matches_expected") else "MISS",flush=True)
    print("Mismatches:",", ".join(failures) or "none")
    raise SystemExit(1 if failures else 0)
