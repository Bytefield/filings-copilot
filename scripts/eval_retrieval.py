import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.retrieval import retrieve, embed_texts, vector_store

def answer_evaluation(path):
    lines = ["", "## Answer evaluation", ""]
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        passed = sum(row.get("matches_expected") is True for row in rows)
        lines.append(f"The saved answer run matched {passed} of {len(rows)} supplied evidence-state and expected-citation checks; see runs/week-2/answers.jsonl.")
    else:
        lines.append("No saved answer evaluation was found.")
    lines.append("An earlier run marked q-07 stale instead of enough; the stale heuristic was then refined. These cases informed development and are not an independent holdout. Model output may vary across runs.")
    lines.append("")
    lines.append("The cross-tenant request and empty response are saved in runs/week-2/access-test.json. This checks the exercise behavior, not real authentication.")
    return lines

def main():
    cases=[json.loads(line) for line in (ROOT/"evals/retrieval_golden.jsonl").read_text().splitlines()]
    vectors={}
    def cached(texts):
        missing=[x for x in texts if x not in vectors]
        if missing:
            for text,vector in zip(missing,embed_texts(missing)): vectors[text]=vector
        return [vectors[x] for x in texts]
    modes=["keyword","dense","hybrid","rerank"]
    rows=[]
    for case in cases:
        modes_result={}
        for mode in modes:
            matches=retrieve(case["query"],case["tenant_id"],k=5,mode=mode,embed=cached)
            ids=[p["id"] for p in matches]
            expected=case["must_include"]
            hits=[i+1 for i,cid in enumerate(ids) if cid in expected]
            modes_result[mode]={"ids":ids,"recall":len(set(ids)&set(expected))/len(expected) if expected else None,"reciprocal_rank":1/min(hits) if hits else 0.0,"excluded_found":[cid for cid in case["must_exclude"] if cid in ids]}
        rows.append({"query_id":case["query_id"],"expected":case["must_include"],"modes":modes_result})
    output=ROOT/"runs/week-2"
    output.mkdir(parents=True,exist_ok=True)
    (output/"retrieval-eval.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    lines=["# Retrieval report", "", "Labels were written from the supplied queries and source pages before running retrieval. Cases with no expected passage are excluded from recall and MRR; their access or refusal behavior is evaluated separately.", "", "| Method | Recall@5 | MRR@5 | Forbidden IDs |", "| --- | ---: | ---: | ---: |"]
    for mode in modes:
        measured=[r["modes"][mode] for r in rows if r["expected"]]
        recall=sum(x["recall"] for x in measured)/len(measured)
        mrr=sum(x["reciprocal_rank"] for x in measured)/len(measured)
        violations=sum(len(r["modes"][mode]["excluded_found"]) for r in rows)
        lines.append(f"| {mode} | {recall:.3f} | {mrr:.3f} | {violations} |")
    lines += ["", "## Misses", ""]
    for mode in modes:
        misses=[r["query_id"] for r in rows if r["expected"] and r["modes"][mode]["recall"] < 1]
        lines.append(f"- {mode}: {', '.join(misses) if misses else 'none on labelled cases'}")
    lines += ["", "Detailed top-five IDs are in `runs/week-2/retrieval-eval.jsonl`. This is a small synthetic dataset; a high score does not establish production reliability."]
    lines += answer_evaluation(output/"answers.jsonl")
    (ROOT/"docs").mkdir(exist_ok=True)
    (ROOT/"docs/retrieval-report.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    vector_store().close()
if __name__ == "__main__": main()
