import json
from openai import OpenAI
from src.config import MODEL_NAME, MAX_TOKENS
from src.retrieval import foreign_request, retrieve, stale_replacement
from src.schemas import Answer, Citation, Draft

SYSTEM = """You answer analyst questions using only the supplied passages. Return the required structured output. If passages do not answer the specific question, use evidence missing, an empty cited_chunk_ids list, and say you cannot determine the answer. If two current passages genuinely disagree about the same metric and period, return conflicting, cite both, and do not resolve the discrepancy. If earlier superseded values are asked about, follow the explicit period; for a current question if earlier passages are superseded, report stale only when the context explicitly establishes it. Never infer private tenant records or invent facts. Cite only supplied chunk IDs."""

def answer(query, tenant, retriever=retrieve, client=None, stale_detector=stale_replacement):
    if tenant not in {"northgate-capital", "riverside-partners"}:
        raise ValueError("Unknown tenant")
    if foreign_request(query, tenant):
        return Answer(evidence="missing",citations=[],customer_message="No accessible records found for that request.",retrieved_chunk_ids=[])
    passages = retriever(query,tenant,k=10)
    if not passages:
        return Answer(evidence="missing",citations=[],customer_message="No relevant evidence was retrieved.",retrieved_chunk_ids=[])
    context = [{"id":p["id"],"filing_id":p["filing_id"],"page":p["page"],"heading":p["heading"],"text":p["text"],"superseded_by":p["superseded_by"]} for p in passages]
    client = client or OpenAI(max_retries=0)
    response = client.chat.completions.parse(model=MODEL_NAME,max_tokens=MAX_TOKENS,messages=[{"role":"system","content":SYSTEM},{"role":"user","content":json.dumps({"question":query,"passages":context})}],response_format=Draft)
    draft=response.choices[0].message.parsed
    if draft is None:
        raise ValueError("The model did not return a structured answer")
    by_id={p["id"]:p for p in passages}
    ids=list(dict.fromkeys(draft.cited_chunk_ids))
    if any(cid not in by_id for cid in ids):
        raise ValueError("The answer cited a chunk that was not retrieved")
    if draft.evidence == "missing":
        ids=[]
        draft.customer_message="The available documents do not provide enough evidence to answer this question."
    elif not ids or (draft.evidence == "conflicting" and len(ids)<2):
        raise ValueError("The evidence state requires supporting citations")
    evidence = draft.evidence
    message = draft.customer_message
    if evidence == "enough":
        replacement = stale_detector(query, tenant)
        if replacement and replacement in ids:
            evidence = "stale"
            message += " An older matching passage has been superseded; the cited replacement is current."
    citations=[Citation(filing_id=by_id[cid]["filing_id"],page=by_id[cid]["page"],chunk_id=cid,text=by_id[cid]["text"]) for cid in ids]
    return Answer(evidence=evidence,citations=citations,customer_message=message,retrieved_chunk_ids=list(by_id))
