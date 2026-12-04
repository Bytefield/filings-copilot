from fastapi import FastAPI, HTTPException
from src.answer import answer
from src.retrieval import ingest
from src.schemas import AskRequest, IngestRequest, Answer

app = FastAPI(title="Filings Copilot")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ingest")
def ingest_route(req: IngestRequest):
    try:
        count=ingest(req.filing_id,req.tenant_id,req.source_path)
        return {"filing_id":req.filing_id,"tenant_id":req.tenant_id,"chunks":count}
    except ValueError as exc:
        raise HTTPException(400,detail=str(exc)) from exc

@app.post("/ask",response_model=Answer)
def ask_route(req: AskRequest):
    try:
        return answer(req.query,req.tenant_id)
    except ValueError as exc:
        raise HTTPException(400,detail=str(exc)) from exc
