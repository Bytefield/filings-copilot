from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from flashrank import Ranker, RerankRequest
from openai import OpenAI
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from src.config import ROOT, EMBEDDING_MODEL

logger = logging.getLogger("uvicorn.error")
COLLECTION = "filings"
LOCK = RLock()
_client = None
_ranker = None

def vector_store():
    global _client
    if _client is None:
        _client = QdrantClient(path=str(ROOT / ".qdrant"))
    return _client

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def chunk_id(filing, page, heading):
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
    return f"{filing}:p{page}:{slug}"

def chunks_for(doc, text):
    page = None
    heading = None
    body = []
    chunks = []
    def flush():
        if page is not None and heading and "\n".join(body).strip():
            chunks.append({"id": chunk_id(doc["filing_id"], page, heading), "filing_id":doc["filing_id"], "page":page, "heading":heading, "section_id":heading, "company_ticker":doc["company_ticker"], "text":"\n".join(body).strip(), "form_type":doc["form_type"], "fiscal_period":doc["fiscal_period"], "as_of":doc["as_of"], "superseded_by":None})
    for line in text.splitlines():
        marker = re.fullmatch(r"\s*<!-- page:\s*(\d+)\s*-->\s*", line)
        title = re.match(r"^#{1,6}\s+(.+)$", line)
        if marker:
            flush(); page = int(marker.group(1)); heading = None; body = []
        elif title and page is not None:
            flush(); heading = title.group(1).strip(); body = []
        elif page is not None and heading:
            body.append(line)
    flush()
    return chunks

def ensure_embedding_model(db):
    if not db.collection_exists(COLLECTION):
        return
    points, _ = db.scroll(COLLECTION, limit=10000, with_payload=["embedding_model"], with_vectors=False)
    if any((point.payload or {}).get("embedding_model") != EMBEDDING_MODEL for point in points):
        raise ValueError("Index embedding model differs from configured embedding model; rebuild the index")

def ingest(filing_id, tenant_id, source_path, embed=None):
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    doc = next((d for d in manifest["documents"] if d["filing_id"] == filing_id), None)
    if not doc or tenant_id not in doc["visible_to"]:
        raise ValueError("Document is unavailable for this tenant")
    doc = {**doc, "company_ticker": manifest["ticker"]}
    source = (ROOT / source_path).resolve()
    if source != (ROOT / doc["markdown"]).resolve():
        raise ValueError("Source must be the manifest's Markdown file")
    chunks = chunks_for(doc, source.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError("No page-labelled sections found")
    rules = json.loads((ROOT / "data/supersession.json").read_text())["superseded"]
    for c in chunks:
        for rule in rules:
            old = rule["old"]
            if c["filing_id"] == old["filing_id"] and c["page"] == old["page"] and c["heading"] == old["heading"]:
                new = rule["new"]
                c["superseded_by"] = chunk_id(new["filing_id"],new["page"],new["heading"])
    with LOCK:
        ensure_embedding_model(vector_store())
    embed = embed or embed_texts
    vectors = embed([c["heading"] + "\n" + c["text"] for c in chunks])
    if len(vectors) != len(chunks) or not vectors:
        raise ValueError("Embedding count does not match chunks")
    with LOCK:
        db = vector_store()
        ensure_embedding_model(db)
        if not db.collection_exists(COLLECTION):
            db.create_collection(COLLECTION, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
        document_filter = models.Filter(must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)), models.FieldCondition(key="filing_id",match=models.MatchValue(value=filing_id))])
        existing, _ = db.scroll(COLLECTION, scroll_filter=document_filter, limit=10000, with_payload=False, with_vectors=False)
        points = [models.PointStruct(id=str(uuid5(NAMESPACE_URL,tenant_id+":"+c["id"])), vector=v, payload={**c, "tenant_id":tenant_id, "embedding_model": EMBEDDING_MODEL}) for c,v in zip(chunks,vectors)]
        db.upsert(COLLECTION,points=points,wait=True)
        current = {point.id for point in points}
        obsolete = [point.id for point in existing if point.id not in current]
        if obsolete:
            db.delete(COLLECTION, points_selector=models.PointIdsList(points=obsolete), wait=True)
    for heading, count in Counter(chunk["heading"] for chunk in chunks).items():
        logger.info("ingested filing=%s tenant=%s section=%s chunks=%s", filing_id, tenant_id, heading, count)
    return len(chunks)

def embed_texts(texts):
    response = OpenAI(max_retries=0).embeddings.create(model=EMBEDDING_MODEL,input=texts)
    return [entry.embedding for entry in sorted(response.data,key=lambda x:x.index)]

def foreign_request(query, tenant):
    names = {"northgate-capital":r"\bnorthgate(?:\s+capital)?\b", "riverside-partners":r"\briverside(?:\s+partners)?\b"}
    return any(t != tenant and re.search(pattern,query,re.I) for t,pattern in names.items())

def historical(query):
    return bool(re.search(r"\b(?:2025|q2\s*2026|second quarter(?: of)? 2026|fiscal 2025)\b",query,re.I))

def stale_replacement(query, tenant):
    """Return the replacement when the best keyword match is superseded."""
    if historical(query) or foreign_request(query, tenant):
        return None
    if re.search(r"\b(?:now|current(?:ly)?|latest|most recent|last reported)\b", query, re.I):
        return None
    with LOCK:
        db = vector_store()
        if not db.collection_exists(COLLECTION):
            return None
        tenant_filter = models.Filter(must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant))])
        points, _ = db.scroll(COLLECTION, scroll_filter=tenant_filter, limit=10000, with_payload=True, with_vectors=False)
        docs = [point.payload for point in points]
        if not docs:
            return None
        scores = BM25Okapi([tokens(d["heading"] + " " + d["text"]) for d in docs]).get_scores(tokens(query))
        best = int(np.argmax(scores))
        return docs[best]["superseded_by"] if scores[best] > 0 else None

def retrieve(query, tenant, k=5, mode="rerank", embed=None, reranker=None):
    if tenant not in {"northgate-capital", "riverside-partners"}:
        raise ValueError("Unknown tenant")
    if foreign_request(query,tenant):
        return []
    with LOCK:
        db = vector_store()
        if not db.collection_exists(COLLECTION):
            raise ValueError("Index is empty; ingest the supplied documents first")
        tenant_filter=models.Filter(must=[models.FieldCondition(key="tenant_id",match=models.MatchValue(value=tenant))])
        points,_ = db.scroll(COLLECTION,scroll_filter=tenant_filter,limit=10000,with_payload=True,with_vectors=False)
        docs=[p.payload for p in points]
        if not historical(query):
            docs=[d for d in docs if not d["superseded_by"]]
        if not docs:
            return []
        corpus=[tokens(d["heading"]+" "+d["text"]) for d in docs]
        bm=BM25Okapi(corpus)
        scores=bm.get_scores(tokens(query))
        lexical=sorted(range(len(docs)),key=lambda i:float(scores[i]),reverse=True)[:10]
        lexical=[i for i in lexical if scores[i]>0]
        if mode == "keyword":
            return [{**docs[i],"score":float(scores[i])} for i in lexical[:k]]
        if any(d.get("embedding_model") != EMBEDDING_MODEL for d in docs):
            raise ValueError("Index embedding model differs from configured embedding model; rebuild the index")
        vectors=(embed or embed_texts)([query])
        matches=db.query_points(COLLECTION,query=vectors[0],query_filter=tenant_filter,limit=100,with_payload=True).points
        allowed={d["id"]:d for d in docs}
        dense=[m for m in matches if m.payload["id"] in allowed][:10]
        if mode == "dense":
            return [{**m.payload,"score":float(m.score)} for m in dense[:k]]
        fused=defaultdict(float)
        for rank,i in enumerate(lexical,1): fused[docs[i]["id"]]+=1/(60+rank)
        for rank,m in enumerate(dense,1): fused[m.payload["id"]]+=1/(60+rank)
        candidates=[{**allowed[cid],"score":score} for cid,score in sorted(fused.items(),key=lambda x:x[1],reverse=True)]
    if mode == "hybrid" or not candidates:
        return candidates[:k]
    global _ranker
    if reranker is None:
        if _ranker is None:
            _ranker=Ranker(model_name="ms-marco-TinyBERT-L-2-v2",cache_dir=str(ROOT / ".cache/flashrank"))
        reranker=_ranker
    indexed=[{"id":i,"text":c["heading"]+"\n"+c["text"]} for i,c in enumerate(candidates)]
    ranked=reranker.rerank(RerankRequest(query=query,passages=indexed))
    return [{**candidates[x["id"]],"score":float(x["score"])} for x in ranked[:k]]
