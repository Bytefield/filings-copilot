from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class IngestRequest(BaseModel):
    filing_id: str
    tenant_id: str
    source_path: str

class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    tenant_id: str

class Citation(BaseModel):
    filing_id: str
    page: int
    chunk_id: str
    text: str

class Answer(BaseModel):
    evidence: Literal["enough", "missing", "conflicting", "stale"]
    citations: list[Citation]
    customer_message: str
    retrieved_chunk_ids: list[str]

class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence: Literal["enough", "missing", "conflicting", "stale"]
    cited_chunk_ids: list[str]
    customer_message: str
