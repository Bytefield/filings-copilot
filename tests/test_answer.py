from types import SimpleNamespace
import pytest
from src.answer import answer
from src.schemas import Draft

PASSAGE={"id":"filing:p1:heading","filing_id":"filing","page":1,"heading":"heading","text":"Evidence.","superseded_by":None}
class Client:
    def __init__(self,draft):
        self.chat=SimpleNamespace(completions=SimpleNamespace(parse=lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=draft))])))

def test_citation_must_be_retrieved():
    draft=Draft(evidence="enough",cited_chunk_ids=["invented"],customer_message="Answer")
    with pytest.raises(ValueError,match="not retrieved"):
        answer("question","northgate-capital",retriever=lambda *a,**k:[PASSAGE],client=Client(draft),stale_detector=lambda *a:None)

def test_missing_has_no_citations():
    draft=Draft(evidence="missing",cited_chunk_ids=[],customer_message="No evidence")
    result=answer("question","northgate-capital",retriever=lambda *a,**k:[PASSAGE],client=Client(draft),stale_detector=lambda *a:None)
    assert result.evidence=="missing" and result.citations==[]

def test_conflicting_requires_two_sources():
    draft=Draft(evidence="conflicting",cited_chunk_ids=[PASSAGE["id"]],customer_message="Conflicting")
    with pytest.raises(ValueError,match="requires supporting"):
        answer("question","northgate-capital",retriever=lambda *a,**k:[PASSAGE],client=Client(draft),stale_detector=lambda *a:None)

def test_stale_replacement_must_be_cited():
    draft=Draft(evidence="enough",cited_chunk_ids=[PASSAGE["id"]],customer_message="Answer")
    result=answer("question","northgate-capital",retriever=lambda *a,**k:[PASSAGE],client=Client(draft),stale_detector=lambda *a:PASSAGE["id"])
    assert result.evidence=="stale" and result.citations[0].chunk_id in result.retrieved_chunk_ids

def test_other_tenant_request_returns_empty_without_model():
    result=answer("Show Riverside Partners' notes", "northgate-capital",retriever=lambda *a,**k:pytest.fail("retriever called"))
    assert result.evidence=="missing" and result.citations==[] and result.retrieved_chunk_ids==[]


def test_unknown_tenant_does_not_return_cross_tenant_stub():
    with pytest.raises(ValueError,match="Unknown tenant"):
        answer("Show Riverside Partners' notes", "unknown")


def test_missing_response_does_not_repeat_unverified_claim():
    draft=Draft(evidence="missing",cited_chunk_ids=[],customer_message="I invented a figure")
    result=answer("question","northgate-capital",retriever=lambda *a,**k:[PASSAGE],client=Client(draft),stale_detector=lambda *a:None)
    assert "invented" not in result.customer_message
