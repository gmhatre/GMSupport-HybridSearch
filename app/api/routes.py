from fastapi import APIRouter, Query
from app.models.schemas import QueryResponse,IngestResponse
from app.services.rag_service import (
    answer_hybrid_query, 
    ingest_semantic_knowledge_base,
    answer_rrf_query,
    answer_rrf_rerank_query
)

router = APIRouter(prefix="/api/v1", tags=["GMStore_Hybrid_Search"])

@router.get("/query", response_model=QueryResponse)
def query(question: str = Query(...,min_length=2)) -> QueryResponse:
    return answer_hybrid_query(question)

@router.get("/query-rrf", response_model=QueryResponse)
def query_rrf(question: str = Query(..., min_length=2)) -> QueryResponse:
    return answer_rrf_query(question)

@router.get("/query-rrf-rerank", response_model=QueryResponse)
def query_rrf(question: str = Query(..., min_length=2)) -> QueryResponse:
    return answer_rrf_rerank_query(question)

@router.post("/ingest", response_model=IngestResponse)
def ingest(force: bool=False) -> IngestResponse:
    return ingest_semantic_knowledge_base(force=force)