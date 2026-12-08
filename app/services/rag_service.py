from app.core.config import pinecone_namespace, store_name, llm_client, chat_model
from app.models.schemas import IngestResponse, QueryResponse, DocumentChunk
from app.services.vector_service import (
    get_namespace_vector_count,
    upsert_chunks_to_pinecone,
    hybrid_search_chunks,
    hybrid_rrf_search_chunks,
    hybrid_rrf_rerank_search_chunks
)
from app.services.ingestion_service import load_semantic_chunk_pdfs

cached_chunks: list[DocumentChunk] = []

def get_chunks() -> list[DocumentChunk]:
    global cached_chunks
    if not cached_chunks:
        a, cached_chunks = load_semantic_chunk_pdfs()
    return cached_chunks

def ingest_semantic_knowledge_base(force: bool = False) -> IngestResponse:
    global cached_chunks
    existing = get_namespace_vector_count(namespace=pinecone_namespace)
    if existing > 0 and not force:
        return IngestResponse(
            status="skipped",
            files_processed=0,
            chunks_upserted=existing
        )

    files_count, chunks = load_semantic_chunk_pdfs()
    cached_chunks = chunks
    upserted = upsert_chunks_to_pinecone(chunks, namespace=pinecone_namespace)
    return IngestResponse(
        status="success",
        files_processed=files_count,
        chunks_upserted=upserted
    )

def answer_hybrid_query(
    question: str,
    top_k: int = 4,
    min_score: float= 0.35,
    namespace: str = pinecone_namespace
) -> QueryResponse:
    chunks = hybrid_search_chunks(
        question=question,
        all_chunks=get_chunks(),
        top_k=top_k,
        min_score=min_score,
        namespace=namespace
    )

    if not chunks:
        return QueryResponse(
            question=question,
            answer=f"I don't have that information in {store_name} company documents",
            sources=[]
        )

    context_blocks = [
        f"Document: {item['text']}"
        for item in chunks
        if item.get("text")
    ]
    
    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in chunks if item.get("source")})

    system_prompt = f"""
    You are an AI customer support assistant for {store_name}, an e-commerce company

    Answer the customer using ONLY the company information provided below.
    Keep answers helpful, clear and concise.

    If the answer is not available in the provided information, say:
    "I don't have that information in {store_name} company documents."

    Comapany Information:
    {final_context}
    """

    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":question}
        ]
    )

    answer_text = completion.choices[0].message.content or ""

    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources
    )

def answer_rrf_query(
    question: str,
    top_k: int = 4,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace,
    rrf_k: int = 60,
) -> QueryResponse:
    print("Inside rag - answer_rrf_query")
    chunks = hybrid_rrf_search_chunks(
        question=question,
        all_chunks=get_chunks(),
        top_k=top_k,
        min_score=min_score,
        namespace=namespace,
        rrf_k=rrf_k,
    )

    if not chunks:
        return QueryResponse(
            question=question,
            answer=f"I don't have that information in {store_name} company documents.",
            sources=[],
        )

    context_blocks = [
        f"Document: {item['text']}"
        for item in chunks
        if item.get("text")
    ]

    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in chunks if item.get("source")})

    system_prompt = f"""
    You are an AI customer support assistant for {store_name}, an e-commerce company.

    Answer the customer using ONLY the company information provided below.
    Keep answers helpful, clear and concise.

    If the answer is not available in the provided information, say:
    "I don't have that information in {store_name} company documents."

    Company Information:
    {final_context}
    """

    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )

    answer_text = completion.choices[0].message.content or ""

    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources,
    )

def answer_rrf_rerank_query(
    question: str,
    top_k: int = 4,
    candidate_k: int = 8,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace,
    rrf_k: int = 60,
) -> QueryResponse:
    print("Inside rag - answer_rerank_query")
    chunks = hybrid_rrf_rerank_search_chunks(
        question=question,
        all_chunks=get_chunks(),
        top_k=top_k,
        candidate_k=candidate_k,
        min_score=min_score,
        namespace=namespace,
        rrf_k=rrf_k,
    )

    if not chunks:
        return QueryResponse(
            question=question,
            answer=f"I don't have that information in {store_name} company documents.",
            sources=[],
        )

    context_blocks = [
        f"Document: {item['text']}"
        for item in chunks
        if item.get("text")
    ]

    final_context = "\n\n---\n\n".join(context_blocks)
    unique_sources = sorted({item["source"] for item in chunks if item.get("source")})

    system_prompt = f"""
    You are an AI customer support assistant for {store_name}, an e-commerce company.

    Answer the customer using ONLY the company information provided below.
    Keep answers helpful, clear and concise.

    If the answer is not available in the provided information, say:
    "I don't have that information in {store_name} company documents."

    Company Information:
    {final_context}
    """

    completion = llm_client.chat.completions.create(
        model=chat_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )

    answer_text = completion.choices[0].message.content or ""

    return QueryResponse(
        question=question,
        answer=answer_text,
        sources=unique_sources,
    )