from app.core.config import (
    llm_client,
    embedding_model,
    pinecone_index,
    pinecone_namespace
)
from app.models.schemas import DocumentChunk
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def get_namespace_vector_count(namespace: str = pinecone_namespace) -> int:
    stats = pinecone_index.describe_index_stats()
    namespaces = stats.namespaces or {}
    ns_info = namespaces.get(namespace)
    if not ns_info:
        return 0
    return ns_info.vector_count or 0

def upsert_chunks_to_pinecone(chunks: list[DocumentChunk], namespace: str = pinecone_namespace) -> int:
    if not chunks:
        return 0
    vectors = embed_texts([chunk.text for chunk in chunks])

    records = [
        {
            "id":chunk.id,
            "values":vector,
            "metadata":{
                "text":chunk.text,
                "source":chunk.source,
                "chunk_index":chunk.chunk_index
            }
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    pinecone_index.upsert(vectors=records, namespace=namespace)
    return len(records)

def embed_texts(texts: list[str]) -> list[list[float]]:
    response = llm_client.embeddings.create(
        model= embedding_model,
        input= texts,
        dimensions= 1024,
    )
    return [item.embedding for item in response.data]

def search_chunks_with_threshold(
    question: str,
    top_k: int = 4,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace,
) -> list[dict]:
    query_vector = embed_texts([question])[0]
    results = pinecone_index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )

    matches = results.get("matches", []) if isinstance(results, dict) else results.matches
    filtered_chunks: list[dict] = []

    for match in matches:
        score = match["score"] if isinstance(match, dict) else match.score
        metadata = match["metadata"] if isinstance(match, dict) else match.metadata
        print(f"[v3 score: {score:.3f}] {metadata.get('source')}")
        if score >= min_score:
            filtered_chunks.append(metadata)

    return filtered_chunks

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+",text.lower())

def keyword_search_chunk(
        question: str,
        all_chunks: list[DocumentChunk],
        top_k: int =4
) -> list[dict]:
    if not all_chunks:
        return []

    tokenized = [tokenize(chunk.text) for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(tokenize(question))

    ranked = sorted(
        zip(scores, all_chunks),
        key=lambda pair: pair[0],
        reverse=True
    )

    keyword_matches: list[dict] = []
    for score, chunk in ranked[:top_k]:
        if score > 0:
            print(f"[bm25 score: {score:.3f}] {chunk.source} (chunk {chunk.chunk_index})")
            keyword_matches.append(
                {
                    "text": chunk.text,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                }
            )
    return keyword_matches

def hybrid_search_chunks(
    question: str,
    all_chunks: list[DocumentChunk],
    top_k: int = 4,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace
) -> list[dict]:
    semantic_results = search_chunks_with_threshold(
        question=question,
        top_k=top_k,
        min_score=min_score,
        namespace=namespace
    )
    keyword_results = keyword_search_chunk(
        question=question,
        all_chunks=all_chunks,
        top_k=top_k
    )

    combined: list[dict] = []
    seen_keys: set[tuple] = set()

    max_len = max(len(semantic_results), len(keyword_results))
    for i in range(max_len):
        for result_list in (semantic_results, keyword_results):
            if i < len(result_list):
                item = result_list[i]
                key = (item.get("source"), item.get("chunk_index"), item.get("text"))
                if key not in seen_keys:
                    seen_keys.add(key)
                    combined.append(item)
                    if len(combined) >= top_k:
                        return combined
    return combined

# for reciprocalRankFusion
def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
    top_n: int = 4,
) -> list[dict]:
    rrf_scores: dict[tuple, float] = {}
    chunk_lookup: dict[tuple, dict] = {}

    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            key = (item.get("source"), item.get("chunk_index"), item.get("text"))
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank))
            chunk_lookup[key] = item

    sorted_keys = sorted(rrf_scores.keys(), key=lambda key: rrf_scores[key], reverse=True)

    fused_results: list[dict] = []
    for key in sorted_keys[:top_n]:
        meta = chunk_lookup[key]
        print(f"[rrf score: {rrf_scores[key]:.5f}] {meta.get('source')} (chunk {meta.get('chunk_index')})")
        fused_results.append(meta)

    return fused_results


def hybrid_rrf_search_chunks(
    question: str,
    all_chunks: list[DocumentChunk],
    top_k: int = 4,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace,
    rrf_k: int = 60,
) -> list[dict]:
    # Fetch a slightly wider candidate pool from each retriever before fusing
    candidate_k = top_k * 2

    semantic_results = search_chunks_with_threshold(
        question=question,
        top_k=candidate_k,
        min_score=min_score,
        namespace=namespace,
    )
    keyword_results = keyword_search_chunk(
        question=question,
        all_chunks=all_chunks,
        top_k=candidate_k,
    )

    return reciprocal_rank_fusion(
        ranked_lists=[semantic_results, keyword_results],
        k=rrf_k,
        top_n=top_k,
    )

# for reranking
def rerank_chunks(
        question: str,
        candidate_chunks: list[dict],
        top_n: int = 4
) -> list[dict]:
    if not candidate_chunks:
        return []

    pairs = [(question, chunk["text"]) for chunk in candidate_chunks]
    scores = reranker_model.predict(pairs)

    scored_chunks = sorted(
        zip(scores, candidate_chunks),
        key = lambda pair: float(pair[0]),
        reverse=True
    )

    reranked: list[dict] = []

    for score, chunk in scored_chunks[:top_n]:
        print(
            f"[rerank score: {float(score):.4f}] "
            f"{chunk.get('source')} (chunk {chunk.get('chunk_index')})"
        )
        reranked.append(chunk)

    return reranked

def hybrid_rrf_rerank_search_chunks(
    question: str,
    all_chunks: list[DocumentChunk],
    top_k: int = 4,
    candidate_k: int = 8,
    min_score: float = 0.35,
    namespace: str = pinecone_namespace,
    rrf_k: int = 60,
) -> list[dict]:
    
    rrf_candidates = hybrid_rrf_search_chunks(
        question=question,
        all_chunks=all_chunks,
        top_k=candidate_k,
        min_score=min_score,
        namespace=namespace,
        rrf_k=rrf_k,
    )

    return rerank_chunks(
        question=question,
        candidate_chunks=rrf_candidates,
        top_n=top_k,
    )

