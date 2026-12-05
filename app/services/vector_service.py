from app.core.config import (
    llm_client,
    embedding_model,
    pinecone_index,
    pinecone_namespace
)
from app.models.schemas import DocumentChunk
import re
from rank_bm25 import BM25Okapi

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

