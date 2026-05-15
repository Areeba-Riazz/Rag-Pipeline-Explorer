"""
RAG Fusion: multiple queries, retrieve from global index for each, merge ranked lists (e.g. RRF), generate answer.
Do not remove or rename this file.
"""

from typing import Dict, List, Tuple

from src.corpus import ChunkIndex
from src.generation import generate, generate_raw
from src.retrieval import retrieve


# ---------------------------------------------------------------------------
# Query-variant generation
# ---------------------------------------------------------------------------

def _generate_query_variants(query: str, n: int = 4, model: str = "gemini-2.0-flash") -> List[str]:
    """Use LLM to generate *n* alternative phrasings of the query."""
    prompt = (
        f"Generate {n} different search queries that could help answer the "
        f"following question.  Each query should approach the question from a "
        f"different angle or use different keywords.  Return ONLY the queries, "
        f"one per line, without numbering or bullet points.\n\n"
        f"Question: {query}"
    )
    raw = generate_raw(prompt, model=model, temperature=0.7, max_tokens=300)
    variants = [line.strip() for line in raw.splitlines() if line.strip()]
    # Always include the original query
    return [query] + variants[:n]


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------

def _reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[str, float]]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """
    Merge multiple ranked lists using RRF.
    Score for each chunk = sum over lists of  1 / (k + rank).
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (chunk, _sim_score) in enumerate(ranked):
            scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (k + rank + 1)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused


# ---------------------------------------------------------------------------
# Main pipeline entry-point
# ---------------------------------------------------------------------------

def run(
    query: str,
    index: ChunkIndex,
    top_k: int = 5,
    model: str = "gemini-2.0-flash",
) -> dict:
    """
    RAG Fusion pipeline.

    Returns
    -------
    dict with keys: query_variants, ranked_passages, answer
    """
    # 1. Generate query variants
    variants = _generate_query_variants(query, n=4, model=model)

    # 2. Retrieve for each variant
    ranked_lists: List[List[Tuple[str, float]]] = []
    for v in variants:
        results = retrieve(v, index, top_k=top_k * 2)  # over-retrieve before fusion
        ranked_lists.append(results)

    # 3. Fuse with RRF
    fused = _reciprocal_rank_fusion(ranked_lists)
    top_chunks = fused[:top_k]

    # 4. Generate answer
    context_texts = [chunk for chunk, _score in top_chunks]
    answer = generate(query, context_texts, model=model)

    return {
        "query_variants": variants,
        "ranked_passages": [(chunk, score) for chunk, score in top_chunks],
        "answer": answer,
    }
