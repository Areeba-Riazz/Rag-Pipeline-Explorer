"""
CRAG (Corrective RAG): assess retrieval confidence; use or correct retrieval based on it, then generate.
Do not remove or rename this file.
"""

from typing import List, Tuple

from src.corpus import ChunkIndex
from src.generation import generate, generate_raw
from src.retrieval import retrieve


# ---------------------------------------------------------------------------
# Confidence assessment via LLM judge
# ---------------------------------------------------------------------------

def _assess_confidence(
    query: str,
    passages: List[Tuple[str, float]],
    model: str = "gemini-2.0-flash",
) -> str:
    """
    Use an LLM to judge whether the retrieved passages are relevant enough
    to answer the query.  Returns 'HIGH' or 'LOW'.
    """
    passages_text = ""
    for i, (chunk, score) in enumerate(passages, 1):
        passages_text += f"[Passage {i} (score={score:.3f})]:\n{chunk[:500]}\n\n"

    prompt = (
        "You are a retrieval quality judge.  Given a question and a set of "
        "retrieved passages, decide if the passages contain enough relevant "
        "information to confidently answer the question.\n\n"
        f"Question: {query}\n\n"
        f"Retrieved passages:\n{passages_text}\n"
        "Respond with EXACTLY one word: HIGH if the passages are relevant "
        "and sufficient, or LOW if they are not relevant or insufficient.\n\n"
        "Verdict:"
    )
    verdict = generate_raw(prompt, model=model, temperature=0.0, max_tokens=10)
    verdict = verdict.strip().upper()
    return "HIGH" if "HIGH" in verdict else "LOW"


# ---------------------------------------------------------------------------
# Answer generation with citations
# ---------------------------------------------------------------------------

def _generate_with_citations(
    query: str,
    passages: List[Tuple[str, float]],
    model: str = "gemini-2.0-flash",
) -> str:
    """Generate answer citing the retrieved sources (IEEE-style)."""
    context = ""
    for i, (chunk, score) in enumerate(passages, 1):
        context += f"[{i}] {chunk}\n\n"

    system_prompt = (
        "You are a factual QA assistant.  Answer the question based ONLY on "
        "the provided numbered passages. Keep your answer concise. "
        "At the end of your answer, cite the passage numbers you used "
        "in IEEE style, e.g. [1], [2, 3]."
    )
    return generate(query, [chunk for chunk, _ in passages], model=model,
                    system_prompt=system_prompt)


def _generate_without_context(
    query: str,
    model: str = "gemini-2.0-flash",
) -> str:
    """Fallback: generate from the query alone when retrieval confidence is low."""
    prompt = (
        "Answer the following question concisely based on your general "
        "knowledge.  If you are unsure, say 'I don't know.'\n\n"
        f"Question: {query}\n\nAnswer:"
    )
    return generate_raw(prompt, model=model, temperature=0.0, max_tokens=256)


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
    CRAG pipeline.

    Returns
    -------
    dict with keys: ranked_passages, confidence, answer
    """
    # 1. Standard retrieval
    results = retrieve(query, index, top_k=top_k)

    # 2. Assess confidence
    confidence = _assess_confidence(query, results, model=model)

    # 3. Generate based on confidence
    if confidence == "HIGH":
        answer = _generate_with_citations(query, results, model=model)
    else:
        # Low confidence — generate from LLM knowledge alone
        answer = _generate_without_context(query, model=model)
        answer += "\n\n[Note: retrieval confidence was low; answer generated without retrieved context.]"

    return {
        "ranked_passages": results,
        "confidence": confidence,
        "answer": answer,
    }
