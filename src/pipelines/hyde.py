"""
HyDE: generate hypothetical document, retrieve from global index by similarity to it, generate final answer.
Do not remove or rename this file.
"""

from typing import List, Tuple

import numpy as np

from src.corpus import ChunkIndex
from src.generation import generate, generate_raw
from src.retrieval import retrieve_by_embedding


# ---------------------------------------------------------------------------
# Hypothetical document generation
# ---------------------------------------------------------------------------

def _generate_hypothetical_doc(query: str, model: str = "gemini-2.0-flash") -> str:
    """Ask the LLM to imagine a 1-2 paragraph passage that answers the query."""
    prompt = (
        "Write a short, factual passage (1-2 paragraphs) that would directly "
        "answer the following question.  The passage should read like a "
        "Wikipedia excerpt.  Do NOT say 'I don't know.' — write what a "
        "correct answer would look like.\n\n"
        f"Question: {query}\n\n"
        "Passage:"
    )
    return generate_raw(prompt, model=model, temperature=0.7, max_tokens=300)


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
    HyDE pipeline.

    Returns
    -------
    dict with keys: hypothetical_doc, ranked_passages, answer
    """
    # 1. Generate a hypothetical document
    hypo_doc = _generate_hypothetical_doc(query, model=model)

    # 2. Embed the hypothetical doc (NOT the original query)
    hypo_embedding = index.embed_text(hypo_doc)

    # 3. Retrieve from the global index using the hypothetical embedding
    results = retrieve_by_embedding(hypo_embedding, index, top_k=top_k)

    # 4. Generate the final answer from actual retrieved chunks
    context_texts = [chunk for chunk, _score in results]
    answer = generate(query, context_texts, model=model)

    return {
        "hypothetical_doc": hypo_doc,
        "ranked_passages": results,
        "answer": answer,
    }
