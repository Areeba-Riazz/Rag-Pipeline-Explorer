"""
Retrieve top-k chunks from the global index for a given query.
Do not change this module's location in the project.
"""

from typing import List, Tuple

import numpy as np

from src.corpus import ChunkIndex


def retrieve(
    query: str,
    index: ChunkIndex,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Embed the query and retrieve the top-k most similar chunks.

    Parameters
    ----------
    query : the user question
    index : a ChunkIndex (returned by corpus.build_index / load_index)
    top_k : number of chunks to return

    Returns
    -------
    List of (chunk_text, cosine_similarity_score), sorted descending.
    """
    query_embedding = index.embed_text(query)
    return index.retrieve(query_embedding, top_k)


def retrieve_by_embedding(
    embedding: np.ndarray,
    index: ChunkIndex,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Retrieve top-k chunks using a pre-computed embedding.
    Useful for HyDE where we embed a hypothetical doc instead of the query.
    """
    return index.retrieve(embedding, top_k)
