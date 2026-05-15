"""
Graph RAG: graph-augmented retrieval over the corpus (e.g. entity/relation graph or similarity graph), then generate.
Do not remove or rename this file.
"""

from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np

from src.corpus import ChunkIndex
from src.generation import generate
from src.retrieval import retrieve


# ---------------------------------------------------------------------------
# Lightweight entity extraction (keyword-based, no spacy download needed)
# ---------------------------------------------------------------------------

def _extract_entities(text: str) -> Set[str]:
    """
    Simple heuristic entity extraction:
    - Take capitalised multi-word phrases (likely proper nouns)
    - Also grab any word that is fully capitalised and longer than 1 char
    This avoids requiring a pre-downloaded spacy model.
    """
    import re
    entities: Set[str] = set()
    # Capitalised phrases (2+ title-case words in a row)
    for match in re.finditer(r"(?:[A-Z][a-z]+(?:\s+|)){2,}", text):
        entities.add(match.group().strip())
    # All-caps tokens (acronyms, tickers etc.)
    for token in text.split():
        clean = re.sub(r"[^A-Za-z]", "", token)
        if clean.isupper() and len(clean) > 1:
            entities.add(clean)
    return entities


# ---------------------------------------------------------------------------
# Build an entity ↔ chunk graph
# ---------------------------------------------------------------------------

def _build_entity_graph(
    chunks: List[str],
    sample_size: int = 2000,
) -> Tuple[nx.Graph, Dict[str, List[int]]]:
    """
    Build a bipartite-style graph:
      - Entity nodes  (type='entity')
      - Chunk nodes   (type='chunk', id=index)
      - Edges between an entity and every chunk that mentions it

    For performance we only process a random sample of chunks.

    Returns
    -------
    G : the networkx graph
    entity_to_chunks : mapping entity → list of chunk indices
    """
    rng = np.random.RandomState(42)
    if len(chunks) > sample_size:
        indices = rng.choice(len(chunks), size=sample_size, replace=False).tolist()
    else:
        indices = list(range(len(chunks)))

    G = nx.Graph()
    entity_to_chunks: Dict[str, List[int]] = {}

    for idx in indices:
        chunk_node = f"chunk_{idx}"
        G.add_node(chunk_node, type="chunk", idx=idx)
        entities = _extract_entities(chunks[idx])
        for ent in entities:
            ent_lower = ent.lower()
            if ent_lower not in entity_to_chunks:
                entity_to_chunks[ent_lower] = []
                G.add_node(ent_lower, type="entity")
            entity_to_chunks[ent_lower].append(idx)
            G.add_edge(ent_lower, chunk_node)

    return G, entity_to_chunks


# ---------------------------------------------------------------------------
# Graph-aware retrieval
# ---------------------------------------------------------------------------

def _graph_retrieve(
    query: str,
    index: ChunkIndex,
    G: nx.Graph,
    entity_to_chunks: Dict[str, List[int]],
    top_k: int = 5,
    vector_top_k: int = 10,
) -> List[Tuple[str, float]]:
    """
    1. Do normal vector retrieval to get seed chunks.
    2. Extract entities from the query.
    3. For each matching entity, spread to neighbouring chunks in the graph.
    4. Combine vector scores + graph bonus, re-rank, return top-k.
    """
    # Vector retrieval (over-retrieve)
    vector_results = retrieve(query, index, top_k=vector_top_k)

    # Score map: chunk_text → score
    score_map: Dict[str, float] = {}
    for chunk, score in vector_results:
        score_map[chunk] = score

    # Entity linking from the query
    query_entities = _extract_entities(query)
    graph_bonus = 0.05  # bonus per graph hop

    for ent in query_entities:
        ent_lower = ent.lower()
        if ent_lower in entity_to_chunks:
            for idx in entity_to_chunks[ent_lower]:
                chunk_text = index.chunks[idx]
                # Add graph-based bonus
                score_map[chunk_text] = score_map.get(chunk_text, 0.0) + graph_bonus

    # Also add neighbours of seed chunks via the graph
    for chunk, _score in vector_results[:5]:
        # find the chunk node in the graph
        chunk_idx = None
        try:
            chunk_idx = index.chunks.index(chunk)
        except ValueError:
            continue
        chunk_node = f"chunk_{chunk_idx}"
        if chunk_node in G:
            for neighbour in G.neighbors(chunk_node):
                if G.nodes[neighbour].get("type") == "entity":
                    # spread to other chunks connected to this entity
                    for next_hop in G.neighbors(neighbour):
                        if G.nodes[next_hop].get("type") == "chunk":
                            n_idx = G.nodes[next_hop]["idx"]
                            n_text = index.chunks[n_idx]
                            score_map[n_text] = score_map.get(n_text, 0.0) + graph_bonus * 0.5

    # Re-rank
    ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Module-level graph cache
# ---------------------------------------------------------------------------
_cached_graph = None
_cached_entity_map = None


def _get_or_build_graph(index: ChunkIndex):
    global _cached_graph, _cached_entity_map
    if _cached_graph is None:
        print("[graph_rag] Building entity graph (one-time) …")
        _cached_graph, _cached_entity_map = _build_entity_graph(index.chunks)
        print(f"[graph_rag] Graph built — {_cached_graph.number_of_nodes()} nodes, "
              f"{_cached_graph.number_of_edges()} edges")
    return _cached_graph, _cached_entity_map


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
    Graph RAG pipeline.

    Returns
    -------
    dict with keys: ranked_passages, answer
    """
    G, entity_map = _get_or_build_graph(index)

    # Graph-augmented retrieval
    results = _graph_retrieve(query, index, G, entity_map, top_k=top_k)

    # Generate
    context_texts = [chunk for chunk, _score in results]
    answer = generate(query, context_texts, model=model)

    return {
        "ranked_passages": results,
        "answer": answer,
    }
