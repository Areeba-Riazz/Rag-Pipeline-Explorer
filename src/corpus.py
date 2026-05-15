"""
Build a global corpus + FAISS embedding index from the CRAG dataset.
Do not change this module's location in the project.

Public API
----------
build_index(dataset_path, embedding_model, index_dir, limit)
    → builds the FAISS index from scratch for ALL page_snippets in the dataset
load_index(index_dir, embedding_model)
    → loads a previously-saved index from disk
"""

import json
import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

class ChunkIndex:
    """Wraps a FAISS index + the list of original chunk texts."""

    def __init__(self, faiss_index: faiss.Index, chunks: List[str], embedder: SentenceTransformer):
        self.faiss_index = faiss_index
        self.chunks = chunks
        self.embedder = embedder

    # ----- core retrieval method -----
    def retrieve(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """Return top-k (chunk_text, score) pairs.  Score = cosine similarity."""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        # Normalise so inner-product == cosine similarity
        faiss.normalize_L2(query_embedding)
        scores, indices = self.faiss_index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def embed_text(self, text: str) -> np.ndarray:
        """Helper — embed a single string (returns 1-D vector)."""
        return self.embedder.encode(text, convert_to_numpy=True, show_progress_bar=False)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Helper — embed multiple strings (returns 2-D array)."""
        return self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)


# ---------------------------------------------------------------------------
# Build index from scratch
# ---------------------------------------------------------------------------

def build_index(
    dataset_path: str,
    embedding_model: str = "all-MiniLM-L6-v2",
    index_dir: str = "index/crag_index",
    limit: Optional[int] = None,
    batch_size: int = 256,
) -> ChunkIndex:
    """
    Read every row of the CRAG JSONL file, collect all page_snippets,
    embed them with *embedding_model*, build a FAISS inner-product index
    and save everything to *index_dir*.

    Parameters
    ----------
    dataset_path : path to the JSONL file (absolute or relative to cwd)
    embedding_model : HuggingFace sentence-transformers model name
    index_dir : directory where the index + metadata will be saved
    limit : only process this many dataset rows (for fast testing)
    batch_size : embedding batch size

    Returns
    -------
    ChunkIndex ready for retrieval.
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # ---- 1. Collect all page_snippets ----
    print("[corpus] Collecting page_snippets from dataset …")
    chunks: List[str] = []
    row_count = 0
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading rows"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for sr in row.get("search_results", []):
                snippet = sr.get("page_snippet", "")
                if snippet and snippet.strip():
                    chunks.append(snippet.strip())
            row_count += 1
            if limit is not None and row_count >= limit:
                break

    print(f"[corpus] Collected {len(chunks):,} chunks from {row_count:,} rows")

    if not chunks:
        raise ValueError("No chunks found — check the dataset path and contents.")

    # ---- 2. Embed all chunks ----
    print(f"[corpus] Loading embedding model: {embedding_model}")
    embedder = SentenceTransformer(embedding_model)

    print("[corpus] Embedding chunks (this may take a while) …")
    embeddings = embedder.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)

    # ---- 3. Build FAISS index (inner-product on L2-normalised vectors = cosine) ----
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner-product (cosine after normalisation)
    index.add(embeddings)
    print(f"[corpus] FAISS index built — {index.ntotal:,} vectors, dim={dim}")

    # ---- 4. Save to disk ----
    index_dir = Path(index_dir)
    if not index_dir.is_absolute():
        index_dir = Path.cwd() / index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"[corpus] Index saved to {index_dir}")

    return ChunkIndex(index, chunks, embedder)


# ---------------------------------------------------------------------------
# Load a previously-saved index
# ---------------------------------------------------------------------------

def load_index(
    index_dir: str = "index/crag_index",
    embedding_model: str = "all-MiniLM-L6-v2",
) -> ChunkIndex:
    """Load FAISS index + chunks from disk and return a ChunkIndex."""
    index_dir = Path(index_dir)
    if not index_dir.is_absolute():
        index_dir = Path.cwd() / index_dir

    faiss_path = index_dir / "faiss.index"
    chunks_path = index_dir / "chunks.pkl"

    if not faiss_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Index files not found in {index_dir}. "
            "Run build_index() first."
        )

    print(f"[corpus] Loading FAISS index from {index_dir} …")
    index = faiss.read_index(str(faiss_path))

    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    print(f"[corpus] Loaded {index.ntotal:,} vectors, {len(chunks):,} chunks")

    embedder = SentenceTransformer(embedding_model)
    return ChunkIndex(index, chunks, embedder)


# ---------------------------------------------------------------------------
# CLI helper — build the index from the command line
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import yaml

    cfg_path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    ci = build_index(
        dataset_path=cfg["dataset_path"],
        embedding_model=cfg.get("embedding_model", "all-MiniLM-L6-v2"),
        index_dir=cfg.get("index_path", "index/crag_index"),
        limit=None,  # set a number here for quick testing, e.g. 50
    )
    # Quick sanity check
    test_q = "Who directed Inception?"
    emb = ci.embed_text(test_q)
    results = ci.retrieve(emb, top_k=3)
    print(f"\nTest query: {test_q}")
    for i, (chunk, score) in enumerate(results):
        print(f"  [{i+1}] score={score:.4f}  {chunk[:120]}…")
