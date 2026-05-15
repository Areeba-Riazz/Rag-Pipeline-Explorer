"""
Flask backend for the RAG frontend.
Loads the FAISS index at startup and exposes API endpoints
for the React UI to call.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from flask import Flask, jsonify, request
from flask_cors import CORS

from src.corpus import build_index, load_index
from src.data_loader import load_examples
from src.pipelines import rag_fusion, hyde, crag, graph_rag

app = Flask(__name__)
CORS(app)  # Allow frontend (localhost:5173) to call this

# ---------------------------------------------------------------------------
# Global state — loaded once at startup
# ---------------------------------------------------------------------------
index = None
cfg = None
sample_queries: list = []

PIPELINES = {
    "rag_fusion": rag_fusion,
    "hyde": hyde,
    "crag": crag,
    "graph_rag": graph_rag,
}


def _load_resources():
    global index, cfg, sample_queries

    cfg_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    embedding_model = cfg.get("embedding_model", "all-MiniLM-L6-v2")
    index_dir = PROJECT_ROOT / cfg.get("index_path", "index/crag_index")

    if (index_dir / "faiss.index").exists():
        print("[backend] Loading existing index …")
        index = load_index(str(index_dir), embedding_model)
    else:
        print("[backend] Building index from scratch …")
        index = build_index(
            cfg["dataset_path"],
            embedding_model,
            str(index_dir),
        )

    # Grab some sample queries from the dataset for the frontend dropdown
    for ex in load_examples(cfg["dataset_path"], limit=20):
        sample_queries.append({
            "query": ex["query"],
            "domain": ex.get("domain", ""),
            "question_type": ex.get("question_type", ""),
        })


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "index_loaded": index is not None})


@app.route("/api/samples", methods=["GET"])
def get_samples():
    return jsonify(sample_queries)


@app.route("/api/query", methods=["POST"])
def run_query():
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    pipeline_name = data.get("pipeline", "rag_fusion").lower().replace(" ", "_")
    top_k = data.get("top_k", cfg.get("top_k", 5))
    model = cfg.get("generation_model", "gemini-2.0-flash")

    if not query:
        return jsonify({"error": "query is required"}), 400

    pipeline = PIPELINES.get(pipeline_name)
    if pipeline is None:
        return jsonify({
            "error": f"Unknown pipeline: {pipeline_name}. "
                     f"Choose from: {list(PIPELINES.keys())}"
        }), 400

    try:
        result = pipeline.run(query, index, top_k=top_k, model=model)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # Normalise the response shape
    response = {
        "query": query,
        "pipeline": pipeline_name,
        "answer": result.get("answer", ""),
        "ranked_passages": [
            {"text": chunk, "score": round(score, 4)}
            for chunk, score in result.get("ranked_passages", [])
        ],
    }
    # Pipeline-specific extras
    if "confidence" in result:
        response["confidence"] = result["confidence"]
    if "hypothetical_doc" in result:
        response["hypothetical_doc"] = result["hypothetical_doc"]
    if "query_variants" in result:
        response["query_variants"] = result["query_variants"]

    return jsonify(response)


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _load_resources()
    print("[backend] Starting Flask server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
