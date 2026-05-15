"""
Run all 4 pipelines on the dev set (or a subset), compute accuracy per pipeline, print or save results.
Do not remove or rename this file.
"""

import sys
import json
import time
from pathlib import Path

import yaml

# Ensure project root is on sys.path so 'from src.…' imports work
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus import build_index, load_index
from src.data_loader import load_examples
from src.evaluation import is_correct, compute_accuracy
from src.pipelines import rag_fusion, hyde, crag, graph_rag


# ---------------------------------------------------------------------------

def main():
    # ---- Load config ----
    cfg_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_path = cfg["dataset_path"]
    embedding_model = cfg.get("embedding_model", "all-MiniLM-L6-v2")
    index_dir = cfg.get("index_path", "index/crag_index")
    model = cfg.get("generation_model", "gemini-2.0-flash")
    top_k = cfg.get("top_k", 10)

    # ---- Build or load index ----
    index_dir_path = PROJECT_ROOT / index_dir
    if (index_dir_path / "faiss.index").exists():
        print("Loading existing index …")
        index = load_index(str(index_dir_path), embedding_model)
    else:
        print("Building index from scratch (first run) …")
        index = build_index(dataset_path, embedding_model, str(index_dir_path))

    # ---- Load evaluation examples ----
    EVAL_LIMIT = 50  # ← increase for full eval (e.g. 100 or None for all)
    examples = list(load_examples(dataset_path, limit=EVAL_LIMIT))
    print(f"\nEvaluating on {len(examples)} examples, top_k={top_k}\n")

    pipelines = {
        "RAG Fusion": rag_fusion,
        "HyDE": hyde,
        "CRAG": crag,
        "Graph RAG": graph_rag,
    }

    all_results = {name: [] for name in pipelines}

    for i, ex in enumerate(examples):
        query = ex["query"]
        answer = ex["answer"]
        alt_ans = ex["alt_ans"]
        print(f"[{i+1}/{len(examples)}] Q: {query[:80]}…")

        for name, pipeline in pipelines.items():
            try:
                out = pipeline.run(query, index, top_k=top_k, model=model)
                prediction = out.get("answer", "")
            except Exception as e:
                print(f"  ⚠ {name} error: {e}")
                prediction = ""

            correct = is_correct(prediction, answer, alt_ans)
            all_results[name].append({
                "query": query,
                "answer": answer,
                "alt_ans": alt_ans,
                "prediction": prediction,
                "correct": correct,
            })
            status = "✓" if correct else "✗"
            print(f"  {name}: {status}  pred={prediction[:60]}…")

        print()

    # ---- Print summary ----
    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for name in pipelines:
        acc = compute_accuracy(all_results[name])
        correct_count = sum(1 for r in all_results[name] if r["correct"])
        print(f"  {name:15s}  accuracy = {acc:.1%}  ({correct_count}/{len(all_results[name])})")
    print("=" * 60)

    # ---- Save detailed results ----
    results_path = PROJECT_ROOT / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to {results_path}")


if __name__ == "__main__":
    main()
