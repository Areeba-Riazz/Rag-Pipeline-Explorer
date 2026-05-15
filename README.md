<div align="center">

# 🔍 RAG Pipeline Explorer

**A comparative study of four advanced Retrieval-Augmented Generation strategies on real-world noisy web data.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white)](https://python.org)
[![React](https://img.shields.io/badge/React-18-61dafb?logo=react&logoColor=black)](https://react.dev)
[![Flask](https://img.shields.io/badge/Flask-API-000000?logo=flask)](https://flask.palletsprojects.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-blue)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-Academic-lightgrey)](./ASSIGNMENT.md)

</div>

---

## 📖 Overview

RAG Pipeline Explorer implements and benchmarks **four advanced RAG strategies** over the [CRAG benchmark dataset](https://github.com/facebookresearch/CRAG) — a challenging, real-world QA corpus of noisy web search results spanning finance, sports, movies, music, and open-domain topics.

The project includes:
- A **global FAISS vector index** built from all `page_snippet` passages in the dataset
- **Four RAG pipelines**, each with a distinct retrieval/generation strategy
- A **Flask REST API** that serves pipeline results
- A **React + Vite UI** for interactively comparing pipeline outputs
- A **batch evaluation script** that computes per-pipeline accuracy

---

## 🚀 Pipelines Implemented

| Pipeline | Strategy | Key Idea |
|---|---|---|
| **RAG Fusion** | Multi-query + RRF | Generates 4 query variants via LLM, retrieves for each, merges rankings with Reciprocal Rank Fusion |
| **HyDE** | Hypothetical Document Embedding | Asks the LLM to write a hypothetical answer passage, then retrieves by similarity to *that* |
| **CRAG** | Corrective RAG | Assesses retrieval confidence (HIGH/LOW) with an LLM judge; falls back to parametric knowledge if confidence is low |
| **Graph RAG** | Graph-Augmented Retrieval | Builds an entity–chunk graph; spreads retrieval to graph-adjacent chunks for multi-hop coverage |

---

## 📊 Evaluation Results

Results on a **10-example** sample from the CRAG dev set:

| Pipeline | Correct | Accuracy |
|---|---|---|
| **HyDE** | 2 / 10 | **20.0%** |
| **CRAG** | 1 / 10 | 10.0% |
| **RAG Fusion** | 1 / 10 | 10.0% |
| **Graph RAG** | 1 / 10 | 10.0% |

> **Note:** Results are on a very small sample (10 examples). Accuracy is expected to improve with the full dataset evaluation (`EVAL_LIMIT = None` in `run_evaluation.py`). The CRAG dataset contains many "real-time" and "fast-changing" questions that are inherently hard for static retrieval indexes.

---

## 🏗️ Project Structure

```
.
├── backend/
│   └── app.py                  # Flask REST API (serves all 4 pipelines)
├── config/
│   ├── config.example.yaml     # Template — copy to config.yaml and fill in
│   └── config.yaml             # ← your local config (gitignored)
├── dataset/                    # ← place CRAG .jsonl here (gitignored, ~5GB)
├── docs/
│   └── dataset.md              # CRAG data schema reference
├── frontend/
│   ├── src/
│   │   ├── App.jsx             # Main React UI component
│   │   └── main.jsx            # Vite entry point
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── index/                      # ← FAISS index saved here after first build (gitignored)
│   └── crag_index/
│       ├── faiss.index
│       └── chunks.pkl
├── src/
│   ├── __init__.py
│   ├── corpus.py               # Build/load FAISS index
│   ├── data_loader.py          # Load & stream CRAG JSONL
│   ├── evaluation.py           # Accuracy metric (normalised substring match)
│   ├── generation.py           # LLM calls (Gemini / Groq)
│   ├── retrieval.py            # Vector retrieval helpers
│   └── pipelines/
│       ├── __init__.py
│       ├── crag.py             # CRAG pipeline
│       ├── graph_rag.py        # Graph RAG pipeline
│       ├── hyde.py             # HyDE pipeline
│       └── rag_fusion.py       # RAG Fusion pipeline
├── run_evaluation.py           # Batch evaluation runner
├── requirements.txt
├── .env                        # ← your API keys (gitignored)
├── .gitignore
└── ASSIGNMENT.md               # Original assignment specification
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python **3.9+**
- Node.js **18+** (for the React frontend)
- A free [Google Gemini API key](https://aistudio.google.com/app/apikey) **or** a free [Groq API key](https://console.groq.com/)

---

### 1. Clone the Repository

```bash
git clone https://github.com/areeba-riazz/rag-pipeline-explorer.git
cd rag-pipeline-explorer
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure

Copy the example config and fill in your values:

```bash
cp config/config.example.yaml config/config.yaml
```

Edit `config/config.yaml`:

```yaml
dataset_path: "dataset/crag_task_1_and_2_dev_v4.jsonl"
embedding_model: "all-MiniLM-L6-v2"
generation_model: "gemini-2.0-flash"   # or a Groq model name
top_k: 5
index_path: "index/crag_index"
```

Create a `.env` file in the project root:

```env
# For Gemini (recommended — free tier)
GEMINI_API_KEY=your_gemini_api_key_here

# For Groq (alternative free LLM)
GROQ_API_KEY=your_groq_api_key_here
```

> ⚠️ **Do NOT use an OpenAI key.** Only Gemini and Groq are supported.

### 4. Download the Dataset

The CRAG dataset is ~5GB and is excluded from this repository.

```bash
# Download the compressed dataset
curl -L -o dataset/crag_task_1_and_2_dev_v4.jsonl.bz2 \
  "https://github.com/facebookresearch/CRAG/raw/refs/heads/main/data/crag_task_1_and_2_dev_v4.jsonl.bz2"

# Decompress (Linux/macOS)
bzip2 -d dataset/crag_task_1_and_2_dev_v4.jsonl.bz2

# On Windows, use 7-Zip to extract the .bz2 file into the dataset/ folder
```

The final file should be at: `dataset/crag_task_1_and_2_dev_v4.jsonl`

### 5. Build the FAISS Index

The index is built automatically on the first run of either the evaluation script or the backend. To build it explicitly:

```bash
python -m src.corpus
```

This may take **10–30 minutes** on the full dataset. The result is saved to `index/crag_index/` and reused on subsequent runs.

### 6. Install Frontend Dependencies

```bash
cd frontend
npm install
```

---

## ▶️ Running the Project

### Option A: Interactive UI (Recommended)

**Start the Flask backend** (from project root):

```bash
python backend/app.py
```

**Start the React frontend** (in a second terminal):

```bash
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser. You can:
- Type any question or choose a sample from the dataset dropdown
- Select a pipeline (RAG Fusion, HyDE, CRAG, Graph RAG)
- See the generated answer, retrieved passages, and pipeline-specific outputs (confidence score, hypothetical doc, query variants)

### Option B: Batch Evaluation

Run all 4 pipelines on a subset of the dataset and compute accuracy:

```bash
python run_evaluation.py
```

Results are printed to the console and saved to `evaluation_results.json`.

To evaluate on more examples, edit `run_evaluation.py`:

```python
EVAL_LIMIT = 100   # or None for the full dataset
```

---

## 🔌 API Reference

The Flask backend exposes the following endpoints on `http://localhost:5000`:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check — returns `{"status": "ok"}` |
| `GET` | `/api/samples` | Returns 20 sample queries from the dataset |
| `POST` | `/api/query` | Run a pipeline on a query |

### POST `/api/query`

**Request body:**
```json
{
  "query": "Who directed Inception?",
  "pipeline": "rag_fusion",
  "top_k": 5
}
```

**Supported pipeline values:** `rag_fusion`, `hyde`, `crag`, `graph_rag`

**Response:**
```json
{
  "query": "Who directed Inception?",
  "pipeline": "rag_fusion",
  "answer": "Christopher Nolan directed Inception.",
  "ranked_passages": [
    { "text": "...", "score": 0.8821 }
  ],
  "query_variants": ["...", "..."],   // RAG Fusion only
  "hypothetical_doc": "...",          // HyDE only
  "confidence": "HIGH"                // CRAG only
}
```

---

## 🧠 Pipeline Details

### RAG Fusion
Uses the LLM to generate 4 alternative phrasings of the user query. Retrieves the top-K chunks for each variant, then merges all ranked lists using **Reciprocal Rank Fusion (RRF)** — a score-agnostic rank aggregation method. Generates the final answer from the top fused chunks.

### HyDE (Hypothetical Document Embeddings)
Prompts the LLM to write a short, Wikipedia-style passage that *would* answer the query. This hypothetical document is embedded and used for retrieval — bridging the vocabulary gap between sparse queries and dense documents. The final answer is then generated from the *actual* retrieved chunks.

### CRAG (Corrective RAG)
After standard vector retrieval, an LLM judge evaluates whether the retrieved passages are relevant enough to answer the query (`HIGH` or `LOW` confidence). If `HIGH`, it generates with citations from retrieved passages. If `LOW`, it falls back to the LLM's parametric knowledge with a disclaimer.

### Graph RAG
Builds a lightweight entity–chunk bipartite graph at runtime (sampling 2000 chunks for performance). Retrieval starts with vector similarity, then spreads to graph-adjacent chunks via entity links — useful for multi-hop questions where relevant information is distributed across multiple passages.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Vector Index** | FAISS (`IndexFlatIP` — cosine similarity) |
| **LLM** | Google Gemini (free tier) or Groq (free tier) |
| **Graph** | NetworkX |
| **Backend API** | Flask + Flask-CORS |
| **Frontend** | React 18 + Vite |
| **Dataset** | CRAG Task 1 & 2 Dev v4 (Meta Research) |

---

## 📋 Requirements

See [`requirements.txt`](./requirements.txt). Key packages:

```
sentence-transformers   # Embedding model
faiss-cpu               # Vector similarity search
google-genai            # Gemini LLM API
groq                    # Groq LLM API (optional alternative)
flask / flask-cors      # REST API
networkx                # Graph RAG
pyyaml / python-dotenv  # Config & secrets
tqdm                    # Progress bars
```

---

## 🤝 Contributing

This is an academic project. If you are a student working on a similar assignment, please do your own implementation — do not copy this code.

---

## 📄 License

Academic use only. Dataset © Meta Research / CRAG authors. See [ASSIGNMENT.md](./ASSIGNMENT.md) for the original problem statement.
