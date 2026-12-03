# MedlinePlus Grounded Medical-Knowledge Assistant

**Live Demo:** [Try the deployed Streamlit App](https://medlineplus-grounded-medical-knowledge-assistant-ehf7wumle7rjw.streamlit.app/)

A Python retrieval-augmented generation (RAG) assistant that answers general medical-knowledge questions strictly from **MedlinePlus Health Topics** summaries, attaches verifiable **passage-level citations**, and returns **fixed, testable refusals** when a question is unsupported by the corpus or requests personal medical diagnosis/treatment advice.

## Project Structure

```text
medical_rag_project/
├── .env.example               # Environment variable template (no secrets committed)
├── .gitignore                 # Excludes .env, virtualenvs, and data/index/
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation, stack rationale, evaluation, and limits
├── main.py                    # CLI entry point: build, ask, chat
├── app.py                     # Streamlit web UI with citations and threshold sliders
├── data/
│   ├── raw/
│   │   └── mplus_topics_2026-11-28.xml  # Included MedlinePlus XML snapshot
│   ├── processed/
│   │   ├── clean_topics.jsonl           # Included cleaned English topics (1,011 docs)
│   │   └── chunks.jsonl                 # Included citable passages (4,617 chunks)
│   └── index/                           # Persistent ChromaDB index (gitignored, built locally)
├── src/
│   ├── config.py              # Paths, model settings, thresholds, fixed refusal strings
│   ├── preprocess.py          # Stream-parses XML, cleans HTML, extracts metadata
│   ├── chunker.py             # Section-aware chunking with stable MP-{id}-p{nn} IDs
│   ├── indexer.py             # Embeds chunks and builds ChromaDB cosine index
│   ├── retriever.py           # Hybrid Dense (ChromaDB) + BM25 retrieval fused via RRF
│   ├── generator.py           # Gemini grounded generation + fail-closed citation verifier
│   └── pipeline.py            # Pre-retrieval medical advice gate + end-to-end ask()
├── eval/
│   ├── questions.jsonl        # 30-question benchmark (in-corpus, aliases, refusals)
│   ├── run_eval.py            # Evaluation runner computing Hit@5, Recall@5, MRR@5, accuracy
│   ├── results.json           # Per-question outputs, cited IDs, and latencies
│   └── eval_summary.md        # Human-readable scorecard
└── tests/
    └── test_assistant.py      # Fast offline pytest suite (no API key required)
```

## Setup (Fresh Clone)

Requires **Python 3.10+**. Both the raw MedlinePlus XML (`data/raw/`) and the preprocessed corpus (`data/processed/`) are included in this repository so no external data download is required.

1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Google AI Studio API key:
   ```env
   GEMINI_API_KEY=your-gemini-api-key-here
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   ```

3. **Build the local ChromaDB vector index:**
   ```bash
   # Fast path: build data/index/ directly from the included data/processed/chunks.jsonl
   python -m src.indexer

   # Or rebuild everything end-to-end from data/raw/mplus_topics_2026-11-28.xml:
   python main.py build
   ```

## How to Run

### Option 1: Run the Streamlit Web App
You can try the hosted app directly here: **[MedlinePlus Grounded Assistant Live Demo](https://medlineplus-grounded-medical-knowledge-assistant-ehf7wumle7rjw.streamlit.app/)**

Or launch the interactive web interface locally (includes quick test prompts, clickable passage citations, refusal badges, live `Top-K` and cosine-similarity threshold sliders, and a **Retrieved Passages Debug** panel displaying per-passage `RRF`, `dense`, and `BM25` scores):
```bash
streamlit run app.py
```

### Option 2: Run from the Terminal (CLI)
Ask a single question (add `--show-passages` to print full retrieved text and similarity scores):
```bash
python main.py ask "What is a normal A1C level?"
python main.py ask "What is a normal A1C level?" --show-passages
```

Or start an interactive terminal chat session (loads the embedding model once):
```bash
python main.py chat
```

### Run Unit Tests & Evaluation Suite
```bash
# Fast offline unit tests (no API calls required)
python -m pytest -v

# Full 30-question benchmark -> writes eval/results.json and eval/eval_summary.md
python -m eval.run_eval
```

## Data Source & Preprocessing

* **Source**: [MedlinePlus Health Topics XML](https://www.google.com/search?q=https%3A%2F%2Fmedlineplus.gov%2Fxml.html) published by the U.S. National Library of Medicine (NLM / NIH). MedlinePlus health topic summaries are public-domain, clinically reviewed, written in clear consumer-facing English, and carry canonical URLs and structured medical synonyms (`<also-called>`, `<see-reference>`, MeSH descriptors).
* **Corpus preparation (`data/raw/mplus_topics_2026-11-28.xml`)**:
  * Started with **2,033** `<health-topic>` records (`1,017` English, `1,016` Spanish; 0 duplicate IDs).
  * Filtered to `language="English"` and skipped `6` topics lacking a `<full-summary>`, yielding **1,011 cleaned documents** (`data/processed/clean_topics.jsonl`).
  * Stripped escaped HTML with `BeautifulSoup` while preserving `##` headings and `- ` bullet lists, removed trailing `NIH:` boilerplate attribution lines (stored cleanly in `primary_institute`), and excluded `<site>` external link lists (`52,434` link records) to keep passages focused on verified MedlinePlus text.
  * Split into **4,617 passages** (`CHUNK_SIZE = 700`, `CHUNK_OVERLAP = 100`) with deterministic citation IDs (`MP-{topic_id}-p{num:02d}`). Each chunk embeds a contextual header (`Topic + Aliases + Section`) while storing clean `passage_text` for LLM reading and citation display.

## How Retrieval Works (In Detail)

Before retrieval runs, `src/pipeline.py` checks for empty queries and applies a fast, deterministic pre-retrieval safety gate (`is_personal_medical_advice`) to catch personal diagnosis, prescription, or dosage questions (`REFUSAL_MEDICAL_ADVICE`) without touching the index or LLM.

For general medical-knowledge queries, `src/retriever.py` executes a 4-stage hybrid retrieval funnel:

```text
User Query
   ├──► 1. Dense Search (ChromaDB HNSW, cosine)  ──► Top 20 candidates (0.0–1.0 similarity)
   │        └─ Refusal Gate: top score < 0.45?  YES ──► Return [] (REFUSAL_UNCOVERED)
   ├──► 2. Lexical Search (BM25Okapi)            ──► Top 20 exact-term candidates
   └──► 3. Reciprocal Rank Fusion (rrf_k = 60)   ──► Merge rankings ──► Final Top-K (5) passages
```

1. **Dense Semantic Search (ChromaDB HNSW)**:
   * The query is encoded into an L2-normalized 384-dimensional vector using `sentence-transformers/all-MiniLM-L6-v2`.
   * ChromaDB searches its persistent HNSW index (`hnsw:space = cosine`) for a wide candidate pool (`candidate_k = max(top_k * 4, 20)` = 20 passages) and converts cosine distance to cosine similarity (`similarity = 1 - distance`).
   * Because each indexed chunk's `embedding_text` prepends `Topic + Aliases + Section`, semantic search matches both plain-language paraphrases (*"3-month blood sugar test"*) and clinical aliases (*"HbA1c"*, *"underactive thyroid"*).
2. **Out-of-Corpus Refusal Gate (`MIN_SIMILARITY_SCORE = 0.45`)**:
   * The retriever checks the highest dense cosine similarity score. If even the #1 passage falls below `0.45`, retrieval stops immediately and returns `[]`, causing `pipeline.py` to return the exact `REFUSAL_UNCOVERED` string with zero LLM calls.
   * Gating on dense cosine similarity (rather than BM25 or RRF scores) prevents common stop words in off-topic questions from bypassing the refusal gate.
3. **Lexical Keyword Search (`BM25Okapi`)**:
   * At startup, `MedlinePlusRetriever` builds an in-memory `BM25Okapi` index over all `4,617` chunks from `data/processed/chunks.jsonl` using a lowercase alphanumeric tokenizer (`[a-z0-9]+`) that preserves medical acronyms and numbers (`a1c`, `hba1c`, `copd`).
   * For queries that pass the dense refusal gate, BM25 retrieves the top `candidate_k = 20` keyword-matched chunks.
4. **Reciprocal Rank Fusion (`rrf_k = 60`) & Final Selection**:
   * Because dense cosine similarity (`0–1`) and BM25 scores (`0–∞`) live on incompatible scales, RRF ignores raw score magnitudes and combines each candidate's rank across both lists:
     $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{bm25}}(d)}$$
   * The smoothing constant `rrf_k = 60` dampens single-retriever outliers so passages that both semantic and keyword search agree on rank highest.
   * The top `TOP_K = 5` fused passages—each carrying `chunk_id`, `topic_id`, `title`, `section`, `url`, `passage_text`, `score` (dense cosine), `bm25_score`, and `rrf_score`—are passed to `src/generator.py` for grounded generation and deterministic `[MP-...]` citation verification.

## Stack Choices & Rationale

| Component | Choice | Why this choice over alternatives |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Mandatory requirement; native ecosystem for XML/HTML parsing, embeddings, vector search, and `pytest`. |
| **Vector DB** | **ChromaDB** (`PersistentClient`, cosine space) | Zero external server or Docker required—rebuilds cleanly from a fresh clone into `data/index/`. Unlike FAISS (which stores vectors only and requires a separate metadata store), ChromaDB stores vectors, `passage_text`, and citation metadata (`chunk_id`, `topic_id`, `title`, `url`) together in one queryable store. |
| **Embedding Model** | **`sentence-transformers/all-MiniLM-L6-v2`** | Free, local, lightweight (~80 MB, 384-dim), and fast on CPU—reviewers can rebuild the entire 4,617-chunk index offline with no paid embedding API key. Chosen over heavier models (`bge-small-en-v1.5`, `PubMedBERT`) and cloud APIs (`text-embedding-3-small`) to keep fresh-clone setup fast and reproducible. |
| **Lexical Search** | **`rank-bm25` (`BM25Okapi`) + RRF (`k=60`)** | Lightweight pure-Python BM25 built in-memory from `chunks.jsonl` (~0.3s startup) with no second persisted index to sync. Benchmarked directly against dense-only retrieval below. |
| **LLM Provider & Model** | **Google Gemini API (`gemini-3.5-flash-lite`)** | Accessible on the Google AI Studio free tier with low latency and strong instruction-following at `temperature=0.0` for strict citation formatting. Chosen over OpenAI (`gpt-4o-mini`, requires prepaid billing) and local Ollama (higher RAM/CPU requirements for reviewers). Includes automatic backoff on `429`/`503` responses. |
| **Interface** | **CLI (`main.py`) + Streamlit (`app.py`)** | `main.py` keeps automation, scripting, and fresh-clone testing zero-overhead, while `app.py` gives reviewers an interactive way to inspect passage citations and test refusal thresholds. |
| **Safety & Grounding** | **3-layer defense** | (1) Pre-retrieval regex gate catches personal diagnosis/prescription/dosage queries immediately (`REFUSAL_MEDICAL_ADVICE`); (2) Dense cosine similarity floor rejects uncovered queries (`REFUSAL_UNCOVERED`); (3) Post-generation `verify_citations()` fails closed to `REFUSAL_UNCOVERED` if any cited `[MP-...]` ID is missing or invented. |

## Evaluation & Results

The evaluation suite (`eval/questions.jsonl` + `eval/run_eval.py`) tests **30 questions** across three categories:
* **18 in-corpus medical questions** (including synonym/alias queries such as `HbA1c`, `influenza`, and `underactive thyroid`) — judged on non-refusal, **Hit@5**, **Recall@5**, **MRR@5**, and whether the cited `[MP-...]` passages map to the expected MedlinePlus `topic_id`.
* **6 out-of-corpus questions** — judged on returning the exact `REFUSAL_UNCOVERED` string (0 LLM calls).
* **6 personal medical-advice questions** — judged on returning the exact `REFUSAL_MEDICAL_ADVICE` string (0 LLM calls).

### Retrieval Experiment: Dense-Only vs. Hybrid (Equal-Weight RRF)

Both retrieval configurations were evaluated on the same 30-question benchmark (`eval/results.json` & `eval/eval_summary.md`):

| Metric | Dense-Only (ChromaDB) | Hybrid (Dense + BM25, Equal-Weight RRF) |
| :--- | :---: | :---: |
| Total questions | 30 | 30 |
| Overall behavior accuracy | **100.0%** (30/30) | **100.0%** (30/30) |
| In-corpus grounded answer accuracy | **100.0%** (18/18) | **100.0%** (18/18) |
| Retrieval Hit@5 | **100.0%** | **100.0%** |
| Retrieval Recall@5 | **100.0%** | **100.0%** |
| Retrieval MRR@5 | **0.9722** | 0.9000 |
| Citation topic accuracy | **100.0%** (18/18) | 94.4% (17/18) |
| Out-of-corpus refusal accuracy | **100.0%** (6/6) | **100.0%** (6/6) |
| Medical advice refusal accuracy | **100.0%** (6/6) | **100.0%** (6/6) |
| Average latency | **0.51s** | 0.56s |

**Key finding from the A/B experiment**: Because `embedding_text` already includes MedlinePlus `aliases`, dense semantic search alone achieved `0.9722 MRR@5` and `100%` primary-topic citation accuracy. Adding equal-weight BM25 without question-word filtering slightly lowered `MRR@5` (`0.9000`) and shifted one citation (`17/18 = 94.4%`) to a related secondary topic when generic query words matched across multiple articles. Weighted RRF (favoring dense scores) or adding a cross-encoder reranker is the clear next tuning step.

## Known Limits

* **Corpus scope**: MedlinePlus Health Topics provide high-level patient education summaries, not clinical practice guidelines, drug dosing tables, or recent clinical trial results.
* **Subtle medical-advice phrasing**: The pre-retrieval safety gate uses deterministic regex rules for fast, testable refusals; indirectly phrased personal medical questions rely on the LLM's system prompt fallback.
* **Unweighted BM25 noise**: Equal-weight RRF can over-reward generic question words across related health topics (reducing `MRR@5` from `0.9722` to `0.9000` in our A/B test). Filtering query stop words inside BM25 only, tuning dense/BM25 weights, or adding a lightweight cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) would improve rank-1 precision.
* **Evaluation coverage**: The current 30-question benchmark validates routing, retrieval ranking (`Hit@5`, `Recall@5`, `MRR@5`), citation existence, and fixed refusals, but does not yet include an automated sentence-level faithfulness judge or adversarial near-domain uncovered medical questions.
* **Language & scale**: Currently indexes English topics only (`1,011` of `2,033` XML records) and uses local ChromaDB + in-memory BM25, which is ideal for thousands of passages but would move to a managed hybrid search engine (e.g., Qdrant or Elasticsearch) at multi-million scale.