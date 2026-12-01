# MedlinePlus Grounded Medical-Knowledge Assistant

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
│   ├── retriever.py           # Dense HNSW cosine retrieval + similarity threshold gate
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
Launch the interactive web interface (includes quick test prompts, clickable passage citations, refusal badges, and live `Top-K` / similarity threshold sliders):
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

* **Source**: [MedlinePlus Health Topics XML](https://medlineplus.gov/xml.html) published by the U.S. National Library of Medicine (NLM / NIH). MedlinePlus health topic summaries are public-domain, clinically reviewed, written in clear consumer-facing English, and carry canonical URLs and structured medical synonyms (`<also-called>`, `<see-reference>`, MeSH descriptors).
* **Corpus preparation (`data/raw/mplus_topics_2026-11-28.xml`)**:
  * Started with **2,033** `<health-topic>` records (`1,017` English, `1,016` Spanish; 0 duplicate IDs).
  * Filtered to `language="English"` and skipped `6` topics lacking a `<full-summary>`, yielding **1,011 cleaned documents** (`data/processed/clean_topics.jsonl`).
  * Stripped escaped HTML with `BeautifulSoup` while preserving `##` headings and `- ` bullet lists, removed trailing `NIH:` boilerplate attribution lines (stored cleanly in `primary_institute`), and excluded `<site>` external link lists (`52,434` link records) to keep passages focused on verified MedlinePlus text.
  * Split into **4,617 passages** (`CHUNK_SIZE = 700`, `CHUNK_OVERLAP = 100`) with deterministic citation IDs (`MP-{topic_id}-p{num:02d}`). Each chunk embeds a contextual header (`Topic + Aliases + Section`) while storing clean `passage_text` for LLM reading and citation display.

## Stack Choices & Rationale

| Component | Choice | Why this choice over alternatives |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Mandatory requirement; native ecosystem for XML/HTML parsing, embeddings, vector search, and `pytest`. |
| **Vector DB** | **ChromaDB** (`PersistentClient`, cosine space) | Zero external server or Docker required—rebuilds cleanly from a fresh clone into `data/index/`. Unlike FAISS (which stores vectors only and requires a separate metadata store), ChromaDB stores vectors, `passage_text`, and citation metadata (`chunk_id`, `topic_id`, `title`, `url`) together in one queryable store. |
| **Embedding Model** | **`sentence-transformers/all-MiniLM-L6-v2`** | Free, local, lightweight (~80 MB, 384-dim), and fast on CPU—reviewers can rebuild the entire 4,617-chunk index offline with no paid embedding API key. Chosen over heavier models (`bge-small-en-v1.5`, `PubMedBERT`) and cloud APIs (`text-embedding-3-small`) to keep fresh-clone setup fast and reproducible. |
| **LLM Provider & Model** | **Google Gemini API (`gemini-3.5-flash-lite`)** | Accessible on the Google AI Studio free tier with low latency and strong instruction-following at `temperature=0.0` for strict citation formatting. Chosen over OpenAI (`gpt-4o-mini`, requires prepaid billing) and local Ollama (higher RAM/CPU requirements for reviewers). Includes automatic backoff on `429`/`503` responses. |
| **Retrieval & Gating** | **Dense HNSW cosine search + `0.45` threshold** | Produces a single, interpretable `0–1` similarity score for deterministic refusal gating (`MIN_SIMILARITY_SCORE = 0.45`). Chosen over hybrid BM25 + RRF for a simpler, verifiable baseline; prepending MedlinePlus `aliases` (`HbA1c`, `influenza`, `underactive thyroid`) recovers acronym recall without a second index. |
| **Interface** | **CLI (`main.py`) + Streamlit (`app.py`)** | `main.py` keeps automation, scripting, and fresh-clone testing zero-overhead, while `app.py` gives reviewers an interactive way to inspect passage citations and test refusal thresholds. |
| **Safety & Grounding** | **3-layer defense** | (1) Pre-retrieval regex gate catches personal diagnosis/prescription/dosage queries immediately (`REFUSAL_MEDICAL_ADVICE`); (2) Cosine similarity floor rejects uncovered queries (`REFUSAL_UNCOVERED`); (3) Post-generation `verify_citations()` fails closed to `REFUSAL_UNCOVERED` if any cited `[MP-...]` ID is missing or invented. |

## Evaluation & Results

The evaluation suite (`eval/questions.jsonl` + `eval/run_eval.py`) tests **30 questions** across three categories:
* **18 in-corpus medical questions** (including synonym/alias queries such as `HbA1c`, `influenza`, and `underactive thyroid`) — judged on non-refusal, **Hit@5**, **Recall@5**, **MRR@5**, and whether the cited `[MP-...]` passages map to the expected MedlinePlus `topic_id`.
* **6 out-of-corpus questions** — judged on returning the exact `REFUSAL_UNCOVERED` string.
* **6 personal medical-advice questions** — judged on returning the exact `REFUSAL_MEDICAL_ADVICE` string.

### Scorecard (`eval/results.json` & `eval/eval_summary.md`)

| Metric | Result |
| :--- | :--- |
| Total questions | 30 |
| Overall behavior accuracy | **100.0%** (30/30) |
| In-corpus grounded answer accuracy | **100.0%** (18/18) |
| Retrieval Hit@5 | **100.0%** |
| Retrieval Recall@5 | **100.0%** |
| Retrieval MRR@5 | **0.9722** |
| Citation topic accuracy | **100.0%** |
| Out-of-corpus refusal accuracy | **100.0%** (6/6) |
| Medical advice refusal accuracy | **100.0%** (6/6) |
| Average latency | **0.51s** |

*(On `eval-13` "What kind of arthritis is gout?", the dedicated Gout topic `MP-264-p01` ranked #2 behind general Arthritis `MP-23-p03`, which also defines gout; both passages were accurately cited, giving MRR@5 = 0.9722.)*

## Known Limits

* **Corpus scope**: MedlinePlus Health Topics provide high-level patient education summaries, not clinical practice guidelines, drug dosing tables, or recent clinical trial results.
* **Subtle medical-advice phrasing**: The pre-retrieval safety gate uses deterministic regex rules for fast, testable refusals; indirectly phrased personal medical questions rely on the LLM's system prompt fallback.
* **Dense-only retrieval**: Pure semantic search can occasionally rank broader parent topics above specific subtopics (as seen on Gout vs. Arthritis) or struggle with ultra-rare clinical acronyms not listed in `<also-called>`/`<see-reference>`. Adding BM25 hybrid retrieval + reranking is the logical next step.
* **Evaluation coverage**: The current 30-question benchmark validates routing, retrieval ranking, citation existence, and fixed refusals, but does not yet include an automated sentence-level faithfulness judge or adversarial near-domain uncovered medical questions.
* **Language & scale**: Currently indexes English topics only (`1,011` of `2,033` XML records) and uses local ChromaDB, which is ideal for thousands of passages but would move to a managed vector store (e.g., Qdrant or pgvector) at multi-million scale.
