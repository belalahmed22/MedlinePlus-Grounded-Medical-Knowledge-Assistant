"""Streamlit web UI for the MedlinePlus Grounded Medical-Knowledge Assistant."""

import html
import os
import chromadb
import streamlit as st

from src import config
from src.indexer import build_index
from src.retriever import MedlinePlusRetriever
from src.generator import GroundedGenerator
from src.pipeline import GroundedAssistant

st.set_page_config(
    page_title="MedlinePlus Grounded Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Layout container spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 980px;
    }

    /* Hero header card */
    .hero-card {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(20, 184, 166, 0.08));
        border: 1px solid rgba(20, 184, 166, 0.30);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.85;
        margin: 0 0 0.9rem 0;
        line-height: 1.5;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .pill-badge {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        background: rgba(20, 184, 166, 0.14);
        border: 1px solid rgba(20, 184, 166, 0.35);
        color: #2dd4bf;
    }

    /* Sidebar info card */
    .sidebar-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.84rem;
        line-height: 1.65;
    }
    .sidebar-label {
        opacity: 0.68;
        font-weight: 500;
    }

    /* Chat message polish */
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        background: rgba(255, 255, 255, 0.02);
    }

    /* Refusal card */
    .refusal-card {
        background: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.38);
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin: 0.25rem 0 0.6rem 0;
    }
    .refusal-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #fbbf24;
        margin-bottom: 0.35rem;
    }
    .refusal-text {
        margin: 0;
        font-size: 0.94rem;
        line-height: 1.5;
    }

    /* Citation card */
    .citation-card {
        background: rgba(15, 23, 42, 0.35);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-left: 3px solid #14b8a6;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.65rem;
    }
    .citation-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 0.4rem;
    }
    .citation-id {
        font-family: monospace;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.12rem 0.45rem;
        border-radius: 6px;
        background: rgba(20, 184, 166, 0.18);
        color: #2dd4bf;
    }
    .citation-link {
        font-weight: 600;
        font-size: 0.9rem;
        text-decoration: none;
        color: #38bdf8 !important;
    }
    .citation-link:hover {
        text-decoration: underline;
    }
    .citation-body {
        font-size: 0.85rem;
        opacity: 0.82;
        line-height: 1.5;
        margin: 0;
    }

    /* Empty state notice */
    .empty-state {
        border: 1px dashed rgba(148, 163, 184, 0.28);
        border-radius: 14px;
        padding: 1.6rem;
        text-align: center;
        opacity: 0.78;
        margin-top: 0.5rem;
        font-size: 0.93rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_secret(key: str, default: str = "") -> str:
    """Read a setting from Streamlit Secrets first, then environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


def ensure_index_exists() -> None:
    """Build ChromaDB index from chunks.jsonl on first cloud startup if data/index/ is missing."""
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    existing = [c.name for c in client.list_collections()]
    if config.CHROMA_COLLECTION not in existing:
        build_index()


@st.cache_resource
def load_assistant(api_key: str, model_name: str, embedding_model: str) -> GroundedAssistant:
    """Ensure the vector index exists, then load retriever and Gemini client once."""
    ensure_index_exists()
    retriever = MedlinePlusRetriever(embedding_model_name=embedding_model)
    generator = GroundedGenerator(api_key=api_key, model_name=model_name)
    return GroundedAssistant(retriever=retriever, generator=generator)


def render_response(result: dict) -> None:
    """Render an assistant answer, styled refusal card, and passage citation cards."""
    if result["is_refusal"]:
        reason = html.escape(str(result.get("refusal_type") or "refusal").replace("_", " "))
        answer_html = html.escape(result["answer"])
        st.markdown(
            f"""
            <div class="refusal-card">
                <div class="refusal-badge">Declined &middot; {reason}</div>
                <p class="refusal-text">{answer_html}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(result["answer"])

    if result.get("citations"):
        with st.expander(f"Sources & Cited Passages ({len(result['citations'])})", expanded=True):
            for c in result["citations"]:
                cid = html.escape(str(c["chunk_id"]))
                title = html.escape(str(c["title"]))
                section = html.escape(str(c["section"]))
                url = html.escape(str(c["url"]), quote=True)
                passage = html.escape(str(c["passage_text"]))
                st.markdown(
                    f"""
                    <div class="citation-card">
                        <div class="citation-header">
                            <span class="citation-id">{cid}</span>
                            <a class="citation-link" href="{url}" target="_blank" rel="noopener noreferrer">
                                {title} &mdash; {section}
                            </a>
                        </div>
                        <p class="citation-body">{passage}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if result.get("retrieved_passages"):
        with st.expander(f"Retrieved Passages Debug ({len(result['retrieved_passages'])})"):
            for rank, p in enumerate(result["retrieved_passages"], start=1):
                if "rrf_score" in p:
                    scores = (
                        f"rrf: `{p['rrf_score']}` | "
                        f"dense: `{p['score']}` | "
                        f"bm25: `{p.get('bm25_score', 0.0)}`"
                    )
                else:
                    scores = f"dense: `{p['score']}`"
                st.markdown(
                    f"{rank}. **`{p['chunk_id']}`** | {scores} | {p['title']} ({p['section']})"
                )


api_key = get_secret("GEMINI_API_KEY", config.GEMINI_API_KEY)
gemini_model = get_secret("GEMINI_MODEL", config.GEMINI_MODEL)
embedding_model = get_secret("EMBEDDING_MODEL", config.EMBEDDING_MODEL)

# Sidebar: system info, retrieval sliders, and clear button
with st.sidebar:
    st.markdown("### Configuration")
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div><span class="sidebar-label">LLM:</span> <code>{html.escape(gemini_model)}</code></div>
            <div><span class="sidebar-label">Embeddings:</span> <code>{html.escape(embedding_model.split('/')[-1])}</code></div>
            <div><span class="sidebar-label">Retrieval:</span> Hybrid (ChromaDB + BM25 + RRF)</div>
            <div><span class="sidebar-label">Corpus:</span> MedlinePlus (1,011 topics)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_k = st.slider("Top-K passages", min_value=1, max_value=8, value=config.TOP_K)
    min_score = st.slider(
        "Min cosine similarity",
        min_value=0.20,
        max_value=0.80,
        value=float(config.MIN_SIMILARITY_SCORE),
        step=0.05,
    )

    st.markdown("")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# Hero header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🩺 MedlinePlus Grounded Medical-Knowledge Assistant</div>
        <p class="hero-subtitle">
            Answers general medical-knowledge questions strictly from retrieved NIH MedlinePlus Health Topics
            with verifiable passage-level citations. Automatically declines uncovered topics and personal
            medical diagnosis or treatment requests.
        </p>
        <div class="badge-row">
            <span class="pill-badge">1,011 MedlinePlus Topics</span>
            <span class="pill-badge">Hybrid Dense + BM25</span>
            <span class="pill-badge">Passage-Level Citations</span>
            <span class="pill-badge">Fail-Closed Refusals</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Initialize assistant
try:
    with st.spinner("Loading MedlinePlus index and models (first cloud launch takes ~1 minute)..."):
        assistant = load_assistant(api_key, gemini_model, embedding_model)
except Exception as exc:
    st.error(
        f"Failed to load assistant: {exc}\n\n"
        "Make sure `data/processed/chunks.jsonl` is present and `GEMINI_API_KEY` is set in Secrets."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if not st.session_state["messages"]:
    st.markdown(
        """
        <div class="empty-state">
            Ask any general medical-knowledge question below to see grounded answers,
            inline <code>[MP-...]</code> citations, and retrieval scores.
        </div>
        """,
        unsafe_allow_html=True,
    )

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_response(msg["result"])

# Chat input
user_query = st.chat_input("Ask a general medical-knowledge question...")

if user_query:
    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching MedlinePlus and verifying citations..."):
            result = assistant.ask(user_query, top_k=top_k, min_score=min_score)
        render_response(result)

    st.session_state["messages"].append({"role": "assistant", "result": result})