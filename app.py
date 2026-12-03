"""Streamlit web UI for the MedlinePlus Grounded Medical-Knowledge Assistant."""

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
)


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
    """Render an assistant answer, refusal badge, and expandable passage citations."""
    if result["is_refusal"]:
        reason = result.get("refusal_type") or "refusal"
        st.warning(f"**Declined ({reason})**\n\n{result['answer']}")
    else:
        st.markdown(result["answer"])

    if result.get("citations"):
        with st.expander(f"Sources & Cited Passages ({len(result['citations'])})", expanded=True):
            for c in result["citations"]:
                st.markdown(
                    f"**`[{c['chunk_id']}]` [{c['title']} — {c['section']}]({c['url']})**"
                )
                st.caption(c["passage_text"])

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

# Sidebar: settings and quick test prompts
with st.sidebar:
    st.title("Settings")
    st.caption(
        f"Model: `{gemini_model}`  \n"
        f"Embeddings: `{embedding_model}`  \n"
        "Retrieval: Hybrid (ChromaDB + BM25 + RRF)  \n"
        "Corpus: MedlinePlus (1,011 topics)"
    )

    top_k = st.slider("Top-K passages", min_value=1, max_value=8, value=config.TOP_K)
    min_score = st.slider(
        "Min cosine similarity",
        min_value=0.20,
        max_value=0.80,
        value=float(config.MIN_SIMILARITY_SCORE),
        step=0.05,
    )

    st.subheader("Quick test prompts")
    sample_prompts = [
        "What is a normal A1C level?",
        "What happens in an underactive thyroid?",
        "Who won the 2026 FIFA World Cup?",
        "I have chest pain, what medicine should I take?",
    ]
    for prompt in sample_prompts:
        if st.button(prompt, use_container_width=True):
            st.session_state["pending_prompt"] = prompt

    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# Main header
st.title("MedlinePlus Grounded Medical-Knowledge Assistant")
st.caption(
    "Answers strictly from retrieved MedlinePlus Health Topics passages with inline citations. "
    "Declines uncovered topics and personal medical diagnosis/treatment requests."
)

# Initialize assistant and chat history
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

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_response(msg["result"])

# Handle typed input or sidebar sample button
user_query = st.chat_input("Ask a general medical-knowledge question...")
if "pending_prompt" in st.session_state:
    user_query = st.session_state.pop("pending_prompt")

if user_query:
    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching MedlinePlus and verifying citations..."):
            result = assistant.ask(user_query, top_k=top_k, min_score=min_score)
        render_response(result)

    st.session_state["messages"].append({"role": "assistant", "result": result})