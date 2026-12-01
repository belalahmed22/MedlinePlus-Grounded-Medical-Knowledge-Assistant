"""Hybrid retriever combining ChromaDB dense cosine search and BM25 keyword search via RRF."""

import json
import re
from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src import config

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer (preserves numbers and medical acronyms like a1c, hba1c)."""
    return TOKEN_PATTERN.findall(text.lower())


class MedlinePlusRetriever:
    """Hybrid retriever: ChromaDB dense vectors + BM25Okapi fused with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        chroma_dir: Path = config.CHROMA_DIR,
        collection_name: str = config.CHROMA_COLLECTION,
        embedding_model_name: str = config.EMBEDDING_MODEL,
        chunks_path: Path = config.CHUNKS_PATH,
        rrf_k: int = 60,
    ) -> None:
        self.model = SentenceTransformer(embedding_model_name)
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_collection(name=collection_name)
        self.rrf_k = rrf_k

        # Build lightweight in-memory BM25 index from chunks.jsonl (~0.3s for 4,617 chunks)
        self.chunks: list[dict] = []
        self.chunk_by_id: dict[str, dict] = {}
        with open(Path(chunks_path), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c = json.loads(line)
                    self.chunks.append(c)
                    self.chunk_by_id[c["chunk_id"]] = c

        tokenized_corpus = [tokenize(c["embedding_text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _dense_search(self, query: str, n_results: int) -> list[tuple[str, float]]:
        """Return list of (chunk_id, cosine_similarity) sorted by similarity descending."""
        query_embedding = self.model.encode(
            [query], normalize_embeddings=True
        )[0].tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["distances"],
        )
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        return [(cid, round(1.0 - float(dist), 4)) for cid, dist in zip(ids, distances)]

    def _bm25_search(self, query: str, n_results: int) -> list[tuple[str, float]]:
        """Return top (chunk_id, bm25_score) pairs with positive keyword match."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(
            (i for i, s in enumerate(scores) if s > 0),
            key=lambda i: scores[i],
            reverse=True,
        )[:n_results]
        return [(self.chunks[i]["chunk_id"], round(float(scores[i]), 4)) for i in ranked_indices]

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K,
        min_score: float = config.MIN_SIMILARITY_SCORE,
    ) -> list[dict]:
        """Run hybrid Dense + BM25 retrieval fused via RRF, gated by the dense similarity floor."""
        query = query.strip()
        if not query:
            return []

        candidate_k = max(top_k * 4, 20)
        dense_hits = self._dense_search(query, n_results=candidate_k)

        # Out-of-corpus refusal gate: require at least one dense hit above min_score
        if not dense_hits or dense_hits[0][1] < min_score:
            return []

        bm25_hits = self._bm25_search(query, n_results=candidate_k)

        dense_scores = dict(dense_hits)
        bm25_scores = dict(bm25_hits)

        # Reciprocal Rank Fusion: RRF(d) = sum(1 / (rrf_k + rank))
        rrf_scores: dict[str, float] = {}
        for rank, (cid, sim) in enumerate(dense_hits, start=1):
            if sim >= min_score:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, (cid, _) in enumerate(bm25_hits, start=1):
            # Only boost BM25 hits if they aren't wildly off-topic (either in dense_hits or top BM25)
            if cid in dense_scores or rank <= top_k:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        passages: list[dict] = []
        for cid in ranked_ids:
            c = self.chunk_by_id[cid]
            passages.append(
                {
                    "chunk_id": cid,
                    "topic_id": str(c["topic_id"]),
                    "title": c["title"],
                    "section": c["section"],
                    "url": c["url"],
                    "primary_institute": c.get("primary_institute", ""),
                    "passage_text": c["passage_text"],
                    "score": dense_scores.get(cid, 0.0),
                    "bm25_score": bm25_scores.get(cid, 0.0),
                    "rrf_score": round(rrf_scores[cid], 5),
                }
            )

        return passages


if __name__ == "__main__":
    retriever = MedlinePlusRetriever()
    for q in ["What is a normal A1C level?", "What kind of arthritis is gout?"]:
        hits = retriever.retrieve(q)
        print(f"\nQuery: {q}\nFound {len(hits)} hybrid passages:")
        for h in hits:
            print(
                f"- [{h['chunk_id']}] rrf={h['rrf_score']} dense={h['score']} bm25={h['bm25_score']} "
                f"| {h['title']} ({h['section']})"
            )