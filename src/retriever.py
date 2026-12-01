"""Retrieve relevant MedlinePlus passages from ChromaDB with cosine-similarity gating."""

from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

from src import config


class MedlinePlusRetriever:
    """Loads the embedding model and ChromaDB collection once for fast repeated queries."""

    def __init__(
        self,
        chroma_dir: Path = config.CHROMA_DIR,
        collection_name: str = config.CHROMA_COLLECTION,
        embedding_model_name: str = config.EMBEDDING_MODEL,
    ) -> None:
        self.model = SentenceTransformer(embedding_model_name)
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_collection(name=collection_name)

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K,
        min_score: float = config.MIN_SIMILARITY_SCORE,
    ) -> list[dict]:
        """Return top-k passages whose cosine similarity meets min_score."""
        query = query.strip()
        if not query:
            return []

        query_embedding = self.model.encode(
            [query], normalize_embeddings=True
        )[0].tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        passages: list[dict] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, distances):
            # Chroma cosine space returns distance = 1 - cosine_similarity
            similarity = round(1.0 - float(dist), 4)
            if similarity < min_score:
                continue

            passages.append(
                {
                    "chunk_id": chunk_id,
                    "topic_id": meta.get("topic_id", ""),
                    "title": meta.get("title", ""),
                    "section": meta.get("section", ""),
                    "url": meta.get("url", ""),
                    "primary_institute": meta.get("primary_institute", ""),
                    "passage_text": doc,
                    "score": similarity,
                }
            )

        return passages


if __name__ == "__main__":
    retriever = MedlinePlusRetriever()
    sample_query = "What is a normal A1C level?"
    hits = retriever.retrieve(sample_query)
    print(f"Query: {sample_query}\nFound {len(hits)} passages:")
    for h in hits:
        print(f"- [{h['chunk_id']}] score={h['score']} | {h['title']} ({h['section']})")