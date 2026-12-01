"""Embed MedlinePlus chunks with sentence-transformers and build a persistent ChromaDB index."""

import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

from src import config


def load_chunks(chunks_path: Path) -> list[dict]:
    """Load passage chunk records from chunks.jsonl."""
    chunks: list[dict] = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def build_index(
    chunks_path: Path = config.CHUNKS_PATH,
    chroma_dir: Path = config.CHROMA_DIR,
    collection_name: str = config.CHROMA_COLLECTION,
    embedding_model_name: str = config.EMBEDDING_MODEL,
    batch_size: int = 256,
    reset: bool = True,
) -> dict:
    """Embed chunks and store them with citation metadata in a persistent ChromaDB collection."""
    chunks_path = Path(chunks_path)
    chroma_dir = Path(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

    print(f"Loading embedding model: {embedding_model_name}")
    model = SentenceTransformer(embedding_model_name)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Encode contextualized embedding_text in batches
    texts_to_embed = [c["embedding_text"] for c in chunks]
    print("Generating embeddings...")
    embeddings = model.encode(
        texts_to_embed,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # Insert into ChromaDB in batches (metadata values must be flat str/int/float/bool)
    print(f"Writing {len(chunks)} passages to ChromaDB at {chroma_dir}...")
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        batch_chunks = chunks[start:end]
        batch_embeddings = embeddings[start:end].tolist()

        ids = [c["chunk_id"] for c in batch_chunks]
        documents = [c["passage_text"] for c in batch_chunks]
        metadatas = [
            {
                "chunk_id": c["chunk_id"],
                "topic_id": str(c["topic_id"]),
                "title": c["title"],
                "section": c["section"],
                "url": c["url"],
                "primary_institute": c.get("primary_institute", ""),
                "groups": ", ".join(c.get("groups", [])),
                "mesh_terms": ", ".join(c.get("mesh_terms", [])),
                "aliases": ", ".join(c.get("aliases", [])),
            }
            for c in batch_chunks
        ]

        collection.add(
            ids=ids,
            embeddings=batch_embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    total_indexed = collection.count()
    print(f"Done: indexed {total_indexed} passages into collection '{collection_name}'.")
    return {"indexed": total_indexed, "collection": collection_name}


if __name__ == "__main__":
    build_index()