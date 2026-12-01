"""Section-aware chunker that splits cleaned MedlinePlus topics into citable passages."""

import json
import re
from pathlib import Path

from src import config


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown-formatted topic text into (section_title, section_body) pairs."""
    parts = re.split(r"(?m)^##\s+(.+)$", text)
    sections: list[tuple[str, str]] = []

    # Text before the first '##' heading belongs to 'Overview'
    intro = parts[0].strip()
    if intro:
        sections.append(("Overview", intro))

    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if body:
            sections.append((heading, body))

    return sections


def split_long_block(block: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries with character overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", block.strip())
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if not sent:
            continue
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:].strip() if overlap > 0 else ""
                current = f"{tail} {sent}".strip() if tail else sent
            else:
                # Single sentence longer than max_chars: hard-slice safely
                for start in range(0, len(sent), max(1, max_chars - overlap)):
                    chunks.append(sent[start : start + max_chars].strip())
                current = ""

    if current:
        chunks.append(current)
    return chunks


def chunk_section(body: str, max_chars: int, overlap: int) -> list[str]:
    """Group paragraphs within a section into chunks up to max_chars."""
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_long_block(para, max_chars, overlap))
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para

    if current:
        chunks.append(current)
    return chunks


def build_embedding_text(title: str, aliases: list[str], section: str, passage: str) -> str:
    """Prepend topic title, aliases, and section so every chunk is self-contained."""
    alias_str = f" (Also called: {', '.join(aliases[:5])})" if aliases else ""
    return f"Topic: {title}{alias_str} | Section: {section}\n\n{passage}"


def chunk_corpus(
    input_jsonl: Path = config.CLEAN_TOPICS_PATH,
    output_jsonl: Path = config.CHUNKS_PATH,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    min_chunk_chars: int = config.MIN_CHUNK_CHARS,
) -> dict:
    """Read clean_topics.jsonl and write passage-level chunks with stable citation IDs."""
    input_jsonl = Path(input_jsonl)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    topics_processed = 0
    total_chunks = 0

    with (
        open(input_jsonl, "r", encoding="utf-8") as in_f,
        open(output_jsonl, "w", encoding="utf-8") as out_f,
    ):
        for line in in_f:
            if not line.strip():
                continue
            topic = json.loads(line)
            topic_id = topic["topic_id"]
            title = topic["title"]
            aliases = topic.get("aliases", [])

            sections = split_into_sections(topic["text"])
            passage_num = 0

            for section_title, section_body in sections:
                passages = chunk_section(section_body, chunk_size, chunk_overlap)
                for passage in passages:
                    if len(passage) < min_chunk_chars and passage_num > 0:
                        continue
                    passage_num += 1
                    chunk_id = f"MP-{topic_id}-p{passage_num:02d}"

                    chunk_record = {
                        "chunk_id": chunk_id,
                        "topic_id": topic_id,
                        "title": title,
                        "section": section_title,
                        "url": topic["url"],
                        "primary_institute": topic.get("primary_institute", ""),
                        "groups": topic.get("groups", []),
                        "mesh_terms": topic.get("mesh_terms", []),
                        "aliases": aliases,
                        "passage_text": passage,
                        "embedding_text": build_embedding_text(
                            title, aliases, section_title, passage
                        ),
                    }
                    out_f.write(json.dumps(chunk_record, ensure_ascii=False) + "\n")
                    total_chunks += 1

            topics_processed += 1

    print(f"Done: created {total_chunks} chunks from {topics_processed} topics -> {output_jsonl}")
    return {"topics": topics_processed, "chunks": total_chunks}


if __name__ == "__main__":
    chunk_corpus()