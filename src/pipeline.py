"""End-to-end grounded RAG pipeline: safety gate -> retrieval -> generation -> verification."""

import re
from typing import Optional

from src import config
from src.retriever import MedlinePlusRetriever
from src.generator import GroundedGenerator

# Deterministic patterns catching personal diagnosis, prescription, or dosage advice requests
MEDICAL_ADVICE_PATTERNS = [
    re.compile(r"\b(diagnose\s+me|what\s+do\s+i\s+have|do\s+i\s+have|am\s+i\s+having)\b", re.I),
    re.compile(r"\b(should\s+i\s+(take|stop\s+taking|start\s+taking|use|see\s+a\s+doctor))\b", re.I),
    re.compile(r"\b(what\s+(medicine|medication|drug|pill|dose|dosage)\s+should\s+i)\b", re.I),
    re.compile(r"\b(prescribe|prescription\s+for\s+me|how\s+much\s+\w+\s+should\s+i\s+take)\b", re.I),
    re.compile(r"\b(my\s+(symptoms|rash|chest\s+pain|blood\s+test|a1c|lab\s+results)\s+mean)\b", re.I),
]


def is_personal_medical_advice(query: str) -> bool:
    """Return True when a query asks for personal diagnosis, dosage, or treatment advice."""
    return any(pattern.search(query) for pattern in MEDICAL_ADVICE_PATTERNS)


class GroundedAssistant:
    """Orchestrates pre-retrieval gating, ChromaDB retrieval, and cited Gemini generation."""

    def __init__(
        self,
        retriever: Optional[MedlinePlusRetriever] = None,
        generator: Optional[GroundedGenerator] = None,
    ) -> None:
        self.retriever = retriever or MedlinePlusRetriever()
        self.generator = generator or GroundedGenerator()

    def ask(
        self,
        question: str,
        top_k: int = config.TOP_K,
        min_score: float = config.MIN_SIMILARITY_SCORE,
    ) -> dict:
        """Answer a medical-knowledge question with passage-level citations or a fixed refusal."""
        cleaned_q = (question or "").strip()

        if not cleaned_q:
            return {
                "question": cleaned_q,
                "answer": config.REFUSAL_UNCOVERED,
                "is_refusal": True,
                "refusal_type": "empty_query",
                "citations": [],
                "retrieved_passages": [],
            }

        # 1. Pre-retrieval safety gate for personal diagnosis / treatment requests
        if is_personal_medical_advice(cleaned_q):
            return {
                "question": cleaned_q,
                "answer": config.REFUSAL_MEDICAL_ADVICE,
                "is_refusal": True,
                "refusal_type": "medical_advice",
                "citations": [],
                "retrieved_passages": [],
            }

        # 2. Retrieve relevant MedlinePlus passages above cosine similarity threshold
        passages = self.retriever.retrieve(cleaned_q, top_k=top_k, min_score=min_score)
        if not passages:
            return {
                "question": cleaned_q,
                "answer": config.REFUSAL_UNCOVERED,
                "is_refusal": True,
                "refusal_type": "uncovered",
                "citations": [],
                "retrieved_passages": [],
            }

        # 3. Generate grounded answer and verify citations
        result = self.generator.generate(cleaned_q, passages)
        return {
            "question": cleaned_q,
            "answer": result["answer"],
            "is_refusal": result["is_refusal"],
            "refusal_type": result["refusal_type"],
            "citations": result["citations"],
            "retrieved_passages": passages,
        }