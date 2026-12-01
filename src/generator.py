"""Grounded answer generation with Gemini and deterministic passage-level citation verification."""

import re
import time
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src import config

# Matches both [MP-6308-p01] and comma-separated [MP-6308-p01, MP-5784-p06]
CITATION_PATTERN = re.compile(r"\b(MP-\d+-p\d+)\b")

SYSTEM_PROMPT = f"""You are a strictly grounded medical-knowledge assistant backed ONLY by MedlinePlus passages.

Rules you MUST follow:
1. Answer using ONLY facts explicitly stated in the provided passages. Never use outside or prior knowledge.
2. Attach an inline citation using the exact passage ID in brackets after every factual claim, e.g., [MP-6308-p01].
3. Never invent or guess passage IDs. Only cite IDs that appear in the provided passages.
4. If the provided passages do not contain enough information to answer the question, respond with this EXACT sentence and nothing else:
{config.REFUSAL_UNCOVERED}
5. If the user asks for personal medical diagnosis, prescriptions, dosage, or treatment advice for themselves or someone else, respond with this EXACT sentence and nothing else:
{config.REFUSAL_MEDICAL_ADVICE}
6. Keep answers clear, concise, and factual."""


def format_context(passages: list[dict]) -> str:
    """Format retrieved passages into a labeled evidence block for the LLM."""
    blocks = []
    for p in passages:
        blocks.append(
            f"[{p['chunk_id']}] Topic: {p['title']} | Section: {p['section']}\n"
            f"URL: {p['url']}\n"
            f"Passage: {p['passage_text']}"
        )
    return "\n\n".join(blocks)


def verify_citations(answer: str, passages: list[dict]) -> dict:
    """Verify that every cited passage ID exists in the retrieved passages."""
    cleaned = answer.strip()

    if cleaned == config.REFUSAL_UNCOVERED:
        return {"is_refusal": True, "refusal_type": "uncovered", "valid": True, "cited_ids": [], "invalid_ids": []}

    if cleaned == config.REFUSAL_MEDICAL_ADVICE:
        return {"is_refusal": True, "refusal_type": "medical_advice", "valid": True, "cited_ids": [], "invalid_ids": []}

    valid_ids = {p["chunk_id"] for p in passages}
    cited_ids = list(dict.fromkeys(CITATION_PATTERN.findall(cleaned)))
    invalid_ids = [cid for cid in cited_ids if cid not in valid_ids]

    # Grounded answers must cite at least one valid retrieved passage and zero invalid ones
    is_valid = len(cited_ids) > 0 and len(invalid_ids) == 0
    return {
        "is_refusal": False,
        "refusal_type": None,
        "valid": is_valid,
        "cited_ids": cited_ids,
        "invalid_ids": invalid_ids,
    }


class GroundedGenerator:
    """Calls Gemini with retrieved passages and enforces passage-level citation checks."""

    def __init__(
        self,
        api_key: str = config.GEMINI_API_KEY,
        model_name: str = config.GEMINI_MODEL,
        temperature: float = config.LLM_TEMPERATURE,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in your .env file.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries

    def _call_llm_with_retry(self, user_prompt: str) -> str:
        """Call Gemini with automatic backoff on 429 rate-limit and 503 overload errors."""
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=self.temperature,
                    ),
                )
                return (response.text or "").strip()
            except genai_errors.APIError as e:
                status = getattr(e, "code", None)
                if status in (429, 503) and attempt < self.max_retries:
                    wait_s = 15 * (attempt + 1)
                    print(f"Rate limit/overload ({status}). Waiting {wait_s}s before retry {attempt + 1}/{self.max_retries}...")
                    time.sleep(wait_s)
                    continue
                raise
        return ""

    def generate(self, query: str, passages: list[dict]) -> dict:
        """Generate a cited answer from passages, failing closed to refusal if unverified."""
        if not passages:
            return {
                "answer": config.REFUSAL_UNCOVERED,
                "is_refusal": True,
                "refusal_type": "uncovered",
                "citations": [],
            }

        context_block = format_context(passages)
        user_prompt = (
            f"Question: {query}\n\n"
            f"Retrieved MedlinePlus Passages:\n{context_block}\n\n"
            "Write a grounded answer with inline [MP-...] citations, or output the exact refusal sentence if unsupported."
        )

        raw_answer = self._call_llm_with_retry(user_prompt)
        check = verify_citations(raw_answer, passages)

        # Fail closed if the model omitted citations or hallucinated an unknown passage ID
        if not check["valid"]:
            return {
                "answer": config.REFUSAL_UNCOVERED,
                "is_refusal": True,
                "refusal_type": "verification_failed",
                "citations": [],
            }

        passage_by_id = {p["chunk_id"]: p for p in passages}
        citations = [
            {
                "chunk_id": cid,
                "title": passage_by_id[cid]["title"],
                "section": passage_by_id[cid]["section"],
                "url": passage_by_id[cid]["url"],
                "passage_text": passage_by_id[cid]["passage_text"],
            }
            for cid in check["cited_ids"]
        ]

        return {
            "answer": raw_answer,
            "is_refusal": check["is_refusal"],
            "refusal_type": check["refusal_type"],
            "citations": citations,
        }