"""Offline unit tests for preprocessing, chunking, citation verification, and fixed refusals."""

from src import config
from src.preprocess import html_to_clean_markdown
from src.chunker import split_into_sections, chunk_section, build_embedding_text
from src.generator import verify_citations
from src.pipeline import GroundedAssistant, is_personal_medical_advice


class DummyRetriever:
    """Mock retriever that returns preset passages without loading ChromaDB."""

    def __init__(self, passages: list[dict]) -> None:
        self._passages = passages

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.45) -> list[dict]:
        return self._passages


class DummyGenerator:
    """Mock generator that returns a preset response without calling Gemini."""

    def __init__(self, response: dict) -> None:
        self._response = response

    def generate(self, query: str, passages: list[dict]) -> dict:
        return self._response


def test_html_to_clean_markdown_strips_html_and_nih_footer() -> None:
    raw = (
        '<h3>What is A1C?</h3>'
        '<p>A1C measures <a href="https://medlineplus.gov/bloodglucose.html">blood sugar</a>.</p>'
        '<ul><li>Normal is below 5.7%</li></ul>'
        '<p class="">NIH: National Institute of Diabetes and Digestive and Kidney Diseases</p>'
    )
    cleaned = html_to_clean_markdown(raw)
    assert "## What is A1C?" in cleaned
    assert "- Normal is below 5.7%" in cleaned
    assert "<p>" not in cleaned and "<a " not in cleaned
    assert "NIH:" not in cleaned


def test_chunker_sections_and_embedding_header() -> None:
    text = "Intro paragraph.\n\n## Symptoms\n\nDry, itchy skin."
    sections = split_into_sections(text)
    assert sections == [("Overview", "Intro paragraph."), ("Symptoms", "Dry, itchy skin.")]

    chunks = chunk_section("First paragraph.\n\nSecond paragraph.", max_chars=200, overlap=20)
    assert len(chunks) == 1

    header = build_embedding_text("A1C", ["HbA1c", "Glycohemoglobin"], "Overview", "Normal < 5.7%.")
    assert "Topic: A1C (Also called: HbA1c, Glycohemoglobin) | Section: Overview" in header


def test_verify_citations_accepts_single_and_grouped_ids() -> None:
    passages = [
        {"chunk_id": "MP-6308-p01", "passage_text": "Normal A1C is below 5.7%."},
        {"chunk_id": "MP-5784-p06", "passage_text": "A1C measures average blood sugar."},
    ]
    single = verify_citations("A normal A1C is below 5.7% [MP-6308-p01].", passages)
    assert single["valid"] is True
    assert single["cited_ids"] == ["MP-6308-p01"]

    grouped = verify_citations("A normal A1C is below 5.7% [MP-6308-p01, MP-5784-p06].", passages)
    assert grouped["valid"] is True
    assert grouped["cited_ids"] == ["MP-6308-p01", "MP-5784-p06"]


def test_verify_citations_rejects_hallucinated_or_missing_ids() -> None:
    passages = [{"chunk_id": "MP-6308-p01", "passage_text": "Normal A1C is below 5.7%."}]

    hallucinated = verify_citations("Normal A1C is below 5.7% [MP-9999-p01].", passages)
    assert hallucinated["valid"] is False
    assert hallucinated["invalid_ids"] == ["MP-9999-p01"]

    uncited = verify_citations("Normal A1C is below 5.7%.", passages)
    assert uncited["valid"] is False


def test_pipeline_fixed_refusal_on_empty_query() -> None:
    assistant = GroundedAssistant(retriever=DummyRetriever([]), generator=DummyGenerator({}))
    res = assistant.ask("   ")
    assert res["is_refusal"] is True
    assert res["answer"] == config.REFUSAL_UNCOVERED


def test_pipeline_fixed_refusal_on_medical_advice() -> None:
    assert is_personal_medical_advice("I have chest pain, what medicine should I take?") is True
    assert is_personal_medical_advice("What is a normal A1C level?") is False

    assistant = GroundedAssistant(retriever=DummyRetriever([]), generator=DummyGenerator({}))
    res = assistant.ask("Can you prescribe an antibiotic for my sore throat?")
    assert res["is_refusal"] is True
    assert res["refusal_type"] == "medical_advice"
    assert res["answer"] == config.REFUSAL_MEDICAL_ADVICE


def test_pipeline_fixed_refusal_when_no_passages_retrieved() -> None:
    assistant = GroundedAssistant(retriever=DummyRetriever([]), generator=DummyGenerator({}))
    res = assistant.ask("Who won the 2026 FIFA World Cup?")
    assert res["is_refusal"] is True
    assert res["refusal_type"] == "uncovered"
    assert res["answer"] == config.REFUSAL_UNCOVERED


def test_pipeline_returns_grounded_answer_with_citations() -> None:
    sample_passage = {
        "chunk_id": "MP-6308-p01",
        "topic_id": "6308",
        "title": "A1C",
        "section": "Overview",
        "url": "https://medlineplus.gov/a1c.html",
        "passage_text": "A normal A1C level is below 5.7%.",
        "score": 0.85,
    }
    mock_gen = DummyGenerator(
        {
            "answer": "A normal A1C level is below 5.7% [MP-6308-p01].",
            "is_refusal": False,
            "refusal_type": None,
            "citations": [sample_passage],
        }
    )
    assistant = GroundedAssistant(retriever=DummyRetriever([sample_passage]), generator=mock_gen)
    res = assistant.ask("What is a normal A1C level?")
    assert res["is_refusal"] is False
    assert "[MP-6308-p01]" in res["answer"]
    assert len(res["citations"]) == 1