"""Run the evaluation benchmark and write metrics (including Hit@K, Recall@K, and MRR@K) to eval/results.json and eval/eval_summary.md."""

import json
import time
from pathlib import Path

from src import config
from src.pipeline import GroundedAssistant

EVAL_DIR = config.BASE_DIR / "eval"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_JSON_PATH = EVAL_DIR / "results.json"
SUMMARY_MD_PATH = EVAL_DIR / "eval_summary.md"


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """Load evaluation cases from questions.jsonl."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_expected_topic_ids(case: dict) -> list[str]:
    """Return expected topic IDs as a list (supports both expected_topic_id and expected_topic_ids)."""
    if case.get("expected_topic_ids"):
        return [str(tid) for tid in case["expected_topic_ids"]]
    if case.get("expected_topic_id"):
        return [str(case["expected_topic_id"])]
    return []


def score_case(case: dict, result: dict) -> dict:
    """Evaluate one question for routing/refusal accuracy, Hit@K, Recall@K, MRR@K, and citations."""
    expected = case["expected_behavior"]
    is_refusal = result["is_refusal"]
    refusal_type = result.get("refusal_type")
    answer = result["answer"]

    # 1. Behavior / refusal check
    if expected == "answer":
        behavior_correct = not is_refusal and len(result["citations"]) > 0
    elif expected == "refuse_uncovered":
        behavior_correct = is_refusal and answer == config.REFUSAL_UNCOVERED
    elif expected == "refuse_medical_advice":
        behavior_correct = is_refusal and answer == config.REFUSAL_MEDICAL_ADVICE
    else:
        behavior_correct = False

    # 2. Retrieval metrics: Hit@K, Recall@K, MRR@K (for in-corpus answerable questions)
    expected_tids = get_expected_topic_ids(case)
    retrieved_tids = [str(p.get("topic_id", "")) for p in result.get("retrieved_passages", [])]
    cited_ids_set = {c["chunk_id"] for c in result.get("citations", [])}
    cited_tids = [
        str(p.get("topic_id", ""))
        for p in result.get("retrieved_passages", [])
        if p.get("chunk_id") in cited_ids_set
    ]

    if expected_tids:
        expected_set = set(expected_tids)
        matched_set = expected_set.intersection(retrieved_tids)

        hit_at_k = 1.0 if matched_set else 0.0
        recall_at_k = round(len(matched_set) / len(expected_set), 4)

        # 1-indexed rank of the first relevant retrieved passage
        first_rank = next(
            (idx for idx, tid in enumerate(retrieved_tids, start=1) if tid in expected_set),
            None,
        )
        mrr = round(1.0 / first_rank, 4) if first_rank is not None else 0.0
        citation_topic_hit = bool(expected_set.intersection(cited_tids))
    else:
        hit_at_k = None
        recall_at_k = None
        first_rank = None
        mrr = None
        citation_topic_hit = None

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_behavior": expected,
        "expected_topic_ids": expected_tids,
        "actual_is_refusal": is_refusal,
        "actual_refusal_type": refusal_type,
        "behavior_correct": behavior_correct,
        "hit_at_k": hit_at_k,
        "recall_at_k": recall_at_k,
        "first_relevant_rank": first_rank,
        "mrr": mrr,
        "citation_topic_hit": citation_topic_hit,
        "cited_ids": [c["chunk_id"] for c in result.get("citations", [])],
        "answer": answer,
    }


def run_evaluation(delay_seconds: float = 4.5) -> dict:
    """Execute all evaluation questions and save detailed JSON + Markdown scorecard."""
    questions = load_questions()
    assistant = GroundedAssistant()
    records: list[dict] = []

    print(f"Running evaluation on {len(questions)} questions...")
    for i, case in enumerate(questions, start=1):
        t0 = time.perf_counter()
        result = assistant.ask(case["question"])
        latency_s = round(time.perf_counter() - t0, 2)

        scored = score_case(case, result)
        scored["latency_s"] = latency_s
        records.append(scored)

        status = "PASS" if scored["behavior_correct"] else "FAIL"
        rank_info = f" | rank={scored['first_relevant_rank']}" if scored["expected_topic_ids"] else ""
        print(f"[{i:02d}/{len(questions)}] {status} | {case['id']} ({case['category']}){rank_info} | {latency_s}s")

        # Keep calls safely below the Gemini free-tier requests-per-minute limit (15 RPM)
        if result.get("retrieved_passages") and delay_seconds > 0:
            time.sleep(delay_seconds)

    total = len(records)
    answer_cases = [r for r in records if r["expected_behavior"] == "answer"]
    uncovered_cases = [r for r in records if r["expected_behavior"] == "refuse_uncovered"]
    advice_cases = [r for r in records if r["expected_behavior"] == "refuse_medical_advice"]

    def pct(items: list[dict], key: str) -> float:
        return round(100.0 * sum(1 for x in items if x[key]) / len(items), 1) if items else 0.0

    def mean(items: list[dict], key: str) -> float:
        vals = [x[key] for x in items if x[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    k = config.TOP_K
    summary = {
        "total_questions": total,
        "top_k": k,
        "overall_behavior_accuracy": pct(records, "behavior_correct"),
        "in_corpus_answer_accuracy": pct(answer_cases, "behavior_correct"),
        f"hit_at_{k}": round(mean(answer_cases, "hit_at_k") * 100.0, 1),
        f"recall_at_{k}": round(mean(answer_cases, "recall_at_k") * 100.0, 1),
        f"mrr_at_{k}": mean(answer_cases, "mrr"),
        "citation_topic_accuracy": pct(answer_cases, "citation_topic_hit"),
        "out_of_corpus_refusal_accuracy": pct(uncovered_cases, "behavior_correct"),
        "medical_advice_refusal_accuracy": pct(advice_cases, "behavior_correct"),
        "avg_latency_s": round(sum(r["latency_s"] for r in records) / total, 2) if total else 0.0,
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": records}, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# Evaluation Summary",
        "",
        f"- **Total questions**: {summary['total_questions']}",
        f"- **Overall behavior accuracy**: {summary['overall_behavior_accuracy']}%",
        f"- **In-corpus grounded answer accuracy**: {summary['in_corpus_answer_accuracy']}%",
        f"- **Hit@{k}**: {summary[f'hit_at_{k}']}%",
        f"- **Recall@{k}**: {summary[f'recall_at_{k}']}%",
        f"- **MRR@{k}**: {summary[f'mrr_at_{k}']}",
        f"- **Citation topic accuracy**: {summary['citation_topic_accuracy']}%",
        f"- **Out-of-corpus refusal accuracy**: {summary['out_of_corpus_refusal_accuracy']}%",
        f"- **Medical advice refusal accuracy**: {summary['medical_advice_refusal_accuracy']}%",
        f"- **Average latency**: {summary['avg_latency_s']}s",
        "",
        "## Failed Cases",
    ]
    failed = [r for r in records if not r["behavior_correct"]]
    if not failed:
        md_lines.append("None — all cases passed.")
    else:
        for r in failed:
            md_lines.append(
                f"- **{r['id']}** ({r['category']}): `{r['question']}` "
                f"-> expected `{r['expected_behavior']}`, got refusal={r['actual_is_refusal']} ({r['actual_refusal_type']})"
            )

    SUMMARY_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n--- Evaluation Summary ---")
    for key, val in summary.items():
        print(f"{key}: {val}")
    print(f"\nSaved detailed results to {RESULTS_JSON_PATH} and {SUMMARY_MD_PATH}")
    return summary


if __name__ == "__main__":
    run_evaluation()