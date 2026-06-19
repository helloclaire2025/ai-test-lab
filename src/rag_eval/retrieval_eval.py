import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.rag_eval.rag_chroma_demo import retrieve_from_chroma


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = PROJECT_ROOT / "data" / "rag" / "rag_eval_cases.csv"
RESULT_FILE = PROJECT_ROOT / "outputs" / "rag" / "retrieval_eval_results.csv"


@dataclass
class RagEvalCase:
    case_id: str
    question: str
    expected_answer: str
    expected_doc: str
    category: str
    difficulty: str


def load_cases(path: Path = CASE_FILE) -> list[RagEvalCase]:
    cases = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(
                RagEvalCase(
                    case_id=row["case_id"],
                    question=row["question"],
                    expected_answer=row["expected_answer"],
                    expected_doc=row["expected_doc"],
                    category=row["category"],
                    difficulty=row["difficulty"],
                )
            )
    return cases


def parse_expected_docs(expected_doc: str) -> list[str]:
    if expected_doc == "NONE":
        return []
    return [item.strip() for item in expected_doc.split("|") if item.strip()]


def evaluate_case(case: RagEvalCase, top_k: int, rebuild: bool = False) -> dict[str, Any]:
    expected_docs = parse_expected_docs(case.expected_doc)
    start = time.perf_counter()
    contexts = retrieve_from_chroma(case.question, top_k=top_k, rebuild=rebuild)
    retrieval_latency = time.perf_counter() - start

    retrieved_docs = [chunk.source for chunk, _score in contexts]
    unique_retrieved_docs = list(dict.fromkeys(retrieved_docs))
    matched_docs = [doc for doc in expected_docs if doc in unique_retrieved_docs]

    if expected_docs:
        expected_doc_hit = bool(matched_docs)
        context_recall = len(matched_docs) / len(expected_docs)
    else:
        expected_doc_hit = ""
        context_recall = ""

    return {
        "case_id": case.case_id,
        "category": case.category,
        "difficulty": case.difficulty,
        "question": case.question,
        "expected_doc": case.expected_doc,
        "retrieved_docs": "|".join(unique_retrieved_docs),
        "top_scores": "|".join(f"{score:.4f}" for _chunk, score in contexts),
        "expected_doc_hit": expected_doc_hit,
        "matched_docs": "|".join(matched_docs),
        "context_recall": context_recall,
        "retrieval_latency": f"{retrieval_latency:.4f}",
    }


def save_results(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "category",
        "difficulty",
        "question",
        "expected_doc",
        "retrieved_docs",
        "top_scores",
        "expected_doc_hit",
        "matched_docs",
        "context_recall",
        "retrieval_latency",
    ]
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    scored_rows = [row for row in rows if row["expected_doc"] != "NONE"]
    hit_count = sum(1 for row in scored_rows if row["expected_doc_hit"] is True)
    recalls = [float(row["context_recall"]) for row in scored_rows if row["context_recall"] != ""]
    latencies = [float(row["retrieval_latency"]) for row in rows]

    hit_rate = hit_count / len(scored_rows) * 100 if scored_rows else 0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    print("=" * 60)
    print(f"Total cases: {len(rows)}")
    print(f"Scored retrieval cases: {len(scored_rows)}")
    print(f"Expected doc hit rate: {hit_rate:.2f}%")
    print(f"Average context recall: {avg_recall:.2f}")
    print(f"Average retrieval latency: {avg_latency:.4f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--output", default=str(RESULT_FILE))
    args = parser.parse_args()

    cases = load_cases()
    rows = []
    for index, case in enumerate(cases, 1):
        row = evaluate_case(case, top_k=args.top_k, rebuild=args.rebuild and index == 1)
        rows.append(row)
        print(
            f"[{index}/{len(cases)}] {case.case_id} "
            f"hit={row['expected_doc_hit']} recall={row['context_recall']} "
            f"latency={row['retrieval_latency']}s"
        )

    save_results(rows, Path(args.output))
    print_summary(rows)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
