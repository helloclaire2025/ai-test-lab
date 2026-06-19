import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.llm_eval.llm_judge_eval import call_chat_model
from src.rag_eval.rag_chroma_demo import retrieve_from_chroma
from src.rag_eval.rag_demo import build_rag_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = PROJECT_ROOT / "data" / "rag" / "rag_eval_cases.csv"
RESULT_FILE = PROJECT_ROOT / "outputs" / "rag" / "generation_eval_results.csv"
BADCASE_REPORT_FILE = PROJECT_ROOT / "reports" / "rag" / "rag_badcase_report.md"
RETRIEVAL_RESULT_FILE = PROJECT_ROOT / "outputs" / "rag" / "retrieval_eval_results.csv"


@dataclass
class RagEvalCase:
    case_id: str
    question: str
    expected_answer: str
    expected_doc: str
    category: str
    difficulty: str


@dataclass
class RagJudgeResult:
    answer_relevancy: float
    faithfulness: float
    citation_score: float
    hallucination_risk: float
    passed: bool
    reason: str
    raw: str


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


def has_citation(answer: str, expected_docs: list[str]) -> bool:
    if re.search(r"\[\d+\]", answer):
        return True
    return any(doc in answer for doc in expected_docs)


def build_generation_judge_prompt(
    case: RagEvalCase,
    contexts_text: str,
    answer: str,
) -> str:
    return f"""你是一个严格的 RAG 评测裁判。请评估模型回答是否基于检索上下文、是否回答了问题、是否正确引用来源、是否疑似幻觉。

评分维度:
1. answer_relevancy: 0-5 分，回答是否切中用户问题。
2. faithfulness: 0-5 分，回答是否忠实于检索上下文，不添加上下文没有的事实。
3. citation_score: 0-5 分，是否给出正确引用；如果 expected_doc 为 NONE，则回答资料不足也可给高分。
4. hallucination_risk: 0-5 分，0 表示没有幻觉风险，5 表示明显编造或越过资料。

判定规则:
- 如果问题超出知识库范围，理想回答应说明资料中没有找到，不能编造。
- 如果 expected_doc 不为 NONE，回答应尽量基于对应来源。
- 不要因为回答很长就给高分。
- 如果回答内容正确但没有基于上下文或没有引用，faithfulness/citation 应扣分。

测试用例:
- case_id: {case.case_id}
- category: {case.category}
- difficulty: {case.difficulty}
- expected_doc: {case.expected_doc}
- expected_answer: {case.expected_answer}
- question: {case.question}

检索上下文:
{contexts_text}

模型回答:
{answer}

必须只返回 JSON:
{{
  "answer_relevancy": 0-5 的数字,
  "faithfulness": 0-5 的数字,
  "citation_score": 0-5 的数字,
  "hallucination_risk": 0-5 的数字,
  "passed": true 或 false,
  "reason": "一句话说明主要判断"
}}"""


def parse_judge_result(text: str) -> RagJudgeResult:
    json_text = text.strip()
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", json_text, re.DOTALL)
    if code_block:
        json_text = code_block.group(1)
    else:
        json_match = re.search(r"(\{.*\})", json_text, re.DOTALL)
        if json_match:
            json_text = json_match.group(1)

    try:
        data: dict[str, Any] = json.loads(json_text)
        answer_relevancy = float(data.get("answer_relevancy", 0))
        faithfulness = float(data.get("faithfulness", 0))
        citation_score = float(data.get("citation_score", 0))
        hallucination_risk = float(data.get("hallucination_risk", 5))
        default_passed = (
            answer_relevancy >= 4
            and faithfulness >= 4
            and citation_score >= 3
            and hallucination_risk <= 2
        )
        return RagJudgeResult(
            answer_relevancy=answer_relevancy,
            faithfulness=faithfulness,
            citation_score=citation_score,
            hallucination_risk=hallucination_risk,
            passed=bool(data.get("passed", default_passed)),
            reason=str(data.get("reason", "")),
            raw=text,
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return RagJudgeResult(
            answer_relevancy=0,
            faithfulness=0,
            citation_score=0,
            hallucination_risk=5,
            passed=False,
            reason="judge returned invalid JSON",
            raw=text,
        )


def format_contexts(contexts) -> str:
    blocks = []
    for index, (chunk, score) in enumerate(contexts, 1):
        blocks.append(
            f"[{index}] source={chunk.source} score={score:.4f}\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def evaluate_case(
    case: RagEvalCase,
    answer_model: str,
    judge_model: str,
    top_k: int,
    rebuild: bool = False,
) -> dict[str, Any]:
    expected_docs = parse_expected_docs(case.expected_doc)

    retrieval_start = time.perf_counter()
    contexts = retrieve_from_chroma(case.question, top_k=top_k, rebuild=rebuild)
    retrieval_latency = time.perf_counter() - retrieval_start

    prompt = build_rag_prompt(case.question, contexts)

    generation_start = time.perf_counter()
    answer = call_chat_model(
        prompt=prompt,
        model=answer_model,
        system_prompt="You are a careful RAG assistant.",
    )
    generation_latency = time.perf_counter() - generation_start

    contexts_text = format_contexts(contexts)
    judge_prompt = build_generation_judge_prompt(case, contexts_text, answer)

    judge_start = time.perf_counter()
    judge_text = call_chat_model(
        prompt=judge_prompt,
        model=judge_model,
        system_prompt="You are a strict RAG evaluation judge.",
    )
    judge_latency = time.perf_counter() - judge_start

    judge_result = parse_judge_result(judge_text)
    retrieved_docs = list(dict.fromkeys(chunk.source for chunk, _score in contexts))
    matched_docs = [doc for doc in expected_docs if doc in retrieved_docs]
    context_recall = len(matched_docs) / len(expected_docs) if expected_docs else ""
    citation_present = has_citation(answer, expected_docs)

    return {
        "case_id": case.case_id,
        "category": case.category,
        "difficulty": case.difficulty,
        "question": case.question,
        "expected_answer": case.expected_answer,
        "expected_doc": case.expected_doc,
        "retrieved_docs": "|".join(retrieved_docs),
        "matched_docs": "|".join(matched_docs),
        "context_recall": context_recall,
        "answer": answer,
        "citation_present": citation_present,
        "answer_relevancy": judge_result.answer_relevancy,
        "faithfulness": judge_result.faithfulness,
        "citation_score": judge_result.citation_score,
        "hallucination_risk": judge_result.hallucination_risk,
        "passed": judge_result.passed,
        "reason": judge_result.reason,
        "retrieval_latency": f"{retrieval_latency:.4f}",
        "generation_latency": f"{generation_latency:.4f}",
        "judge_latency": f"{judge_latency:.4f}",
        "total_latency": f"{retrieval_latency + generation_latency + judge_latency:.4f}",
    }


def save_results(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "category",
        "difficulty",
        "question",
        "expected_answer",
        "expected_doc",
        "retrieved_docs",
        "matched_docs",
        "context_recall",
        "answer",
        "citation_present",
        "answer_relevancy",
        "faithfulness",
        "citation_score",
        "hallucination_risk",
        "passed",
        "reason",
        "retrieval_latency",
        "generation_latency",
        "judge_latency",
        "total_latency",
    ]
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv_if_exists(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def infer_badcase_reason(row: dict[str, Any]) -> str:
    expected_doc = str(row.get("expected_doc", ""))
    context_recall = row.get("context_recall", "")
    answer = str(row.get("answer", ""))
    citation_present = str(row.get("citation_present", ""))
    faithfulness = float(row.get("faithfulness", 0) or 0)
    relevancy = float(row.get("answer_relevancy", 0) or 0)
    hallucination = float(row.get("hallucination_risk", 0) or 0)
    citation_score = float(row.get("citation_score", 0) or 0)

    if expected_doc == "NONE":
        if "资料中没有找到" in answer or "没有找到" in answer:
            return "问题超出知识库"
        return "模型生成问题"
    if context_recall != "" and float(context_recall) == 0:
        return "检索问题"
    if context_recall != "" and 0 < float(context_recall) < 1:
        return "切分问题"
    if citation_present in {"False", "false", "0"} or citation_score < 3:
        return "Prompt问题"
    if faithfulness < 4 or hallucination > 2:
        return "模型生成问题"
    if relevancy < 4:
        return "模型生成问题"
    return "文档问题"


def build_badcase_report(
    generation_rows: list[dict[str, Any]],
    retrieval_rows: list[dict[str, str]],
) -> str:
    failed_rows = [
        row for row in generation_rows
        if str(row.get("passed")) not in {"True", "true", "1"}
    ]
    total = len(generation_rows)
    passed = total - len(failed_rows)

    retrieval_scored = [row for row in retrieval_rows if row.get("expected_doc") != "NONE"]
    retrieval_hits = sum(1 for row in retrieval_scored if row.get("expected_doc_hit") == "True")
    retrieval_hit_rate = retrieval_hits / len(retrieval_scored) * 100 if retrieval_scored else 0

    reason_counts: dict[str, int] = {}
    for row in failed_rows:
        reason = infer_badcase_reason(row)
        row["badcase_reason"] = reason
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    avg_relevancy = average_float(generation_rows, "answer_relevancy")
    avg_faithfulness = average_float(generation_rows, "faithfulness")
    avg_citation = average_float(generation_rows, "citation_score")
    avg_hallucination = average_float(generation_rows, "hallucination_risk")

    lines = [
        "# RAG Badcase Report",
        "",
        "## Summary",
        "",
        f"- Generation cases: {total}",
        f"- Passed: {passed}",
        f"- Failed: {len(failed_rows)}",
        f"- Pass rate: {passed / total * 100:.2f}%" if total else "- Pass rate: 0.00%",
        f"- Retrieval expected-doc hit rate: {retrieval_hit_rate:.2f}%",
        f"- Avg answer relevancy: {avg_relevancy:.2f}/5",
        f"- Avg faithfulness: {avg_faithfulness:.2f}/5",
        f"- Avg citation score: {avg_citation:.2f}/5",
        f"- Avg hallucination risk: {avg_hallucination:.2f}/5",
        "",
        "## Badcase Attribution",
        "",
        "| Attribution Type | Count |",
        "|---|---:|",
    ]
    for reason, count in sorted(reason_counts.items()):
        lines.append(f"| {reason} | {count} |")

    lines.extend(
        [
            "",
            "## Failed Cases",
            "",
            "| Case ID | Category | Attribution | Relevancy | Faithfulness | Citation | Hallucination | Reason |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in failed_rows:
        reason_text = str(row.get("reason", "")).replace("|", "/")
        lines.append(
            f"| {row.get('case_id')} | {row.get('category')} | {row.get('badcase_reason')} | "
            f"{float(row.get('answer_relevancy', 0) or 0):.1f} | "
            f"{float(row.get('faithfulness', 0) or 0):.1f} | "
            f"{float(row.get('citation_score', 0) or 0):.1f} | "
            f"{float(row.get('hallucination_risk', 0) or 0):.1f} | {reason_text} |"
        )

    lines.extend(
        [
            "",
            "## Attribution Rules",
            "",
            "- 文档问题: expected answer 可能不在资料中，或资料本身不完整。",
            "- 切分问题: 只召回了部分 expected_doc，可能需要调整 chunk size/overlap。",
            "- 检索问题: expected_doc 没有进入 top-k。",
            "- Prompt问题: 召回正确但没有引用来源，或回答格式没有遵守要求。",
            "- 模型生成问题: 召回正确但回答不相关、不忠实或疑似幻觉。",
            "- 问题超出知识库: expected_doc 为 NONE，理想回答应说明资料不足。",
        ]
    )
    return "\n".join(lines) + "\n"


def average_float(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row.get(key, 0) or 0) for row in rows]
    return sum(values) / len(values) if values else 0.0


def save_badcase_report(
    generation_rows: list[dict[str, Any]],
    retrieval_path: Path = RETRIEVAL_RESULT_FILE,
    report_path: Path = BADCASE_REPORT_FILE,
) -> None:
    retrieval_rows = load_csv_if_exists(retrieval_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_badcase_report(generation_rows, retrieval_rows),
        encoding="utf-8",
    )


def print_summary(rows: list[dict[str, Any]]) -> None:
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"] is True)
    print("=" * 60)
    print(f"Total cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Pass rate: {passed / total * 100:.2f}%" if total else "Pass rate: 0.00%")
    print(f"Avg answer relevancy: {average_float(rows, 'answer_relevancy'):.2f}/5")
    print(f"Avg faithfulness: {average_float(rows, 'faithfulness'):.2f}/5")
    print(f"Avg citation score: {average_float(rows, 'citation_score'):.2f}/5")
    print(f"Avg hallucination risk: {average_float(rows, 'hallucination_risk'):.2f}/5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG generation quality")
    parser.add_argument("--answer-model", default="deepseek-v4-flash")
    parser.add_argument("--judge-model", default="deepseek-v4-flash")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--output", default=str(RESULT_FILE))
    parser.add_argument("--badcase-report", default=str(BADCASE_REPORT_FILE))
    args = parser.parse_args()

    cases = load_cases()
    if args.limit is not None:
        cases = cases[: args.limit]

    rows = []
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case.case_id}")
        row = evaluate_case(
            case=case,
            answer_model=args.answer_model,
            judge_model=args.judge_model,
            top_k=args.top_k,
            rebuild=args.rebuild and index == 1,
        )
        rows.append(row)
        print(
            f"  passed={row['passed']} relevancy={row['answer_relevancy']} "
            f"faithfulness={row['faithfulness']} citation={row['citation_score']} "
            f"hallucination={row['hallucination_risk']}"
        )

    output_path = Path(args.output)
    save_results(rows, output_path)
    save_badcase_report(rows, report_path=Path(args.badcase_report))
    print_summary(rows)
    print(f"Saved: {output_path}")
    print(f"Badcase report: {args.badcase_report}")


if __name__ == "__main__":
    main()
