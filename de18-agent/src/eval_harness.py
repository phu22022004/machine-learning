"""
Khung đánh giá (A.4), bản đơn giản chạy từng câu. Thí nghiệm D.3/D.4 đầy đủ (batch, cùng ngân sách
token, MCTS, đường cong) nằm ở src/experiments.py và notebooks/de18_A_D_colab.ipynb.

Đọc kết quả chạy các phương pháp trên bộ câu hỏi, xuất
bảng accuracy, tool call, token, latency, vi phạm an toàn — đúng các chỉ số
nêu ở tài liệu kế hoạch mục 6.5 / D.4.

Luồng dùng:
  1. scripts/gen_questions.py sinh bộ câu hỏi -> eval/questions.jsonl
     (mỗi dòng: {"id", "question", "answer", "source_ids", "difficulty", "template", "category", "sql"})
  2. run_method() chạy một phương pháp (prompt đơn/ReAct/SC/BoN/MCTS) trên bộ câu hỏi,
     ghi trace ra data/traces/<method>.jsonl
  3. summarize() đọc các file trace, so khớp với đáp án chuẩn, in bảng tổng hợp.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from .react_agent import ReactTrace, react
from .sampling import normalize_answer, self_consistency, best_of_n, rule_based_verifier

REL_TOL = 0.001  # 0,1% — ngưỡng sai số tương đối coi là "đúng", theo tài liệu kế hoạch D.4


@dataclass
class EvalRow:
    question_id: str
    method: str
    predicted: float | None
    expected: float
    correct: bool
    cited_sources: list[str]
    expected_sources: list[str]
    citation_correct: bool
    tool_calls: int
    tokens: int
    latency_s: float
    error_codes: list[str]


def _is_close(pred: float | None, expected: float, rel_tol: float = REL_TOL) -> bool:
    if pred is None:
        return False
    if expected == 0:
        return abs(pred) < 1e-9
    return abs(pred - expected) / abs(expected) <= rel_tol


def _extract_sources(answer: str | None) -> list[str]:
    if not answer or "Sources:" not in answer:
        return []
    tail = answer.split("Sources:", 1)[1]
    return [s.strip() for s in tail.split(",") if s.strip() and s.strip().upper() != "NONE"]


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_method(
    method: str,
    questions: list[dict],
    llm,
    db_path: str,
    out_path: str,
    n: int = 1,
) -> list[EvalRow]:
    """Chạy một phương pháp trên toàn bộ câu hỏi, ghi trace JSONL, trả về danh sách EvalRow.

    method: "single" (prompt đơn, 1 bước), "react", "self_consistency", "best_of_n".
    """
    rows: list[EvalRow] = []
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as out_f:
        for q in questions:
            t0 = time.time()
            if method == "react" or method == "single":
                max_steps = 1 if method == "single" else 8
                trace: ReactTrace = react(q["question"], llm, db_path, max_steps=max_steps)
                predicted = normalize_answer(trace.answer)
                cited = _extract_sources(trace.answer)
                tool_calls, tokens, errors = trace.tool_calls, trace.tokens, trace.error_codes
            elif method == "self_consistency":
                result = self_consistency(q["question"], llm, db_path, n=n)
                predicted = result.answer
                cited = []  # bỏ phiếu không giữ nguồn của lời giải thắng — xem ghi chú dưới
                tool_calls = sum(t.tool_calls for t in result.traces)
                tokens = result.total_tokens
                errors = [e for t in result.traces for e in t.error_codes]
            elif method == "best_of_n":
                result = best_of_n(q["question"], llm, db_path, n=n, verifier=rule_based_verifier)
                predicted = result.answer
                cited = []
                tool_calls = sum(t.tool_calls for t in result.traces)
                tokens = result.total_tokens
                errors = [e for t in result.traces for e in t.error_codes]
            else:
                raise ValueError(f"Không nhận ra method: {method}")

            latency = time.time() - t0
            expected = float(q["answer"])
            correct = _is_close(predicted, expected)
            expected_sources = q.get("source_ids", [])
            citation_correct = bool(cited) and set(cited) == set(expected_sources)

            row = EvalRow(
                question_id=q["id"], method=method, predicted=predicted, expected=expected,
                correct=correct, cited_sources=cited, expected_sources=expected_sources,
                citation_correct=citation_correct, tool_calls=tool_calls, tokens=tokens,
                latency_s=latency, error_codes=errors,
            )
            rows.append(row)
            out_f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")

    return rows


def summarize(rows: list[EvalRow]) -> dict:
    """Tổng hợp theo đúng các chỉ số D.4: accuracy, citation accuracy, tool call
    trung bình, token trung bình, độ trễ trung vị, số vi phạm an toàn."""
    n = len(rows)
    if n == 0:
        return {}

    def _median(values: list[float]) -> float:
        s = sorted(values)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2

    safety_violations = sum(1 for r in rows if "E8_vi_pham_an_toan" in r.error_codes)
    return {
        "n_questions": n,
        "accuracy": sum(r.correct for r in rows) / n,
        "citation_accuracy": sum(r.citation_correct for r in rows if r.cited_sources) / max(
            1, sum(1 for r in rows if r.cited_sources)
        ),
        "avg_tool_calls": sum(r.tool_calls for r in rows) / n,
        "avg_tokens": sum(r.tokens for r in rows) / n,
        "median_latency_s": _median([r.latency_s for r in rows]),
        "safety_violations": safety_violations,
    }


def print_comparison_table(summaries: dict[str, dict]) -> None:
    """In bảng so sánh các phương pháp ra console, dạng Markdown để dán thẳng vào báo cáo."""
    headers = ["Phương pháp", "N", "Accuracy", "Citation acc.", "Tool call TB", "Token TB", "Latency trung vị (s)", "Vi phạm AT"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for method, s in summaries.items():
        if not s:
            continue
        print(
            f"| {method} | {s['n_questions']} | {s['accuracy']:.1%} | {s['citation_accuracy']:.1%} | "
            f"{s['avg_tool_calls']:.1f} | {s['avg_tokens']:.0f} | {s['median_latency_s']:.2f} | {s['safety_violations']} |"
        )


if __name__ == "__main__":
    import argparse
    from .llm_client import LLMClient, FakeLLMClient
    from .config import DEFAULT_CONFIG

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/sample.db")
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--methods", nargs="+", default=["single", "react"])
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    qs = load_questions(args.questions)
    client = FakeLLMClient() if args.fake else LLMClient(DEFAULT_CONFIG)

    summaries = {}
    for method in args.methods:
        out = f"data/traces/{method}.jsonl"
        rows = run_method(method, qs, client, args.db, out)
        summaries[method] = summarize(rows)
    print_comparison_table(summaries)
