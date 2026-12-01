"""
Self-consistency (A.2, bỏ phiếu đa số) và best-of-n + verifier (A.2).
Xem trực giác và công thức ở tài liệu kế hoạch mục 3.3, 3.4 và B.2, B.3.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass

from .react_agent import ReactTrace, react

_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def normalize_answer(answer: str | None) -> float | None:
    """Lấy con số đầu tiên trong câu trả lời và làm tròn 2 chữ số, để '1,79' và
    '1.7900' được coi là cùng một đáp án (nếu không chuẩn hoá, self-consistency
    sẽ đếm nhầm thành hai đáp án khác nhau — xem lưu ý ở tài liệu mục 3.3)."""
    if not answer:
        return None
    m = _NUMBER_RE.search(answer)
    if not m:
        return None
    return round(float(m.group().replace(",", ".")), 2)


@dataclass
class SamplingResult:
    answer: float | None
    traces: list[ReactTrace]
    total_tokens: int


def self_consistency(question: str, llm, db_path: str, n: int = 8, temperature: float = 0.7) -> SamplingResult:
    """Lấy mẫu n lời giải độc lập, chọn đáp án xuất hiện nhiều phiếu nhất (B.2)."""
    traces = [react(question, llm, db_path, temperature=temperature) for _ in range(n)]
    votes = Counter(normalize_answer(t.answer) for t in traces)
    votes.pop(None, None)
    best = votes.most_common(1)[0][0] if votes else None
    return SamplingResult(answer=best, traces=traces, total_tokens=sum(t.tokens for t in traces))


def rule_based_verifier(trace: ReactTrace, db_path: str) -> bool:
    """Verifier đơn giản dựa trên luật (A.2/B.3): chấp nhận lời giải khi
    (1) có Final Answer là một con số, và
    (2) con số đó xuất hiện trong ít nhất một observation đã quan sát được
        (tức không phải "ảo giác", lỗi E5 trong bảng phân loại C.4).
    Xem src/sampling_verifier_notes.md nếu muốn thêm luật kiểm tra nguồn (source_id).
    """
    value = normalize_answer(trace.answer)
    if value is None:
        return False
    all_obs = " ".join(step.get("observation", "") for step in trace.steps)
    return str(value) in all_obs or f"{value:.1f}" in all_obs or f"{value:.0f}" in all_obs


def best_of_n(
    question: str,
    llm,
    db_path: str,
    n: int = 8,
    temperature: float = 0.7,
    verifier=rule_based_verifier,
    fallback: str = "random_pool",  # 'random_pool' (giả định b, B.3) hoặc 'reject' (giả định a)
) -> SamplingResult:
    """Lấy n lời giải, chọn ngẫu nhiên một lời giải trong số được verifier chấp nhận.

    Nếu KHÔNG lời giải nào được chấp nhận, áp dụng `fallback`:
      - 'reject': trả về None (coi là sai, giả định (a) ở B.3).
      - 'random_pool': chọn ngẫu nhiên trong toàn bộ n lời giải (giả định (b) ở B.3).
    """
    traces = [react(question, llm, db_path, temperature=temperature) for _ in range(n)]
    accepted = [t for t in traces if verifier(t, db_path)]
    total_tokens = sum(t.tokens for t in traces)

    if accepted:
        chosen = random.choice(accepted)
        return SamplingResult(answer=normalize_answer(chosen.answer), traces=traces, total_tokens=total_tokens)
    if fallback == "random_pool" and traces:
        chosen = random.choice(traces)
        return SamplingResult(answer=normalize_answer(chosen.answer), traces=traces, total_tokens=total_tokens)
    return SamplingResult(answer=None, traces=traces, total_tokens=total_tokens)
