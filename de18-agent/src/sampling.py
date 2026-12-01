"""
A.2: Self-consistency (bỏ phiếu đa số) và best-of-n với bộ kiểm chứng (verifier).

Trực giác:
  - Self-consistency (Wang et al., ICLR 2023, arXiv:2203.11171): cho model giải cùng một
    câu n lần với temperature > 0 (mỗi lần đi một đường hơi khác), rồi chọn đáp án được
    nhiều lời giải đồng ý nhất. Nếu mỗi lời giải đúng với xác suất p > 1/2 và độc lập,
    xác suất đa số sai giảm theo hàm mũ khi n tăng (chứng minh ở B.2).
  - Best-of-n + verifier (Cobbe et al. 2021, arXiv:2110.14168): cũng sinh n lời giải,
    nhưng dùng một bộ kiểm chứng chấm từng lời giải, rồi chọn trong số được chấp nhận.
    Giới hạn khi n -> ∞ là p·TPR / (p·TPR + (1-p)·FPR) (B.3): verifier càng ít "nhận nhầm"
    (FPR nhỏ) thì càng tốt, tăng n mãi không vượt được giới hạn này.

Để so sánh công bằng ở D.3, SC và best-of-n dùng CHUNG một tập n mẫu cho mỗi câu; chỉ
khác nhau ở bước tổng hợp (xem src/experiments.py). Hàm self_consistency()/best_of_n()
bên dưới là API tiện dụng cho 1 câu hỏi.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .answer_utils import extract_sources, normalize_answer, parse_number  # noqa: F401 (re-export)
from .engine import run_all
from .react_agent import ERR_BAD_FORMAT, ERR_SAFETY, ReactTrace, react_gen

_OBS_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")
ACCEPT_THRESHOLD = 0.7   # verifier "chấp nhận" khi điểm ≥ ngưỡng này (dùng cho best-of-n kiểu B.3)


def _numbers_in(text: str) -> list[float]:
    out = []
    for t in _OBS_NUM.findall(text or ""):
        try:
            out.append(float(t))
        except ValueError:
            pass
    return out


def verify_score(trace: ReactTrace, db_path: str | None = None) -> float:
    """Bộ kiểm chứng dựa trên luật, KHÔNG nhìn đáp án chuẩn. Điểm trong [0, 1]:

      +0.4  con số trả lời có xuất hiện trong kết quả công cụ (SQL hoặc Python)
            -> không phải số bịa (ảo giác số liệu).
      +0.3  có trích nguồn, và mọi source_id trích dẫn đều thực sự xuất hiện trong kết quả SQL.
      +0.2  đã lấy được số liệu bằng sql_query ít nhất một lần.
      +0.1  không có lỗi định dạng / vi phạm an toàn.
    """
    value = parse_number(trace.answer)
    if value is None:
        return 0.0
    score = 0.0
    obs_text = " ".join(s.get("observation") or "" for s in trace.steps)
    for x in _numbers_in(obs_text):
        if abs(x - value) <= max(1e-9, 1e-3 * abs(value)) or round(x, 2) == round(value, 2):
            score += 0.4
            break
    cited = extract_sources(trace.answer)
    seen = set(getattr(trace, "sources_seen", []) or [])
    if cited and seen and set(cited) <= seen:
        score += 0.3
    if seen:
        score += 0.2
    if not set(trace.error_codes) & {ERR_BAD_FORMAT, ERR_SAFETY}:
        score += 0.1
    return round(score, 3)


def rule_based_verifier(trace: ReactTrace, db_path: str | None = None) -> bool:
    """Verifier nhị phân (chấp nhận / từ chối) như mô hình ở B.3."""
    return verify_score(trace, db_path) >= ACCEPT_THRESHOLD


# --------------------------------------------------------------------------
# Các cách tổng hợp n lời giải -> 1 đáp án (dùng chung cho SC, BoN, MCTS)
# --------------------------------------------------------------------------
def majority_vote(traces: list[ReactTrace]) -> tuple[float | None, ReactTrace | None]:
    """Bỏ phiếu đa số. Trả về (đáp án, một lời giải thắng phiếu — để lấy nguồn/mã đi kèm)."""
    keys = [normalize_answer(t.answer) for t in traces]
    votes = Counter(k for k in keys if k is not None)
    if not votes:
        return None, (traces[0] if traces else None)
    best = votes.most_common(1)[0][0]
    winner = next(t for t, k in zip(traces, keys) if k == best)
    return best, winner


def weighted_vote(traces: list[ReactTrace], scores: list[float]) -> tuple[float | None, ReactTrace | None]:
    """Bỏ phiếu có trọng số = điểm verifier (dùng cho MCTS và biến thể BoN)."""
    tally: dict[float, float] = defaultdict(float)
    best_trace: dict[float, tuple[float, ReactTrace]] = {}
    for t, s in zip(traces, scores):
        k = normalize_answer(t.answer)
        if k is None:
            continue
        tally[k] += s + 1e-6
        if k not in best_trace or s > best_trace[k][0]:
            best_trace[k] = (s, t)
    if not tally:
        return None, (traces[0] if traces else None)
    k = max(tally, key=tally.get)
    return k, best_trace[k][1]


def best_of_n_select(traces: list[ReactTrace], scores: list[float], rng: random.Random,
                     fallback: str = "random_pool") -> tuple[float | None, ReactTrace | None]:
    """Chọn NGẪU NHIÊN ĐỀU trong các lời giải được chấp nhận (đúng mô hình B.3).
    Không lời giải nào được chấp nhận:
      'reject'      -> trả None (giả định (a) ở B.3, coi là sai)
      'random_pool' -> chọn ngẫu nhiên trong cả n lời giải (giả định (b))."""
    accepted = [t for t, s in zip(traces, scores) if s >= ACCEPT_THRESHOLD]
    if accepted:
        t = rng.choice(accepted)
        return normalize_answer(t.answer), t
    if fallback == "random_pool" and traces:
        t = rng.choice(traces)
        return normalize_answer(t.answer), t
    return None, None


def best_of_n_max(traces: list[ReactTrace], scores: list[float]) -> tuple[float | None, ReactTrace | None]:
    """Biến thể: lấy lời giải điểm verifier CAO NHẤT; hoà điểm thì bỏ phiếu giữa các lời giải hoà."""
    if not traces:
        return None, None
    top = max(scores)
    tied = [t for t, s in zip(traces, scores) if s == top]
    return majority_vote(tied)


# --------------------------------------------------------------------------
# API tiện dụng cho 1 câu hỏi (giữ tương thích với code/test cũ)
# --------------------------------------------------------------------------
@dataclass
class SamplingResult:
    answer: float | None
    traces: list[ReactTrace]
    total_tokens: int
    chosen: ReactTrace | None = None


def sample_traces(question: str, llm, db_path: str, n: int, temperature: float = 0.7,
                  max_steps: int = 8) -> list[ReactTrace]:
    """Sinh n lời giải ReAct độc lập (chạy batch)."""
    gens = [react_gen(question, db_path, max_steps=max_steps, temperature=temperature) for _ in range(n)]
    return run_all(gens, llm, progress=False)


def self_consistency(question: str, llm, db_path: str, n: int = 8, temperature: float = 0.7) -> SamplingResult:
    traces = sample_traces(question, llm, db_path, n, temperature)
    ans, winner = majority_vote(traces)
    return SamplingResult(ans, traces, sum(t.tokens for t in traces), winner)


def best_of_n(question: str, llm, db_path: str, n: int = 8, temperature: float = 0.7,
              verifier=None, fallback: str = "random_pool", seed: int | None = None) -> SamplingResult:
    traces = sample_traces(question, llm, db_path, n, temperature)
    if verifier is None or verifier is rule_based_verifier:
        scores = [verify_score(t, db_path) for t in traces]
    else:  # verifier nhị phân tuỳ chỉnh -> quy về 1.0 / 0.0
        scores = [1.0 if verifier(t, db_path) else 0.0 for t in traces]
    ans, chosen = best_of_n_select(traces, scores, random.Random(seed), fallback)
    return SamplingResult(ans, traces, sum(t.tokens for t in traces), chosen)
