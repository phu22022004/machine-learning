"""
A.3: Tìm kiếm cây Monte Carlo (MCTS) với quy tắc UCT trên không gian các bước suy luận.

Trực giác:
  ReAct "tham lam" đi một đường duy nhất: một bước sai (chọn nhầm chỉ tiêu, SQL lỗi)
  là cả lời giải hỏng. MCTS coi mỗi bước Thought+Action là một nước đi trong cây:
    - Nút  = trạng thái hội thoại (câu hỏi + các bước + Observation đã có).
    - Cạnh = một bước do LLM đề xuất (LLM đóng vai CHÍNH SÁCH ĐỀ XUẤT - proposal policy).
    - Giá trị một nút = điểm verifier của lời giải hoàn chỉnh đi qua nút đó
      (verifier đóng vai HÀM GIÁ TRỊ - value function).

  Mỗi vòng lặp có 4 pha:
    1. Selection   : từ gốc đi xuống, ở mỗi nút chọn con có UCT lớn nhất
                     UCT(s,a) = Q(s,a) + c * sqrt( ln N(s) / N(s,a) )
                     Q = điểm trung bình (khai thác), số hạng sau = thưởng khám phá
                     cho nhánh ít được thử. c = √2 như ở C.3.
    2. Expansion   : tại nút lá, gọi LLM sinh k bước con (temperature > 0 để khác nhau),
                     chạy tool cho từng bước để có Observation.
    3. Evaluation  : với 1 nút con mới: nếu đã là Final Answer -> chấm verifier ngay;
                     nếu chưa -> "rollout": cho ReAct chạy tiếp đến khi trả lời, rồi chấm.
    4. Backprop    : cộng điểm vào N, W của mọi nút trên đường về gốc.

  Dừng khi hết số vòng lặp HOẶC hết ngân sách token (để so sánh công bằng ở D.3).
  Đáp án cuối: bỏ phiếu có trọng số (theo điểm verifier) trên mọi lời giải hoàn chỉnh tìm được.

Tham khảo: Kocsis & Szepesvári 2006 (UCT); Zhou et al. 2024 "Language Agent Tree Search"
(LATS, arXiv:2310.04406) — ý tưởng gần nhất với cài đặt này.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

from .engine import run_one
from .llm_client import LLMRequest
from .react_agent import ReactTrace, apply_step, initial_messages, react_gen
from .sampling import verify_score, weighted_vote


class Node:
    def __init__(self, messages: list[dict], trace: ReactTrace, parent: "Node | None" = None,
                 depth: int = 0, terminal: bool = False, label: str = "ROOT"):
        self.messages = messages      # lịch sử hội thoại dẫn tới nút này
        self.trace = trace            # các bước đã đi trên đường gốc -> nút này
        self.parent = parent
        self.children: list[Node] = []
        self.depth = depth
        self.terminal = terminal      # True nếu bước cuối là Final Answer
        self.expanded = False
        self.N = 0                    # số lần được thăm
        self.W = 0.0                  # tổng phần thưởng
        self.label = label            # mô tả ngắn hành động (để in cây)

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N else 0.0

    def uct(self, c: float) -> float:
        if self.N == 0:
            return float("inf")       # nút chưa thăm luôn được ưu tiên
        return self.Q + c * math.sqrt(math.log(self.parent.N) / self.N)

    def to_dict(self, max_depth: int = 10) -> dict:
        d = {"label": self.label, "N": self.N, "Q": round(self.Q, 3), "terminal": self.terminal}
        if self.depth < max_depth and self.children:
            d["children"] = [ch.to_dict(max_depth) for ch in self.children]
        return d


def _label(trace: ReactTrace) -> str:
    s = trace.steps[-1] if trace.steps else {}
    if s.get("tool"):
        return f"{s['tool']}[{(s['arg'] or '')[:60]}]"
    return f"FINAL {trace.answer}" if trace.answer is not None else "BAD_FORMAT"


@dataclass
class MCTSResult:
    question: str
    answer: float | None
    chosen: ReactTrace | None
    total_tokens: int
    tool_calls: int
    iterations: int
    snapshots: list[dict] = field(default_factory=list)   # (tokens đã dùng, đáp án lúc đó) sau mỗi vòng
    candidates: list[tuple[ReactTrace, float]] = field(default_factory=list)
    tree: dict | None = None
    error_codes: list[str] = field(default_factory=list)


def mcts_gen(
    question: str,
    db_path: str,
    iterations: int = 12,
    k: int = 3,
    max_depth: int = 4,          # độ sâu tối đa của CÂY (số bước được mở rộng bằng MCTS)
    max_steps: int = 8,          # tổng số bước tối đa của một lời giải (cây + rollout)
    c: float = math.sqrt(2),
    token_budget: int | None = None,
    expand_temperature: float = 0.8,
    rollout_temperature: float = 0.7,
    seed: int = 0,
):
    rng = random.Random(seed)
    root = Node(initial_messages(question), ReactTrace(question=question))
    total_tokens = 0
    total_tool_calls = 0
    candidates: list[tuple[ReactTrace, float]] = []
    snapshots: list[dict] = []
    it = 0

    for it in range(1, iterations + 1):
        # ---------- 1) SELECTION ----------
        node = root
        while node.children and not node.terminal:
            unvisited = [ch for ch in node.children if ch.N == 0]
            node = rng.choice(unvisited) if unvisited else max(node.children, key=lambda ch: ch.uct(c))

        # ---------- 2) EXPANSION ----------
        if not node.terminal and not node.expanded and node.depth < max_depth:
            node.expanded = True
            results = yield LLMRequest(node.messages, temperature=expand_temperature,
                                       stop=["Observation:"], n=k)
            for r in results:
                tr = copy.deepcopy(node.trace)
                tr.add_usage(r)
                total_tokens += r.total_tokens
                before_tools = tr.tool_calls
                done, obs = apply_step(tr, r.text, db_path)
                total_tool_calls += tr.tool_calls - before_tools
                msgs = node.messages + [{"role": "assistant", "content": r.text}]
                if not done:
                    msgs = msgs + [{"role": "user", "content": f"Observation: {obs}"}]
                node.children.append(Node(msgs, tr, parent=node, depth=node.depth + 1,
                                          terminal=done, label=_label(tr)))
            node = rng.choice(node.children)

        # ---------- 3) EVALUATION ----------
        if node.terminal:
            value = verify_score(node.trace, db_path)
            candidates.append((node.trace, value))
        else:
            # Rollout: ReAct chạy tiếp từ nút này đến khi có Final Answer (hoặc hết bước).
            start = copy.deepcopy(node.trace)
            tokens_before, tools_before = start.tokens, start.tool_calls
            rtrace = yield from react_gen(
                question, db_path, max_steps=max(1, max_steps - node.depth),
                temperature=rollout_temperature, start_messages=node.messages, trace=start,
            )
            total_tokens += rtrace.tokens - tokens_before
            total_tool_calls += rtrace.tool_calls - tools_before
            value = verify_score(rtrace, db_path) if rtrace.answer is not None else 0.0
            if rtrace.answer is not None:
                candidates.append((rtrace, value))

        # ---------- 4) BACKPROPAGATION ----------
        n = node
        while n is not None:
            n.N += 1
            n.W += value
            n = n.parent

        ans, _ = weighted_vote([t for t, _ in candidates], [s for _, s in candidates])
        snapshots.append({"iteration": it, "tokens": total_tokens, "tool_calls": total_tool_calls, "answer": ans})
        if token_budget is not None and total_tokens >= token_budget:
            break

    ans, chosen = weighted_vote([t for t, _ in candidates], [s for _, s in candidates])
    errors = sorted({e for t, _ in candidates for e in t.error_codes})
    return MCTSResult(question=question, answer=ans, chosen=chosen, total_tokens=total_tokens,
                      tool_calls=total_tool_calls, iterations=it, snapshots=snapshots,
                      candidates=candidates, tree=root.to_dict(), error_codes=errors)


def mcts(question: str, llm, db_path: str, **kwargs) -> MCTSResult:
    """Chạy MCTS cho MỘT câu hỏi (tiện để thử / in cây)."""
    return run_one(mcts_gen(question, db_path, **kwargs), llm)


def print_tree(tree: dict, indent: int = 0, max_depth: int = 3) -> None:
    """In cây MCTS dạng thụt lề: N = số lần thăm, Q = điểm trung bình."""
    print("  " * indent + f"- [{tree['N']} | Q={tree['Q']}] {tree['label']}")
    if indent < max_depth:
        for ch in tree.get("children", []):
            print_tree(ch, indent + 1, max_depth)
