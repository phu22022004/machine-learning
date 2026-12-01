"""
MCTS/UCT trên chuỗi suy luận của tác tử (A.3). Xem trực giác, công thức UCT
và ví dụ số ở tài liệu kế hoạch mục 3.5, và chứng minh B.4 cho việc lựa chọn c.

Bản tối thiểu (crash plan mục 2.1): c = sqrt(2), k = 2 nhánh con, độ sâu tối đa 3,
8 vòng lặp, value = verifier luật (rule_based_verifier). Chỉ nên chạy trên một
tập con nhỏ câu hỏi (~30 câu) vì rất tốn lời gọi LLM so với ReAct/SC/BoN.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

from .llm_client import ChatResult
from .sampling import normalize_answer
from .sql_tool import sql_query
from .doc_search import doc_search_as_observation
from .sandbox import python_exec

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\[(.*)\]", re.S)
FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.S)


class Node:
    def __init__(self, messages: list[dict], parent: "Node | None" = None, terminal_answer: str | None = None):
        self.messages = messages            # lịch sử hội thoại dẫn tới node này
        self.parent = parent
        self.children: list[Node] = []
        self.N = 0                           # số lần được thăm
        self.W = 0.0                         # tổng phần thưởng tích luỹ
        self.terminal_answer = terminal_answer  # None nếu chưa phải lá kết thúc

    @property
    def is_terminal(self) -> bool:
        return self.terminal_answer is not None

    def uct(self, c: float = math.sqrt(2)) -> float:
        """Công thức UCT: khai thác (Q trung bình) + khám phá (bonus theo ln N(cha)/N(con))."""
        if self.N == 0:
            return float("inf")  # ưu tiên thăm node chưa từng thăm (xem mục 3.5)
        return self.W / self.N + c * math.sqrt(math.log(self.parent.N) / self.N)


def _apply_tool(db_path: str, tool_name: str, arg: str) -> str:
    if tool_name == "sql_query":
        return sql_query(db_path, arg).as_observation()
    if tool_name == "python_exec":
        r = python_exec(arg)
        return r.output if r.ok else f"ERROR: {r.error}"
    if tool_name == "doc_search":
        return doc_search_as_observation(db_path, arg)
    return "ERROR: tool không tồn tại"


def _propose_steps(llm, messages: list[dict], k: int, temperature: float = 0.9) -> list[tuple[str, ChatResult]]:
    """Expansion: sinh k bước tiếp theo bằng cách gọi LLM k lần với temperature > 0."""
    outs = []
    for _ in range(k):
        result = llm.chat(messages, temperature=temperature, stop=["Observation:"])
        outs.append((result.text, result))
    return outs


def mcts(
    question: str,
    llm,
    db_path: str,
    verifier,                 # hàm (ReactTrace-like, db_path) -> bool, dùng làm value function
    system_prompt: str,
    iterations: int = 8,
    k: int = 2,
    max_depth: int = 3,
    c: float = math.sqrt(2),
) -> dict:
    root = Node(messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ])
    total_tokens = 0

    for _ in range(iterations):
        node = root
        depth = 0
        # 1) Selection: đi xuống theo UCT đến khi gặp lá chưa mở rộng hoặc node kết thúc
        while node.children and not node.is_terminal:
            node = max(node.children, key=lambda ch: ch.uct(c))
            depth += 1

        # 2) Expansion: nếu chưa kết thúc và chưa chạm độ sâu tối đa, sinh k bước con
        if not node.is_terminal and depth < max_depth:
            for text, result in _propose_steps(llm, node.messages, k):
                total_tokens += result.total_tokens
                new_messages = node.messages + [{"role": "assistant", "content": text}]
                final_match = FINAL_RE.search(text)
                if final_match:
                    child = Node(new_messages, parent=node, terminal_answer=final_match.group(1).strip())
                else:
                    action_match = ACTION_RE.search(text)
                    if action_match:
                        tool_name, arg = action_match.group(1), action_match.group(2)
                        obs = _apply_tool(db_path, tool_name, arg)
                    else:
                        obs = "ERROR: không đọc được Action."
                    new_messages = new_messages + [{"role": "user", "content": f"Observation: {obs}"}]
                    child = Node(new_messages, parent=node)
                node.children.append(child)
            if node.children:
                node = random.choice(node.children)

        # 3) Evaluation: chấm điểm node bằng verifier (0 hoặc 1), xem mục 3.5
        reward = 0.0
        if node.is_terminal:
            fake_trace = type("T", (), {"answer": node.terminal_answer, "steps": [
                {"observation": m["content"]} for m in node.messages if m["role"] == "user"
            ]})
            reward = 1.0 if verifier(fake_trace, db_path) else 0.0

        # 4) Backpropagation: cộng dồn ngược lên các node cha
        while node is not None:
            node.N += 1
            node.W += reward
            node = node.parent

    # Chọn lá kết thúc có Q cao nhất đã tìm thấy (duyệt toàn cây)
    best_terminal, best_q = None, -1.0
    stack = [root]
    while stack:
        n = stack.pop()
        if n.is_terminal and n.N > 0 and n.W / n.N > best_q:
            best_terminal, best_q = n, n.W / n.N
        stack.extend(n.children)

    return {
        "answer": normalize_answer(best_terminal.terminal_answer) if best_terminal else None,
        "root": root,
        "total_tokens": total_tokens,
    }
