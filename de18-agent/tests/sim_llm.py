"""
LLM giả lập "có chút thông minh" để chạy thử TOÀN BỘ pipeline thí nghiệm (ReAct, SC, BoN,
MCTS, đường cong ngân sách, xuất trace C.4) mà không cần GPU.

Hành vi: bước 1 gọi doc_search, bước 2 chạy câu SQL chuẩn (lấy từ bộ câu hỏi), bước 3 trả
lời. Với temperature > 0, mỗi bước có xác suất làm sai (bịa số, SQL sai, quên định dạng),
để SC/BoN/MCTS có cái mà sửa. KHÔNG phản ánh chất lượng model thật.
"""

from __future__ import annotations

import random
import re

from src.llm_client import ChatResult, LLMRequest


class SimLLM:
    def __init__(self, questions: list[dict], p_ok: float = 0.6, seed: int = 0):
        self.by_q = {q["question"]: q for q in questions}
        self.p_ok = p_ok
        self.rng = random.Random(seed)

    def _reply(self, messages: list[dict], temperature: float) -> str:
        user_q = next(m["content"] for m in messages if m["role"] == "user")
        q = self.by_q.get(user_q)
        n_assist = sum(1 for m in messages if m["role"] == "assistant")
        ok = temperature == 0 or self.rng.random() < self.p_ok
        if "KHÔNG có công cụ" in messages[0]["content"]:      # baseline lời nhắc đơn
            return f"Final Answer: {self.rng.randint(1, 1000)} | Sources: NONE"
        if q is None:
            return "Final Answer: 0 | Sources: NONE"
        if n_assist == 0:
            return "Thought: tìm chỉ tiêu.\nAction: doc_search[" + user_q[:40] + "]"
        if n_assist == 1:
            if not ok and self.rng.random() < 0.5:
                return "Thought: thử SQL.\nAction: sql_query[SELECT value FROM observations WHERE indicator_id='khong_co']"
            src = q["source_ids"][0]
            return (f"Thought: lấy số liệu.\nAction: sql_query[SELECT ({q['sql']}) AS v, '{src}' AS source_id]")
        last_obs = messages[-1]["content"]
        m = re.search(r"\((-?[\d.e+-]+),", last_obs)
        if m and ok:
            return f"Final Answer: {round(float(m.group(1)), 2)} | Sources: {q['source_ids'][0]}"
        if self.rng.random() < 0.3:
            return "Tôi nghĩ đáp án là khoảng 5"            # sai định dạng
        return f"Final Answer: {round(q['answer'] * 1.07 + 1, 2)} | Sources: {q['source_ids'][0]}"

    def chat(self, messages, temperature=0.0, stop=None) -> ChatResult:
        text = self._reply(messages, temperature)
        p = sum(len(m["content"]) for m in messages) // 4
        c = len(text) // 4
        return ChatResult(text, p + c, p, c)

    def chat_batch(self, requests: list[LLMRequest]):
        return [[self.chat(r.messages, r.temperature) for _ in range(r.n)] for r in requests]
