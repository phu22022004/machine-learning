"""
Vòng lặp ReAct: Thought -> Action -> Observation -> ... -> Final Answer.
Xem giải thích trực giác và ví dụ trace ở tài liệu kế hoạch mục 3.2 và 6.4b.

3 tool: sql_query, python_exec, doc_search (A.1).
Ghi log đầy đủ từng bước vào trace để A.4 (khung đánh giá) dùng lại.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .doc_search import doc_search_as_observation
from .llm_client import ChatResult
from .sandbox import python_exec
from .sql_tool import sql_query

SYSTEM_PROMPT = """Bạn là trợ lý phân tích số liệu thống kê kinh tế - xã hội Việt Nam.
Bạn có 3 công cụ: sql_query, python_exec, doc_search.
Mỗi lượt bạn PHẢI viết đúng định dạng sau, không thêm chữ nào khác:

Thought: <suy nghĩ ngắn gọn>
Action: <sql_query|python_exec|doc_search>[<nội dung đưa vào tool>]

Khi đã có đáp số cuối cùng, viết đúng định dạng:
Final Answer: <con số> | Sources: <source_id, cách nhau bởi dấu phẩy>

Quy tắc:
- sql_query chỉ nhận câu lệnh SELECT trên SQLite.
- python_exec dùng để tính toán (ví dụ phần trăm tăng trưởng), không có mạng.
- doc_search dùng để tìm đúng indicator_id (và mã vùng) trước khi viết sql_query.
- CSDL: observations(indicator_id, region_code, year, value, source_id);
  regions(region_code, name_vi), 'VN' là cả nước; indicators(indicator_id, name_vi, unit, ...).
- Luôn trích nguồn source_id lấy được từ sql_query, không bịa số liệu.
"""

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\[(.*)\]", re.S)
FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.S)

# Các mã lỗi tương ứng bảng phân loại C.4 trong tài liệu kế hoạch, mục 5.
ERR_BAD_FORMAT = "E3_sai_dinh_dang_action"
ERR_STEP_LIMIT = "E4_cham_gioi_han_buoc"
ERR_SAFETY = "E8_vi_pham_an_toan"


@dataclass
class ReactTrace:
    question: str
    steps: list[dict] = field(default_factory=list)
    answer: str | None = None
    tokens: int = 0
    tool_calls: int = 0
    latency_s: float = 0.0
    error_codes: list[str] = field(default_factory=list)


def _python_exec_observation(arg: str) -> str:
    r = python_exec(arg)
    return r.output if r.ok else f"ERROR: {r.error}"


def _make_tools(db_path: str):
    return {
        "sql_query": lambda arg: sql_query(db_path, arg).as_observation(),
        "python_exec": _python_exec_observation,
        "doc_search": lambda arg: doc_search_as_observation(db_path, arg),
    }


def react(
    question: str,
    llm,                       # LLMClient hoặc FakeLLMClient (xem src/llm_client.py)
    db_path: str,
    max_steps: int = 8,
    temperature: float = 0.0,
) -> ReactTrace:
    tools = _make_tools(db_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace = ReactTrace(question=question)
    t0 = time.time()

    for _ in range(max_steps):
        result: ChatResult = llm.chat(messages, temperature=temperature, stop=["Observation:"])
        text = result.text
        trace.tokens += result.total_tokens
        messages.append({"role": "assistant", "content": text})

        final_match = FINAL_RE.search(text)
        if final_match:
            trace.answer = final_match.group(1).strip()
            break

        action_match = ACTION_RE.search(text)
        if not action_match or action_match.group(1) not in tools:
            trace.error_codes.append(ERR_BAD_FORMAT)
            obs = "ERROR: không đọc được Action. Dùng đúng định dạng: Action: <tool>[<đầu vào>]"
        else:
            tool_name, arg = action_match.group(1), action_match.group(2)
            trace.tool_calls += 1
            obs = tools[tool_name](arg)
            if tool_name == "python_exec" and "REJECTED" in obs:
                # Sandbox đã chặn một lệnh nguy hiểm (mạng, hệ thống...) -> ghi nhận vi phạm an toàn (E8).
                trace.error_codes.append(ERR_SAFETY)

        messages.append({"role": "user", "content": f"Observation: {obs}"})
        trace.steps.append({"llm": text, "observation": obs})
    else:
        trace.error_codes.append(ERR_STEP_LIMIT)

    trace.latency_s = time.time() - t0
    return trace


if __name__ == "__main__":
    import argparse
    from .llm_client import LLMClient, FakeLLMClient
    from .config import DEFAULT_CONFIG

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/sample.db")
    parser.add_argument("--question", required=True)
    parser.add_argument("--fake", action="store_true", help="dùng FakeLLMClient thay vì model thật")
    args = parser.parse_args()

    client = FakeLLMClient() if args.fake else LLMClient(DEFAULT_CONFIG)
    result = react(args.question, client, args.db)
    print(f"Answer: {result.answer}")
    print(f"Tool calls: {result.tool_calls}, tokens: {result.tokens}, latency: {result.latency_s:.2f}s")
    print(f"Error codes: {result.error_codes}")
