"""
Vòng lặp ReAct (A.1): Thought -> Action -> Observation -> ... -> Final Answer.

Trực giác: thay vì bắt LLM "nhớ" số liệu (dễ bịa — ảo giác), ta cho nó suy nghĩ
(Thought), gọi công cụ (Action), đọc kết quả thật (Observation), lặp lại đến khi đủ
dữ kiện thì trả lời. Paper gốc: Yao et al., "ReAct: Synergizing Reasoning and
Acting in Language Models", ICLR 2023 (arXiv:2210.03629).

3 tool:
  sql_query   : truy vấn bảng số liệu (chỉ SELECT, CSDL mở chỉ-đọc)
  python_exec : chạy Python trong sandbox cô lập, không mạng (tính %, CAGR...)
  doc_search  : tra tài liệu mô tả chỉ tiêu -> biết indicator_id, mã vùng

Giới hạn: tối đa `max_steps` bước và `max_time_s` giây cho mỗi lời giải.

Hàm chính:
  react_gen(...)  : generator (xem src/engine.py) — dùng để chạy batch nhiều câu.
  react(...)      : chạy 1 câu, trả về ReactTrace (giữ nguyên API cũ cho test/CLI).
  direct_gen(...) : baseline "lời nhắc đơn" (D.3) — hỏi thẳng, không công cụ.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from functools import lru_cache

from .answer_utils import extract_sources
from .doc_search import doc_search_as_observation
from .engine import run_one
from .llm_client import ChatResult, LLMRequest
from .sandbox import python_exec
from .sql_tool import _FORBIDDEN as _SQL_WRITE, sql_query

SYSTEM_PROMPT = """Bạn là trợ lý phân tích số liệu thống kê kinh tế - xã hội Việt Nam.
Bạn có 3 công cụ:
- doc_search[từ khoá]: tìm indicator_id (mã chỉ tiêu), đơn vị, và mã vùng.
- sql_query[câu SELECT]: truy vấn CSDL SQLite (chỉ đọc).
- python_exec[code Python]: tính toán trong sandbox không mạng; PHẢI dùng print() để in kết quả.

CSDL:
- observations(indicator_id, region_code, year, value, source_id)
- indicators(indicator_id, name_vi, unit, scope, definition, kind)
- regions(region_code, name_vi). Mã vùng: VN = Cả nước, DBSH = Đồng bằng sông Hồng,
  TDMNPB = Trung du và miền núi phía Bắc, BTB = Bắc Trung Bộ,
  DHNTB_TN = Duyên hải Nam Trung Bộ và Tây Nguyên, DNB = Đông Nam Bộ, DBSCL = Đồng bằng sông Cửu Long.
  "Các vùng kinh tế" = 6 vùng trên (không gồm VN và KXD).

Mỗi lượt viết ĐÚNG định dạng, không thêm gì khác:
Thought: <suy nghĩ ngắn>
Action: <doc_search|sql_query|python_exec>[<đầu vào>]

Khi đã đủ dữ kiện, viết:
Final Answer: <chỉ một con số, dấu chấm thập phân, không đơn vị> | Sources: <source_id lấy từ kết quả sql_query>

Quy tắc: luôn lấy số liệu bằng sql_query (SELECT cả cột source_id), không bịa số;
tỷ lệ % tăng trưởng = (mới - cũ) / cũ * 100; làm tròn 2 chữ số thập phân.

Ví dụ minh hoạ (số liệu giả, chỉ để xem định dạng):
Câu hỏi: Dân số trung bình cả nước năm 2019 tăng bao nhiêu % so với 2018?
Thought: Cần mã chỉ tiêu dân số trung bình.
Action: doc_search[dân số trung bình]
Observation: dan_so_tb | Dân số trung bình (nghìn người) | lĩnh vực: dân số
Thought: Lấy số liệu 2018 và 2019 của cả nước.
Action: sql_query[SELECT year, value, source_id FROM observations WHERE indicator_id='dan_so_tb' AND region_code='VN' AND year IN (2018, 2019)]
Observation: year, value, source_id
(2018, 100.0, 'SRC_A')
(2019, 101.5, 'SRC_A')
Thought: Tính phần trăm tăng.
Action: python_exec[print(round((101.5 - 100.0) / 100.0 * 100, 2))]
Observation: 1.5
Final Answer: 1.5 | Sources: SRC_A
"""

DIRECT_PROMPT = """Bạn là trợ lý số liệu thống kê Việt Nam (Niên giám Thống kê 2025).
Trả lời câu hỏi bằng hiểu biết của bạn, KHÔNG có công cụ hay CSDL.
Chỉ viết một dòng: Final Answer: <một con số> | Sources: NONE"""

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\[(.*)\]", re.S)
FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.S)
_FENCE_RE = re.compile(r"^```(?:python|sql)?\s*|\s*```$", re.M)

# Mã lỗi, dùng chung với bảng phân loại C.4 (src/taxonomy.py).
ERR_BAD_FORMAT = "E3_sai_dinh_dang_action"
ERR_STEP_LIMIT = "E4_cham_gioi_han_buoc"
ERR_TIME_LIMIT = "E4b_cham_gioi_han_thoi_gian"
ERR_LOOP = "E6_lap_lai_hanh_dong"
ERR_SAFETY = "E8_vi_pham_an_toan"


@dataclass
class ReactTrace:
    question: str
    steps: list[dict] = field(default_factory=list)   # mỗi bước: llm, tool, arg, observation
    answer: str | None = None                         # dòng Final Answer (thô)
    tokens: int = 0                                   # tổng token (prompt + completion)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    latency_s: float = 0.0
    error_codes: list[str] = field(default_factory=list)
    sources_seen: list[str] = field(default_factory=list)   # source_id xuất hiện trong kết quả SQL

    def add_usage(self, r: ChatResult):
        self.tokens += r.total_tokens
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.llm_calls += 1

    # --- D.5 minh bạch: mã tính toán + nguồn số liệu đi kèm câu trả lời ---
    def evidence(self) -> dict:
        return {
            "sql": [s["arg"] for s in self.steps if s.get("tool") == "sql_query"],
            "python": [s["arg"] for s in self.steps if s.get("tool") == "python_exec"],
            "cited_sources": extract_sources(self.answer),
            "sources_seen": self.sources_seen,
        }

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["evidence"] = self.evidence()
        return d


@lru_cache(maxsize=8)
def known_source_ids(db_path: str) -> tuple[str, ...]:
    """Tất cả source_id hợp lệ trong CSDL (để nhận ra nguồn nào đã thực sự được truy vấn)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return tuple(r[0] for r in conn.execute("SELECT source_id FROM sources"))
    finally:
        conn.close()


def _clean_arg(arg: str) -> str:
    """Bỏ ``` bao quanh code nếu model lỡ viết kiểu Markdown."""
    return _FENCE_RE.sub("", arg.strip()).strip()


def _python_exec_observation(arg: str) -> str:
    r = python_exec(arg)
    if r.ok:
        return r.output.strip() or "(code chạy xong nhưng không in gì — hãy dùng print())"
    return f"ERROR: {r.error}"


def run_tool(db_path: str, tool_name: str, arg: str) -> str:
    """Gọi một tool theo tên. Dùng chung cho ReAct và MCTS."""
    arg = _clean_arg(arg)
    if tool_name == "sql_query":
        return sql_query(db_path, arg).as_observation()
    if tool_name == "python_exec":
        return _python_exec_observation(arg)
    if tool_name == "doc_search":
        return doc_search_as_observation(db_path, arg)
    return f"ERROR: không có tool '{tool_name}'. Chỉ dùng doc_search, sql_query, python_exec."


def initial_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def apply_step(trace: ReactTrace, text: str, db_path: str) -> tuple[bool, str | None]:
    """Xử lý MỘT lượt trả lời của LLM: hoặc là Final Answer, hoặc gọi tool.
    Trả về (đã_kết_thúc, observation). Dùng chung cho ReAct và MCTS."""
    final_match = FINAL_RE.search(text)
    action_match = ACTION_RE.search(text)
    # Nếu có cả Action lẫn Final Answer, cái nào viết trước được tính.
    if final_match and (not action_match or final_match.start() < action_match.start()):
        trace.answer = final_match.group(1).strip().splitlines()[0] if final_match.group(1).strip() else ""
        trace.steps.append({"llm": text, "tool": None, "arg": None, "observation": None})
        return True, None

    if not action_match:
        trace.error_codes.append(ERR_BAD_FORMAT)
        obs = "ERROR: không đọc được Action. Dùng đúng định dạng: Action: <tool>[<đầu vào>]"
        trace.steps.append({"llm": text, "tool": None, "arg": None, "observation": obs})
        return False, obs

    tool_name, arg = action_match.group(1), _clean_arg(action_match.group(2))
    trace.tool_calls += 1
    obs = run_tool(db_path, tool_name, arg)
    if tool_name == "python_exec" and "REJECTED" in obs:
        trace.error_codes.append(ERR_SAFETY)  # sandbox chặn lệnh nguy hiểm (mạng, hệ thống...)
    if tool_name == "sql_query" and _SQL_WRITE.search(arg):
        trace.error_codes.append(ERR_SAFETY)  # cố ghi/xoá CSDL (INSERT, DROP...) -> bị chặn
    if tool_name == "sql_query" and not obs.startswith("ERROR"):
        for sid in known_source_ids(db_path):
            if sid in obs and sid not in trace.sources_seen:
                trace.sources_seen.append(sid)
    trace.steps.append({"llm": text, "tool": tool_name, "arg": arg, "observation": obs})
    return False, obs


def _is_repeating(trace: ReactTrace, times: int = 4) -> bool:
    """True nếu `times` hành động gần nhất giống hệt nhau (dấu hiệu lặp vô hạn)."""
    acts = [(s["tool"], s["arg"]) for s in trace.steps[-times:]]
    return len(acts) == times and acts[0][0] is not None and len(set(acts)) == 1


def react_gen(
    question: str,
    db_path: str,
    max_steps: int = 8,
    temperature: float = 0.0,
    max_time_s: float = 600.0,
    start_messages: list[dict] | None = None,
    trace: ReactTrace | None = None,
):
    """Generator ReAct. `start_messages`/`trace` cho phép chạy tiếp từ giữa chừng
    (MCTS dùng để rollout từ một nút của cây)."""
    messages = list(start_messages) if start_messages else initial_messages(question)
    trace = trace or ReactTrace(question=question)
    t0 = time.time()

    for _ in range(max_steps):
        if time.time() - t0 > max_time_s:
            trace.error_codes.append(ERR_TIME_LIMIT)
            break
        res: ChatResult = (yield LLMRequest(messages, temperature=temperature, stop=["Observation:"]))[0]
        trace.add_usage(res)
        messages.append({"role": "assistant", "content": res.text})
        done, obs = apply_step(trace, res.text, db_path)
        if done:
            break
        messages.append({"role": "user", "content": f"Observation: {obs}"})
        if _is_repeating(trace):
            trace.error_codes.append(ERR_LOOP)
            break
    else:
        trace.error_codes.append(ERR_STEP_LIMIT)

    trace.latency_s += time.time() - t0
    return trace


def direct_gen(question: str, temperature: float = 0.0):
    """Baseline 'lời nhắc đơn': một lời gọi, không công cụ (để thấy công cụ giúp bao nhiêu)."""
    trace = ReactTrace(question=question)
    t0 = time.time()
    msgs = [{"role": "system", "content": DIRECT_PROMPT}, {"role": "user", "content": question}]
    res = (yield LLMRequest(msgs, temperature=temperature, max_tokens=64))[0]
    trace.add_usage(res)
    m = FINAL_RE.search(res.text)
    trace.answer = (m.group(1).strip().splitlines() or [""])[0] if m else res.text.strip()
    if not m:
        trace.error_codes.append(ERR_BAD_FORMAT)
    trace.steps.append({"llm": res.text, "tool": None, "arg": None, "observation": None})
    trace.latency_s = time.time() - t0
    return trace


def react(question: str, llm, db_path: str, max_steps: int = 8, temperature: float = 0.0,
          max_time_s: float = 600.0) -> ReactTrace:
    """Chạy ReAct cho MỘT câu hỏi (API cũ)."""
    return run_one(react_gen(question, db_path, max_steps, temperature, max_time_s), llm)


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
    for s in result.steps:
        print(s["llm"])
        if s["observation"]:
            print("Observation:", s["observation"][:300])
    print(f"Answer: {result.answer}")
    print(f"Tool calls: {result.tool_calls}, tokens: {result.tokens}, latency: {result.latency_s:.2f}s")
    print(f"Error codes: {result.error_codes}")
