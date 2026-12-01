"""
Kiểm tra luồng ReAct chạy đúng với FakeLLMClient (kịch bản trả lời cố định),
KHÔNG cần model thật đang chạy. Mục đích: xác nhận code nối tool đúng, parser
đọc đúng định dạng Action/Final Answer — không kiểm tra chất lượng suy luận.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.react_agent import react
from src.llm_client import FakeLLMClient
from src.sampling import self_consistency, best_of_n, normalize_answer, rule_based_verifier
from data.seed_sample_data import seed, DB_PATH


def setup_module(_module):
    seed()


def test_react_happy_path_with_tool_call():
    script = [
        "Thought: Cần tra chỉ tiêu dân số.\nAction: doc_search[dân số]",
        "Thought: Dùng indicator_id vừa tìm được.\n"
        "Action: sql_query[SELECT value FROM observations WHERE indicator_id='dan_so_tb' "
        "AND region_code='VN' AND year=2023]",
        "Final Answer: 100 | Sources: NGTK2023_T2.1",
    ]
    trace = react("Dân số trung bình năm 2023 là bao nhiêu?", FakeLLMClient(script), str(DB_PATH))
    assert trace.tool_calls == 2
    assert trace.answer is not None
    assert "100" in trace.answer


def test_react_handles_bad_action_format_then_recovers():
    script = [
        "Tôi nghĩ là ... (quên viết Action)",   # định dạng sai -> lỗi E3
        "Final Answer: 42 | Sources: NONE",
    ]
    trace = react("Câu hỏi bất kỳ", FakeLLMClient(script), str(DB_PATH))
    assert "E3_sai_dinh_dang_action" in trace.error_codes
    assert trace.answer is not None


def test_react_hits_step_limit():
    script = ["Thought: vẫn chưa xong.\nAction: doc_search[x]"]  # không bao giờ ra Final Answer
    trace = react("Câu hỏi", FakeLLMClient(script), str(DB_PATH), max_steps=3)
    assert "E4_cham_gioi_han_buoc" in trace.error_codes
    assert trace.answer is None


def test_normalize_answer_handles_comma_and_rounding():
    assert normalize_answer("1,79") == normalize_answer("1.7900")


def test_self_consistency_majority_vote():
    # 3 trong 5 lời giải ra 10, phải thắng
    script_cycle = [
        "Final Answer: 10 | Sources: A", "Final Answer: 10 | Sources: A",
        "Final Answer: 20 | Sources: A", "Final Answer: 10 | Sources: A",
        "Final Answer: 99 | Sources: A",
    ]
    client = FakeLLMClient(script_cycle)
    result = self_consistency("câu hỏi", client, str(DB_PATH), n=5)
    assert result.answer == 10.0


def test_best_of_n_falls_back_to_random_pool_when_nothing_accepted():
    # Không có observation nào chứa số trong Final Answer -> verifier luôn từ chối
    client = FakeLLMClient(["Final Answer: 777 | Sources: NONE"])
    result = best_of_n("câu hỏi", client, str(DB_PATH), n=2, verifier=rule_based_verifier, fallback="random_pool")
    assert result.answer is not None  # vẫn trả lời nhờ fallback (b), không None như fallback 'reject'
