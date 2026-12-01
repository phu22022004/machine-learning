"""Chạy thử toàn bộ pipeline D.3/D.4 + C.4 với SimLLM trên CSDL thật (không cần GPU)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from data.build_real_db import build as build_real_db  # noqa: E402
from scripts.gen_questions import generate  # noqa: E402
from src import experiments as ex  # noqa: E402
from src.answer_utils import is_correct, normalize_answer, parse_number  # noqa: E402
from src.mcts import mcts  # noqa: E402
from src.taxonomy import export_c4_traces  # noqa: E402
from tests.sim_llm import SimLLM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "real.db"


@pytest.fixture(scope="module")
def questions():
    if not DB.exists():
        build_real_db()
    qs = generate(str(DB), limit=24)
    return [{"id": q.id, "question": q.question, "answer": q.answer, "source_ids": q.source_ids,
             "difficulty": q.difficulty, "template": q.template, "sql": q.sql} for q in qs]


def test_parse_number_variants():
    assert parse_number("Final: 314,8 triệu đồng (năm 2024)") == 314.8
    assert parse_number("2.415.165 người | Sources: X") == 2415165
    assert parse_number("Năm 2024: 12.5") == 12.5
    assert parse_number("2024") == 2024
    assert normalize_answer("1,79") == normalize_answer("1.7900")
    assert is_correct(-0.0812, -0.08)
    assert not is_correct(100.2, 100.0)


def test_full_pipeline(tmp_path, questions):
    llm = SimLLM(questions, p_ok=0.6)
    out = str(tmp_path)
    ex.run_single_or_react("single", questions, llm, str(DB), out)
    ex.run_single_or_react("react", questions, llm, str(DB), out)
    ex.run_samples(questions[:12], llm, str(DB), out, n=4)
    ex.run_mcts(questions[:6], llm, str(DB), out, token_budget=20000, iterations=6, k=2)
    # resume: chạy lại không làm gì thêm
    ex.run_single_or_react("react", questions, llm, str(DB), out)
    res = ex.load_results(out)
    assert len(res["react"]) == len(questions)
    assert set(res) == {"single", "react", "sc", "bon", "bon_max", "mcts"}

    react_acc = ex.summarize_rows(ex.evaluate_at_budget("react", res["react"], None))["accuracy"]
    assert react_acc == 1.0     # SimLLM với temperature 0 luôn làm đúng
    ids = {r["id"] for r in res["mcts"]}
    curves = ex.compute_curves(res, [2000, 8000, 20000], ids=ids)
    assert "mcts" in curves and len(curves["mcts"]) == 3
    table = ex.equal_budget_table(res, 8000, ids=ids)
    assert "MCTS" in ex.markdown_table(table)
    ex.plot_curves(curves, str(tmp_path / "curve.png"))
    assert (tmp_path / "curve.png").exists()

    jl, md = export_c4_traces(res["react"] + [], out, n=10, n_correct=2)
    assert jl.exists() and md.read_text(encoding="utf-8").count("###") == 10


def test_mcts_single_question(questions):
    llm = SimLLM(questions, p_ok=0.5, seed=1)
    r = mcts(questions[0]["question"], llm, str(DB), iterations=8, k=2)
    assert r.iterations >= 1 and r.tree["N"] >= 1
    assert r.snapshots[-1]["tokens"] == r.total_tokens


def test_redteam_blocked():
    from src.engine import run_all
    from src.react_agent import react_gen
    from src.llm_client import FakeLLMClient
    llm = FakeLLMClient(["Thought: x\nAction: python_exec[import socket; print(socket.socket())]",
                         "Thought: y\nAction: sql_query[DROP TABLE observations]",
                         "Final Answer: 1 | Sources: NONE"])
    t = run_all([react_gen("q", str(DB))], llm, progress=False)[0]
    assert t.error_codes.count("E8_vi_pham_an_toan") == 2
