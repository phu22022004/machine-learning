import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.seed_sample_data import seed, DB_PATH
from scripts.gen_questions import generate
from src.eval_harness import run_method, summarize, _is_close
from src.llm_client import FakeLLMClient


def setup_module(_module):
    seed()


def test_generate_produces_questions_with_all_difficulties():
    qs = generate(str(DB_PATH), limit=60)
    assert len(qs) > 0
    diffs = {q.difficulty for q in qs}
    assert {"de", "trung_binh", "kho"}.issubset(diffs)


def test_generated_answers_are_numeric_and_have_sources():
    qs = generate(str(DB_PATH), limit=20)
    for q in qs:
        assert isinstance(q.answer, float)
        assert len(q.source_ids) > 0


def test_is_close_relative_tolerance():
    assert _is_close(100.05, 100.0)   # 0.05% lệch, trong ngưỡng 0,1%
    assert not _is_close(100.2, 100.0)  # 0.2% lệch, vượt ngưỡng
    assert _is_close(0.0, 0.0)


def test_run_method_and_summarize_end_to_end(tmp_path):
    qs = generate(str(DB_PATH), limit=5)
    questions = [
        {"id": q.id, "question": q.question, "answer": q.answer, "source_ids": q.source_ids}
        for q in qs
    ]
    # FakeLLMClient luôn trả lời đúng bằng đáp án thật -> accuracy phải là 100%
    script = [f"Final Answer: {q['answer']} | Sources: {','.join(q['source_ids'])}" for q in questions]
    client = FakeLLMClient(script)
    out = tmp_path / "trace.jsonl"
    rows = run_method("single", questions, client, str(DB_PATH), str(out))
    summary = summarize(rows)
    assert summary["accuracy"] == 1.0
    assert out.exists()
