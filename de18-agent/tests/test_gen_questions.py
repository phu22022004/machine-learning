import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.seed_sample_data import seed, DB_PATH
from scripts.gen_questions import distribution, generate, verify, write_jsonl

CATEGORIES = {"tra_cuu", "tang_truong", "ty_trong", "so_sanh", "tong_trung_binh", "cagr", "xep_hang"}


def setup_module(_module):
    seed()


def test_full_set_has_at_least_400_questions_covering_all_categories():
    qs = generate(str(DB_PATH))
    assert len(qs) >= 400
    assert set(distribution(qs)["category"]) == CATEGORIES
    assert {"de", "trung_binh", "kho"} == set(distribution(qs)["difficulty"])


def test_every_answer_is_recomputed_by_sql_and_no_duplicates():
    qs = generate(str(DB_PATH))
    assert verify(str(DB_PATH), qs) == []


def test_generation_is_deterministic():
    a = [asdict(q) for q in generate(str(DB_PATH))]
    b = [asdict(q) for q in generate(str(DB_PATH))]
    assert a == b


def test_verify_detects_wrong_answer_bad_sql_and_duplicates():
    qs = [asdict(q) for q in generate(str(DB_PATH))[:3]]
    qs[0]["answer"] += 1.0
    qs[1]["sql"] = "SELECT value FROM observations"  # nhiều dòng, không phải 1 giá trị
    qs[2]["question"] = qs[0]["question"]
    errors = verify(str(DB_PATH), qs)
    assert any(qs[0]["id"] in e and "khác đáp số" in e for e in errors)
    assert any(qs[1]["id"] in e and "đúng 1 giá trị" in e for e in errors)
    assert any(e.startswith("Trùng question") for e in errors)


def test_written_jsonl_roundtrips_and_still_verifies(tmp_path):
    out = tmp_path / "eval" / "questions.jsonl"
    qs = generate(str(DB_PATH))
    write_jsonl(qs, str(out))
    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == len(qs)
    assert verify(str(DB_PATH), loaded) == []
