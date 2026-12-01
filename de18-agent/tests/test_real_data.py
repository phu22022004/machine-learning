"""Kiểm tra CSDL số liệu THẬT (D.1) và bộ câu hỏi sinh từ nó (D.2)."""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.build_real_db import INDICATORS, build, read_csv, validate
from scripts.gen_questions import generate, verify
from src.doc_search import doc_search_as_observation
from src.sql_tool import sql_query


def _db(tmp_path) -> str:
    path = tmp_path / "real.db"
    build(path)
    return str(path)


def test_csv_is_consistent():
    # Tổng 6 vùng (+ dòng "Không xác định") khớp cả nước, không trùng khoá, đủ metadata.
    assert validate(read_csv()) == []


def test_covers_five_fields_country_and_six_regions(tmp_path):
    conn = sqlite3.connect(_db(tmp_path))
    scopes = {s for (s,) in conn.execute("SELECT DISTINCT scope FROM indicators")}
    assert scopes == {"dân số", "lao động", "giáo dục", "y tế", "doanh nghiệp"}
    regions = {r for (r,) in conn.execute("SELECT DISTINCT region_code FROM observations")}
    assert {"VN", "DBSH", "TDMNPB", "BTB", "DHNTB_TN", "DNB", "DBSCL"} <= regions
    # Mọi observation trỏ tới source có thật.
    orphan = conn.execute(
        "SELECT COUNT(*) FROM observations o LEFT JOIN sources s USING(source_id) WHERE s.source_id IS NULL"
    ).fetchone()[0]
    assert orphan == 0


def test_known_values_from_yearbook(tmp_path):
    # Đối chiếu tay với PDF Niên giám Thống kê 2025, Phụ lục biểu 6 (trang 1159) và biểu 53.
    r = sql_query(_db(tmp_path), "SELECT value, source_id FROM observations "
                                 "WHERE indicator_id='dan_so_tb' AND region_code='VN' AND year=2025")
    assert r.ok and r.rows == [(102345.3, "NGTK2025_PL_B6")]
    r = sql_query(_db(tmp_path), "SELECT value FROM observations "
                                 "WHERE indicator_id='so_dn_dang_hd' AND region_code='DNB' AND year=2024")
    assert r.rows == [(381456.0,)]


def test_generate_400_real_questions(tmp_path):
    qs = generate(_db(tmp_path), limit=400)
    assert len(qs) == 400
    assert len({q.id for q in qs}) == 400
    diffs = {d: sum(q.difficulty == d for q in qs) for d in ("de", "trung_binh", "kho")}
    assert min(diffs.values()) >= 130
    # Mọi đáp số tính lại bằng SQL độc lập đều khớp, không trùng câu.
    assert verify(_db(tmp_path), qs) == []
    # Không hỏi tỷ trọng vùng hay CAGR của một tỷ lệ; không sinh câu hỏi cho dòng "Không xác định".
    rate_names = {name for name, _u, _s, kind, _d in INDICATORS.values() if kind == "ty_le"}
    for q in qs:
        assert "Không xác định" not in q.question
        if q.template in ("T3_ty_trong_vung", "T4_cagr"):
            assert not any(f"{name} của" in q.question or f"của {name} ở" in q.question
                           for name in rate_names)


def test_doc_search_returns_region_code(tmp_path):
    obs = doc_search_as_observation(_db(tmp_path), "dân số trung bình Đông Nam Bộ")
    assert "dan_so_tb" in obs
    assert "region_code=DNB" in obs
