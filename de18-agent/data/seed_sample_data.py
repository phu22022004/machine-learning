"""
Tạo data/sample.db với dữ liệu MẪU — BỊA RA để test code chạy được, KHÔNG PHẢI
số liệu thống kê thật. TV2 phải thay bằng dữ liệu thật từ Niên giám Thống kê
trước khi dùng cho báo cáo (xem data/schema.sql và tài liệu kế hoạch mục 6.3).

Chạy: python data/seed_sample_data.py
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent
DB_PATH = HERE / "sample.db"
SCHEMA_PATH = HERE / "schema.sql"

REGIONS = ["VN", "TDMNPB", "DBSH", "BTB_DHMT", "TN", "DNB", "DBSCL"]
YEARS = [2020, 2021, 2022, 2023]

# 5 chỉ tiêu, mỗi lĩnh vực một cái, đúng theo bản tối thiểu D.1 trong kế hoạch.
INDICATORS = [
    ("dan_so_tb", "Dân số trung bình", "nghìn người", "dân số"),
    ("lao_dong_viec_lam", "Lao động đang làm việc", "nghìn người", "lao động"),
    ("ty_le_tot_nghiep_thpt", "Tỷ lệ tốt nghiệp THPT", "%", "giáo dục"),
    ("so_giuong_benh", "Số giường bệnh", "nghìn giường", "y tế"),
    ("so_doanh_nghiep_dang_hd", "Số doanh nghiệp đang hoạt động", "nghìn doanh nghiệp", "doanh nghiệp"),
]

SOURCES = [
    ("NGTK2023_T2.1", "Niên giám Thống kê 2023 (MẪU, không phải số thật)", "2.1", 45, None),
    ("NGTK2022_T4.3", "Niên giám Thống kê 2022 (MẪU, không phải số thật)", "4.3", 112, None),
]


def seed(seed_value: int = 42) -> None:
    rng = random.Random(seed_value)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    conn.executemany(
        "INSERT INTO indicators (indicator_id, name_vi, unit, scope, definition, kind) VALUES (?, ?, ?, ?, ?, ?)",
        [(iid, name, unit, scope, f"Chỉ tiêu mẫu: {name} ({unit})", "ty_le" if unit == "%" else "tong")
         for iid, name, unit, scope in INDICATORS],
    )
    conn.executemany("INSERT INTO sources VALUES (?, ?, ?, ?, ?)", SOURCES)

    rows = []
    for iid, _, _, _ in INDICATORS:
        base = rng.uniform(50, 5000)
        for region in REGIONS:
            region_factor = rng.uniform(0.05, 1.0) if region != "VN" else 1.0
            value = base * region_factor
            for year in YEARS:
                value *= 1 + rng.uniform(-0.03, 0.06)  # tăng/giảm nhẹ qua các năm
                source = rng.choice(SOURCES)[0]
                rows.append((iid, region, year, round(value, 2), source))
    conn.executemany("INSERT INTO observations VALUES (?, ?, ?, ?, ?)", rows)

    conn.execute(
        "INSERT INTO region_map VALUES ('MẪU_01', 'Tỉnh mẫu A', 'MẪU_NEW_01', 'Tỉnh mẫu A-B (sau sáp nhập)', '2025-01-01')"
    )

    conn.commit()
    conn.close()
    print(f"Đã tạo {DB_PATH} với {len(rows)} dòng dữ liệu MẪU (không phải số liệu GSO thật).")


if __name__ == "__main__":
    seed()
