"""
Sinh bộ câu hỏi từ template (D.2). Đáp số được tính bằng pandas/SQL trực tiếp
từ CSDL — KHÔNG viết tay — đúng yêu cầu "đáp số chuẩn được tính bằng mã độc lập".

Chạy: python -m scripts.gen_questions --db data/sample.db --out data/questions.jsonl

LƯU Ý: chạy trên data/sample.db (dữ liệu MẪU bịa) chỉ để kiểm tra script hoạt
động đúng. Khi TV2 có CSDL thật (đúng schema ở data/schema.sql), chạy lại
script này trỏ --db vào file đó để ra bộ câu hỏi dùng cho báo cáo thật.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
from dataclasses import dataclass, asdict

REGION_NAMES = {
    "VN": "cả nước",
    "TDMNPB": "Trung du và miền núi phía Bắc",
    "DBSH": "Đồng bằng sông Hồng",
    "BTB_DHMT": "Bắc Trung Bộ và Duyên hải miền Trung",
    "TN": "Tây Nguyên",
    "DNB": "Đông Nam Bộ",
    "DBSCL": "Đồng bằng sông Cửu Long",
}


@dataclass
class Question:
    id: str
    question: str
    answer: float
    source_ids: list[str]
    difficulty: str  # "de" | "trung_binh" | "kho"
    template: str


def _load(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT indicator_id, region_code, year, value, source_id FROM observations").fetchall()
    cols = ["indicator_id", "region_code", "year", "value", "source_id"]
    return [dict(zip(cols, r)) for r in rows]


def _indicator_names(conn: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    rows = conn.execute("SELECT indicator_id, name_vi, unit FROM indicators").fetchall()
    return {iid: (name, unit) for iid, name, unit in rows}


def gen_level_easy(obs: list[dict], names: dict, qid_gen) -> list[Question]:
    """Mức dễ: tra trực tiếp 1 con số (template T1)."""
    out = []
    for row in obs:
        name, unit = names[row["indicator_id"]]
        region = REGION_NAMES.get(row["region_code"], row["region_code"])
        q = (f"{name} của {region} năm {row['year']} là bao nhiêu {unit}?")
        out.append(Question(
            id=next(qid_gen), question=q, answer=row["value"],
            source_ids=[row["source_id"]], difficulty="de", template="T1_tra_truc_tiep",
        ))
    return out


def gen_level_medium(obs: list[dict], names: dict, qid_gen) -> list[Question]:
    """Mức trung bình: tăng trưởng giữa 2 năm liên tiếp (template T2), tỷ trọng vùng/cả nước (T3)."""
    out = []
    by_key: dict[tuple, dict] = {(r["indicator_id"], r["region_code"], r["year"]): r for r in obs}
    years = sorted({r["year"] for r in obs})

    # T2: tăng trưởng năm sau so với năm trước
    for (iid, region), group in itertools.groupby(
        sorted(obs, key=lambda r: (r["indicator_id"], r["region_code"], r["year"])),
        key=lambda r: (r["indicator_id"], r["region_code"]),
    ):
        group = sorted(group, key=lambda r: r["year"])
        for a, b in zip(group, group[1:]):
            if a["value"] == 0:
                continue
            growth = round((b["value"] / a["value"] - 1) * 100, 2)
            name, unit = names[iid]
            region_name = REGION_NAMES.get(region, region)
            q = (f"{name} của {region_name} tăng bao nhiêu % từ năm {a['year']} đến năm {b['year']}?")
            out.append(Question(
                id=next(qid_gen), question=q, answer=growth,
                source_ids=sorted({a["source_id"], b["source_id"]}), difficulty="trung_binh",
                template="T2_tang_truong",
            ))

    # T3: tỷ trọng của một vùng so với cả nước, cùng chỉ tiêu + năm
    for iid in names:
        for year in years:
            vn = by_key.get((iid, "VN", year))
            if not vn or vn["value"] == 0:
                continue
            for region in REGION_NAMES:
                if region == "VN":
                    continue
                r = by_key.get((iid, region, year))
                if not r:
                    continue
                share = round(r["value"] / vn["value"] * 100, 2)
                name, unit = names[iid]
                region_name = REGION_NAMES[region]
                q = (f"{name} của {region_name} năm {year} chiếm bao nhiêu % so với cả nước?")
                out.append(Question(
                    id=next(qid_gen), question=q, answer=share,
                    source_ids=sorted({vn["source_id"], r["source_id"]}), difficulty="trung_binh",
                    template="T3_ty_trong_vung",
                ))
    return out


def gen_level_hard(obs: list[dict], names: dict, qid_gen) -> list[Question]:
    """Mức khó: CAGR nhiều năm (T4), xếp hạng vùng theo chỉ tiêu (T5)."""
    out = []
    years = sorted({r["year"] for r in obs})
    if len(years) < 2:
        return out
    y0, y1 = years[0], years[-1]
    n_years = y1 - y0

    grouped: dict[tuple, dict[int, dict]] = {}
    for r in obs:
        grouped.setdefault((r["indicator_id"], r["region_code"]), {})[r["year"]] = r

    # T4: CAGR (tốc độ tăng trưởng bình quân năm) giữa năm đầu và năm cuối có dữ liệu
    for (iid, region), by_year in grouped.items():
        if y0 not in by_year or y1 not in by_year or n_years == 0:
            continue
        v0, v1 = by_year[y0]["value"], by_year[y1]["value"]
        if v0 <= 0:
            continue
        cagr = round(((v1 / v0) ** (1 / n_years) - 1) * 100, 2)
        name, unit = names[iid]
        region_name = REGION_NAMES.get(region, region)
        q = (f"Tốc độ tăng trưởng bình quân mỗi năm của {name} ở {region_name} "
             f"từ {y0} đến {y1} là bao nhiêu % (làm tròn 2 chữ số)?")
        out.append(Question(
            id=next(qid_gen), question=q, answer=cagr,
            source_ids=sorted({by_year[y0]["source_id"], by_year[y1]["source_id"]}),
            difficulty="kho", template="T4_cagr",
        ))

    # T5: xếp hạng — vùng nào cao nhất theo 1 chỉ tiêu ở 1 năm (đáp án: giá trị cao nhất)
    by_key: dict[tuple, list[dict]] = {}
    for r in obs:
        if r["region_code"] == "VN":
            continue
        by_key.setdefault((r["indicator_id"], r["year"]), []).append(r)
    for (iid, year), rs in by_key.items():
        top = max(rs, key=lambda r: r["value"])
        name, unit = names[iid]
        q = (f"Trong các vùng kinh tế, giá trị cao nhất của {name} năm {year} là bao nhiêu {unit}?")
        out.append(Question(
            id=next(qid_gen), question=q, answer=top["value"],
            source_ids=[top["source_id"]], difficulty="kho", template="T5_xep_hang",
        ))
    return out


def generate(db_path: str, limit: int | None = None) -> list[Question]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        obs = _load(conn)
        names = _indicator_names(conn)
    finally:
        conn.close()

    qid_gen = (f"Q{i:04d}" for i in itertools.count(1))
    questions = (
        gen_level_easy(obs, names, qid_gen)
        + gen_level_medium(obs, names, qid_gen)
        + gen_level_hard(obs, names, qid_gen)
    )
    if limit:
        # Lấy mẫu rải đều theo độ khó thay vì chỉ lấy `limit` phần tử đầu (dễ bị lệch toàn "de").
        from collections import defaultdict
        by_diff = defaultdict(list)
        for q in questions:
            by_diff[q.difficulty].append(q)
        per_diff = max(1, limit // max(1, len(by_diff)))
        picked = [q for group in by_diff.values() for q in group[:per_diff]]
        questions = picked[:limit]
    return questions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/sample.db")
    parser.add_argument("--out", default="data/questions.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="giới hạn số câu, ví dụ 400")
    args = parser.parse_args()

    qs = generate(args.db, args.limit)
    with open(args.out, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")

    by_diff = {}
    for q in qs:
        by_diff[q.difficulty] = by_diff.get(q.difficulty, 0) + 1
    print(f"Đã sinh {len(qs)} câu hỏi -> {args.out}")
    print("Theo độ khó:", by_diff)
