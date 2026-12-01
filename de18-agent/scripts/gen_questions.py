"""
Sinh bộ câu hỏi từ template (D.2). Đáp số được tính bằng pandas/SQL trực tiếp
từ CSDL — KHÔNG viết tay — đúng yêu cầu "đáp số chuẩn được tính bằng mã độc lập".

Chạy: python -m scripts.gen_questions --db data/sample.db --out data/questions.jsonl

Bộ câu hỏi THẬT cho báo cáo: tạo CSDL thật trước (python data/build_real_db.py), rồi
    python -m scripts.gen_questions --db data/real.db --out data/questions.jsonl --limit 400
Chạy trên data/sample.db (dữ liệu MẪU bịa) chỉ để kiểm tra script hoạt động đúng.

Template nào được dùng cho chỉ tiêu nào phụ thuộc cột `indicators.kind` (xem data/schema.sql):
tỷ trọng vùng/cả nước chỉ có nghĩa với đại lượng cộng dồn ('tong'); với tỷ lệ ('ty_le')
ta hỏi chênh lệch giữa 2 năm thay cho % tăng trưởng, và không hỏi CAGR.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sqlite3
from dataclasses import dataclass, asdict

# Tên vùng mặc định (CSDL mẫu). CSDL thật có bảng `regions` và sẽ ghi đè bảng này khi load.
REGION_NAMES = {
    "VN": "cả nước",
    "TDMNPB": "Trung du và miền núi phía Bắc",
    "DBSH": "Đồng bằng sông Hồng",
    "BTB_DHMT": "Bắc Trung Bộ và Duyên hải miền Trung",
    "BTB": "Bắc Trung Bộ",
    "DHNTB_TN": "Duyên hải Nam Trung Bộ và Tây Nguyên",
    "TN": "Tây Nguyên",
    "DNB": "Đông Nam Bộ",
    "DBSCL": "Đồng bằng sông Cửu Long",
}

# Mã "vùng" không phải vùng địa lý (dòng "Không xác định" trong các biểu doanh nghiệp):
# vẫn nằm trong CSDL để tổng các vùng khớp cả nước, nhưng không dùng để sinh câu hỏi.
NON_REGION_CODES = {"KXD"}


@dataclass
class Question:
    id: str
    question: str
    answer: float
    source_ids: list[str]
    difficulty: str  # "de" | "trung_binh" | "kho"
    template: str


def _load(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT indicator_id, region_code, year, value, source_id FROM observations "
        "ORDER BY indicator_id, region_code, year"
    ).fetchall()
    cols = ["indicator_id", "region_code", "year", "value", "source_id"]
    return [dict(zip(cols, r)) for r in rows if r[1] not in NON_REGION_CODES]


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(r[1] == column for r in conn.execute(f"PRAGMA table_info({table})"))


def _indicator_names(conn: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    rows = conn.execute("SELECT indicator_id, name_vi, unit FROM indicators").fetchall()
    return {iid: (name, unit) for iid, name, unit in rows}


def _indicator_kinds(conn: sqlite3.Connection) -> dict[str, str]:
    """CSDL cũ (không có cột kind) -> coi mọi chỉ tiêu là 'tong' như hành vi trước đây."""
    if not _has_column(conn, "indicators", "kind"):
        return {iid: "tong" for (iid,) in conn.execute("SELECT indicator_id FROM indicators")}
    return dict(conn.execute("SELECT indicator_id, kind FROM indicators").fetchall())


def _load_region_names(conn: sqlite3.Connection) -> None:
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='regions'"
    ).fetchone()
    if has_table:
        for code, name in conn.execute("SELECT region_code, name_vi FROM regions"):
            REGION_NAMES[code] = "cả nước" if code == "VN" else name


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


def gen_level_medium(obs: list[dict], names: dict, qid_gen, kinds: dict | None = None) -> list[Question]:
    """Mức trung bình: tăng trưởng giữa 2 năm liên tiếp (template T2), tỷ trọng vùng/cả nước (T3).

    Với chỉ tiêu tỷ lệ ('ty_le'), T2 hỏi chênh lệch tuyệt đối (ví dụ điểm phần trăm) thay vì
    % tăng trưởng, vì "% tăng của một tỷ lệ %" rất dễ hiểu nhầm. T3 chỉ dùng cho 'tong'.
    """
    kinds = kinds or {}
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
            name, unit = names[iid]
            region_name = REGION_NAMES.get(region, region)
            if kinds.get(iid, "tong") == "ty_le":
                diff = round(b["value"] - a["value"], 2)
                don_vi = "điểm phần trăm" if unit == "%" else unit
                q = (f"{name} của {region_name} năm {b['year']} thay đổi bao nhiêu {don_vi} so với năm "
                     f"{a['year']} (số dương là tăng, số âm là giảm)?")
                out.append(Question(
                    id=next(qid_gen), question=q, answer=float(diff),
                    source_ids=sorted({a["source_id"], b["source_id"]}), difficulty="trung_binh",
                    template="T2b_chenh_lech",
                ))
                continue
            if a["value"] == 0:
                continue
            growth = round((b["value"] / a["value"] - 1) * 100, 2)
            q = (f"{name} của {region_name} tăng bao nhiêu % từ năm {a['year']} đến năm {b['year']}?")
            out.append(Question(
                id=next(qid_gen), question=q, answer=growth,
                source_ids=sorted({a["source_id"], b["source_id"]}), difficulty="trung_binh",
                template="T2_tang_truong",
            ))

    # T3: tỷ trọng của một vùng so với cả nước, cùng chỉ tiêu + năm (chỉ đại lượng cộng dồn)
    for iid in names:
        if kinds.get(iid, "tong") != "tong":
            continue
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


def gen_level_hard(obs: list[dict], names: dict, qid_gen, kinds: dict | None = None) -> list[Question]:
    """Mức khó: CAGR nhiều năm (T4), xếp hạng vùng theo chỉ tiêu (T5)."""
    kinds = kinds or {}
    out = []
    grouped: dict[tuple, dict[int, dict]] = {}
    for r in obs:
        grouped.setdefault((r["indicator_id"], r["region_code"]), {})[r["year"]] = r

    # T4: CAGR (tốc độ tăng trưởng bình quân năm) giữa năm đầu và năm cuối có dữ liệu của
    # TỪNG chuỗi (các chỉ tiêu có kỳ khác nhau, ví dụ 2019-2023 hay 2020-2025).
    # Không hỏi CAGR cho tỷ lệ ('ty_le').
    for (iid, region), by_year in grouped.items():
        if kinds.get(iid, "tong") == "ty_le" or len(by_year) < 2:
            continue
        y0, y1 = min(by_year), max(by_year)
        n_years = y1 - y0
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


def _sample(questions: list[Question], limit: int, seed: int) -> list[Question]:
    """Lấy `limit` câu, chia đều theo độ khó; nhóm nào thiếu thì bù từ nhóm khác.

    Trong mỗi độ khó, xáo trộn có seed rồi xoay vòng theo template để không bị lệch về
    chỉ tiêu/template đứng đầu danh sách. Đổi lại thứ tự id cho liền mạch Q0001..QNNNN.
    """
    rng = random.Random(seed)
    order = ["de", "trung_binh", "kho"]
    pools: dict[str, list[Question]] = {}
    for diff in order:
        by_tpl: dict[str, list[Question]] = {}
        for q in questions:
            if q.difficulty == diff:
                by_tpl.setdefault(q.template, []).append(q)
        for group in by_tpl.values():
            rng.shuffle(group)
        # xoay vòng giữa các template trong cùng độ khó
        interleaved = [q for tup in itertools.zip_longest(*by_tpl.values()) for q in tup if q]
        pools[diff] = interleaved

    picked: list[Question] = []
    quota = {d: limit // len(order) for d in order}
    for d in order[: limit % len(order)]:
        quota[d] += 1
    leftover = 0
    for d in order:
        take = pools[d][: quota[d]]
        picked += take
        leftover += quota[d] - len(take)
        pools[d] = pools[d][len(take):]
    for d in order:  # bù phần thiếu
        if leftover <= 0:
            break
        extra = pools[d][:leftover]
        picked += extra
        leftover -= len(extra)

    for i, q in enumerate(picked, 1):
        q.id = f"Q{i:04d}"
    return picked


def generate(db_path: str, limit: int | None = None, seed: int = 42) -> list[Question]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        _load_region_names(conn)
        obs = _load(conn)
        names = _indicator_names(conn)
        kinds = _indicator_kinds(conn)
    finally:
        conn.close()

    qid_gen = (f"Q{i:04d}" for i in itertools.count(1))
    questions = (
        gen_level_easy(obs, names, qid_gen)
        + gen_level_medium(obs, names, qid_gen, kinds)
        + gen_level_hard(obs, names, qid_gen, kinds)
    )
    if limit:
        questions = _sample(questions, limit, seed)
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
