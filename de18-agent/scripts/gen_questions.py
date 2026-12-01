"""
Sinh bộ câu hỏi từ template (D.2). Đáp số được tính bằng mã độc lập — KHÔNG viết tay:
  - `answer` tính bằng Python từ các dòng của bảng observations;
  - mỗi câu kèm `sql`: một câu SELECT trả về đúng 1 giá trị, chạy lại trên CSDL
    phải ra cùng đáp số. `verify()` chạy lại toàn bộ SQL để đối chiếu hai cách tính.

Bộ câu hỏi THẬT cho báo cáo (từ thư mục de18-agent):
    python data/build_real_db.py
    python -m scripts.gen_questions --db data/real.db --out eval/questions.jsonl --limit 400
    python -m scripts.gen_questions --db data/real.db --verify-only eval/questions.jsonl
Chạy trên data/sample.db (dữ liệu MẪU bịa) chỉ để kiểm tra script hoạt động đúng.

Danh sách chỉ tiêu, vùng, năm đều đọc từ CSDL, không hard-code. Template nào dùng cho
chỉ tiêu nào phụ thuộc `indicators.kind` (xem data/schema.sql):
  - 'tong'  (cộng dồn được): % tăng trưởng, tỷ trọng vùng/cả nước, tổng các vùng, CAGR;
  - 'muc'   (mức bình quân): % tăng trưởng, CAGR, không hỏi tỷ trọng hay tổng;
  - 'ty_le' (tỷ lệ, tỷ số): hỏi chênh lệch (điểm %) thay cho % tăng trưởng, không hỏi CAGR.
CSDL cũ không có cột kind: chỉ tiêu đơn vị '%' coi là 'ty_le', còn lại là 'tong'.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sqlite3
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

# Tên vùng mặc định (CSDL mẫu). CSDL thật có bảng `regions`, được nạp đè lúc generate().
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
NATIONAL = "VN"

# Mã không phải vùng địa lý (dòng "Không xác định" ở các biểu doanh nghiệp): có trong CSDL
# để tổng các vùng khớp cả nước, nhưng không dùng sinh câu hỏi và bị loại khỏi SQL tổng/xếp hạng.
NON_REGION_CODES = ("KXD",)

# Sai số cho phép khi đối chiếu đáp số Python với kết quả SQL: 1 đơn vị làm tròn
# (Python round() làm tròn kiểu "banker", SQLite ROUND() làm tròn ra xa 0).
VERIFY_ABS_TOL = 0.01 + 1e-9


@dataclass
class Question:
    id: str
    question: str
    answer: float
    source_ids: list[str]
    difficulty: str  # "de" | "trung_binh" | "kho"
    template: str
    category: str    # tra_cuu | tang_truong | ty_trong | so_sanh | tong_trung_binh | cagr | xep_hang
    sql: str


# ---------------------------------------------------------------- tiện ích SQL

def _lit(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def _v(iid: str, region: str, year: int) -> str:
    """Subquery lấy đúng 1 giá trị observations."""
    return (f"(SELECT value FROM observations WHERE indicator_id = {_lit(iid)} "
            f"AND region_code = {_lit(region)} AND year = {int(year)})")


def _not_region_sql() -> str:
    """Điều kiện SQL loại cả nước và các mã không phải vùng."""
    codes = ", ".join(_lit(c) for c in (NATIONAL, *NON_REGION_CODES))
    return f"region_code NOT IN ({codes})"


def _region_name(code: str) -> str:
    return REGION_NAMES.get(code, code)


def _diff_unit(unit: str) -> str:
    return "điểm phần trăm" if unit.strip() == "%" else unit


# ---------------------------------------------------------------- đọc dữ liệu

def _load(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT indicator_id, region_code, year, value, source_id FROM observations "
        "ORDER BY indicator_id, region_code, year"
    ).fetchall()
    cols = ["indicator_id", "region_code", "year", "value", "source_id"]
    return [dict(zip(cols, r)) for r in rows if r[1] not in NON_REGION_CODES]


def _indicator_names(conn: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    rows = conn.execute("SELECT indicator_id, name_vi, unit FROM indicators ORDER BY indicator_id").fetchall()
    return {iid: (name, unit) for iid, name, unit in rows}


def _indicator_kinds(conn: sqlite3.Connection, names: dict[str, tuple[str, str]]) -> dict[str, str]:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(indicators)")}
    if "kind" in cols:
        return dict(conn.execute("SELECT indicator_id, kind FROM indicators").fetchall())
    return {iid: ("ty_le" if unit.strip() == "%" else "tong") for iid, (_n, unit) in names.items()}


def _load_region_names(conn: sqlite3.Connection) -> None:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='regions'").fetchone():
        for code, name in conn.execute("SELECT region_code, name_vi FROM regions"):
            REGION_NAMES[code] = "cả nước" if code == NATIONAL else name


def _index(obs: list[dict]) -> dict[tuple, dict]:
    return {(r["indicator_id"], r["region_code"], r["year"]): r for r in obs}


def _regions(obs: list[dict]) -> list[str]:
    """Các vùng (không gồm cả nước), theo thứ tự REGION_NAMES rồi tới mã lạ."""
    present = {r["region_code"] for r in obs} - {NATIONAL}
    known = [c for c in REGION_NAMES if c in present]
    return known + sorted(present - set(known))


def _years(obs: list[dict]) -> list[int]:
    return sorted({r["year"] for r in obs})


def _series(obs: list[dict]) -> dict[tuple, list[dict]]:
    """(indicator_id, region) -> các dòng theo năm tăng dần."""
    out: dict[tuple, list[dict]] = {}
    for r in obs:
        out.setdefault((r["indicator_id"], r["region_code"]), []).append(r)
    for rs in out.values():
        rs.sort(key=lambda r: r["year"])
    return out


# ---------------------------------------------------------------- template

def gen_level_easy(obs, names, qid_gen, kinds=None) -> list[Question]:
    """Mức dễ — T1: tra trực tiếp 1 con số."""
    out = []
    for row in obs:
        name, unit = names[row["indicator_id"]]
        q = f"{name} của {_region_name(row['region_code'])} năm {row['year']} là bao nhiêu {unit}?"
        out.append(Question(
            id=next(qid_gen), question=q, answer=float(row["value"]),
            source_ids=[row["source_id"]], difficulty="de", template="T1_tra_truc_tiep",
            category="tra_cuu", sql="SELECT " + _v(row["indicator_id"], row["region_code"], row["year"]),
        ))
    return out


def gen_level_medium(obs, names, qid_gen, kinds=None) -> list[Question]:
    """Mức trung bình — T2 tăng trưởng (hoặc T2b chênh lệch với tỷ lệ) giữa 2 năm liên tiếp,
    T3 tỷ trọng vùng/cả nước, T6 chênh lệch giữa 2 vùng, T7 tổng các vùng / trung bình nhiều năm."""
    kinds = kinds or {}
    out = []
    idx = _index(obs)
    years = _years(obs)
    regions = _regions(obs)
    series = _series(obs)

    # T2 / T2b: năm sau so với năm trước
    for (iid, region), group in series.items():
        name, unit = names[iid]
        for a, b in zip(group, group[1:]):
            if kinds.get(iid) == "ty_le":
                diff = round(b["value"] - a["value"], 2)
                q = (f"{name} của {_region_name(region)} năm {b['year']} thay đổi bao nhiêu "
                     f"{_diff_unit(unit)} so với năm {a['year']} (số dương là tăng, số âm là giảm)?")
                sql = f"SELECT ROUND({_v(iid, region, b['year'])} - {_v(iid, region, a['year'])}, 2)"
                out.append(Question(
                    id=next(qid_gen), question=q, answer=float(diff),
                    source_ids=sorted({a["source_id"], b["source_id"]}), difficulty="trung_binh",
                    template="T2b_chenh_lech_nam", category="tang_truong", sql=sql,
                ))
                continue
            if a["value"] == 0:
                continue
            growth = round((b["value"] / a["value"] - 1) * 100, 2)
            q = f"{name} của {_region_name(region)} tăng bao nhiêu % từ năm {a['year']} đến năm {b['year']}?"
            sql = (f"SELECT ROUND(({_v(iid, region, b['year'])} * 1.0 / "
                   f"{_v(iid, region, a['year'])} - 1) * 100, 2)")
            out.append(Question(
                id=next(qid_gen), question=q, answer=growth,
                source_ids=sorted({a["source_id"], b["source_id"]}), difficulty="trung_binh",
                template="T2_tang_truong", category="tang_truong", sql=sql,
            ))

    # T3: tỷ trọng của một vùng so với cả nước (chỉ tiêu cộng dồn được)
    for iid, (name, unit) in names.items():
        if kinds.get(iid) != "tong":
            continue
        for year in years:
            vn = idx.get((iid, NATIONAL, year))
            if not vn or vn["value"] == 0:
                continue
            for region in regions:
                r = idx.get((iid, region, year))
                if not r:
                    continue
                share = round(r["value"] / vn["value"] * 100, 2)
                q = f"{name} của {_region_name(region)} năm {year} chiếm bao nhiêu % so với cả nước?"
                sql = (f"SELECT ROUND({_v(iid, region, year)} * 100.0 / "
                       f"{_v(iid, NATIONAL, year)}, 2)")
                out.append(Question(
                    id=next(qid_gen), question=q, answer=share,
                    source_ids=sorted({vn["source_id"], r["source_id"]}), difficulty="trung_binh",
                    template="T3_ty_trong_vung", category="ty_trong", sql=sql,
                ))

    # T6: chênh lệch giữa 2 vùng liền kề trong danh sách (A trừ B), cùng chỉ tiêu + năm
    for iid, (name, unit) in names.items():
        for year in years:
            for ra, rb in zip(regions, regions[1:]):
                a, b = idx.get((iid, ra, year)), idx.get((iid, rb, year))
                if not a or not b:
                    continue
                diff = round(a["value"] - b["value"], 2)
                q = (f"Năm {year}, {name} của {_region_name(ra)} cao hơn {_region_name(rb)} "
                     f"bao nhiêu {_diff_unit(unit)}? (lấy {_region_name(ra)} trừ {_region_name(rb)}, có thể âm)")
                sql = f"SELECT ROUND({_v(iid, ra, year)} - {_v(iid, rb, year)}, 2)"
                out.append(Question(
                    id=next(qid_gen), question=q, answer=diff,
                    source_ids=sorted({a["source_id"], b["source_id"]}), difficulty="trung_binh",
                    template="T6_so_sanh_hai_vung", category="so_sanh", sql=sql,
                ))

    # T7a: tổng các vùng (không gồm cả nước và dòng "Không xác định") — chỉ tiêu cộng dồn được
    for iid, (name, unit) in names.items():
        if kinds.get(iid) != "tong":
            continue
        for year in years:
            rs = [idx[(iid, r, year)] for r in regions if (iid, r, year) in idx]
            if not rs or len(rs) != len(regions):
                continue
            total = round(sum(r["value"] for r in rs), 2)
            q = f"Tổng {name} của tất cả các vùng kinh tế năm {year} là bao nhiêu {unit}?"
            sql = (f"SELECT ROUND(SUM(value), 2) FROM observations WHERE indicator_id = {_lit(iid)} "
                   f"AND year = {int(year)} AND {_not_region_sql()}")
            out.append(Question(
                id=next(qid_gen), question=q, answer=total,
                source_ids=sorted({r["source_id"] for r in rs}), difficulty="trung_binh",
                template="T7_tong_cac_vung", category="tong_trung_binh", sql=sql,
            ))

    # T7b: trung bình qua các năm có dữ liệu của TỪNG chuỗi (các chỉ tiêu có kỳ khác nhau)
    for (iid, region), rs in series.items():
        if len(rs) < 2:
            continue
        name, unit = names[iid]
        y0, y1 = rs[0]["year"], rs[-1]["year"]
        ys = [r["year"] for r in rs]
        avg = round(sum(r["value"] for r in rs) / len(rs), 2)
        nam = f"giai đoạn {y0}–{y1}" if ys == list(range(y0, y1 + 1)) else \
            "các năm " + ", ".join(str(y) for y in ys)
        q = f"Trung bình {name} của {_region_name(region)} {nam} là bao nhiêu {unit}?"
        sql = (f"SELECT ROUND(AVG(value), 2) FROM observations WHERE indicator_id = {_lit(iid)} "
               f"AND region_code = {_lit(region)} AND year IN ({', '.join(str(y) for y in ys)})")
        out.append(Question(
            id=next(qid_gen), question=q, answer=avg,
            source_ids=sorted({r["source_id"] for r in rs}), difficulty="trung_binh",
            template="T7_trung_binh_nhieu_nam", category="tong_trung_binh", sql=sql,
        ))
    return out


def gen_level_hard(obs, names, qid_gen, kinds=None) -> list[Question]:
    """Mức khó — T4 CAGR năm đầu→năm cuối của từng chuỗi, T5 xếp hạng (cao nhất / thấp nhất)."""
    kinds = kinds or {}
    out = []

    # T4: CAGR theo năm đầu/cuối của TỪNG chuỗi; không hỏi CAGR của tỷ lệ
    for (iid, region), rs in sorted(_series(obs).items()):
        if kinds.get(iid) == "ty_le" or len(rs) < 2:
            continue
        a, b = rs[0], rs[-1]
        if a["value"] <= 0 or b["value"] < 0:
            continue
        y0, y1 = a["year"], b["year"]
        n_years = y1 - y0
        cagr = round(((b["value"] / a["value"]) ** (1 / n_years) - 1) * 100, 2)
        name, _ = names[iid]
        q = (f"Tốc độ tăng trưởng bình quân mỗi năm của {name} ở {_region_name(region)} "
             f"từ {y0} đến {y1} là bao nhiêu % (làm tròn 2 chữ số)?")
        sql = (f"SELECT ROUND((POW({_v(iid, region, y1)} * 1.0 / {_v(iid, region, y0)}, "
               f"1.0 / {n_years}) - 1) * 100, 2)")
        out.append(Question(
            id=next(qid_gen), question=q, answer=cagr,
            source_ids=sorted({a["source_id"], b["source_id"]}),
            difficulty="kho", template="T4_cagr", category="cagr", sql=sql,
        ))

    # T5: giá trị cao nhất / thấp nhất giữa các vùng (không gồm cả nước)
    groups: dict[tuple, list[dict]] = {}
    for r in obs:
        if r["region_code"] != NATIONAL:
            groups.setdefault((r["indicator_id"], r["year"]), []).append(r)
    for (iid, year), rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        name, unit = names[iid]
        for label, pick, agg in (("cao nhất", max, "MAX"), ("thấp nhất", min, "MIN")):
            best = pick(rs, key=lambda r: r["value"])
            q = f"Trong các vùng kinh tế, giá trị {label} của {name} năm {year} là bao nhiêu {unit}?"
            sql = (f"SELECT {agg}(value) FROM observations WHERE indicator_id = {_lit(iid)} "
                   f"AND year = {int(year)} AND {_not_region_sql()}")
            out.append(Question(
                id=next(qid_gen), question=q, answer=float(best["value"]),
                source_ids=[best["source_id"]], difficulty="kho",
                template="T5_xep_hang", category="xep_hang", sql=sql,
            ))
    return out


# ---------------------------------------------------------------- sinh + kiểm tra

def _sample(questions: list[Question], limit: int, seed: int) -> list[Question]:
    """Lấy `limit` câu chia đều 3 mức khó (nhóm nào thiếu thì bù từ nhóm khác).

    Trong mỗi mức khó: xáo trộn có seed từng template rồi xoay vòng giữa các template,
    để không lệch về chỉ tiêu/template đứng đầu danh sách. Đánh lại id Q0001..QNNNN.
    """
    rng = random.Random(seed)
    order = ["de", "trung_binh", "kho"]
    pools: dict[str, list[Question]] = {}
    for diff in order:
        by_tpl: dict[str, list[Question]] = {}
        for q in questions:
            if q.difficulty == diff:
                by_tpl.setdefault(q.template, []).append(q)
        for tpl in sorted(by_tpl):
            rng.shuffle(by_tpl[tpl])
        groups = [by_tpl[t] for t in sorted(by_tpl)]
        pools[diff] = [q for tup in itertools.zip_longest(*groups) for q in tup if q]

    quota = {d: limit // len(order) for d in order}
    for d in order[: limit % len(order)]:
        quota[d] += 1
    picked: list[Question] = []
    leftover = 0
    for d in order:
        take = pools[d][: quota[d]]
        picked += take
        leftover += quota[d] - len(take)
        pools[d] = pools[d][len(take):]
    for d in order:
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
        kinds = _indicator_kinds(conn, names)
    finally:
        conn.close()

    qid_gen = (f"Q{i:04d}" for i in itertools.count(1))
    questions = (
        gen_level_easy(obs, names, qid_gen, kinds)
        + gen_level_medium(obs, names, qid_gen, kinds)
        + gen_level_hard(obs, names, qid_gen, kinds)
    )
    if limit:
        questions = _sample(questions, limit, seed)
    return questions


def _connect_ro(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.execute("SELECT POW(2, 0.5)")
    except sqlite3.OperationalError:  # SQLite build không bật math functions
        conn.create_function("POW", 2, lambda x, y: None if x is None or y is None else math.pow(x, y))
    return conn


def verify(db_path: str, questions: list[dict | Question]) -> list[str]:
    """Kiểm tra bộ câu hỏi; trả về danh sách lỗi (rỗng = đạt).

    - id và nội dung câu hỏi không trùng;
    - đáp số là số hữu hạn, có nguồn, nguồn tồn tại trong bảng sources;
    - chạy lại `sql` trên CSDL ra đúng đáp số (sai lệch <= 1 đơn vị làm tròn).
    """
    qs = [asdict(q) if isinstance(q, Question) else q for q in questions]
    errors: list[str] = []

    for field_name in ("id", "question"):
        dup = [k for k, c in Counter(q[field_name] for q in qs).items() if c > 1]
        if dup:
            errors.append(f"Trùng {field_name}: {dup[:5]} (tổng {len(dup)})")

    conn = _connect_ro(db_path)
    try:
        known_sources = {r[0] for r in conn.execute("SELECT source_id FROM sources")}
        for q in qs:
            ans = q.get("answer")
            if not isinstance(ans, (int, float)) or not math.isfinite(ans):
                errors.append(f"{q['id']}: đáp số không hợp lệ {ans!r}")
                continue
            if not q.get("source_ids"):
                errors.append(f"{q['id']}: thiếu nguồn")
            missing = set(q.get("source_ids", [])) - known_sources
            if missing:
                errors.append(f"{q['id']}: nguồn không có trong bảng sources: {sorted(missing)}")
            try:
                rows = conn.execute(q["sql"]).fetchall()
            except (sqlite3.Error, KeyError) as e:
                errors.append(f"{q['id']}: SQL lỗi: {e}")
                continue
            if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
                errors.append(f"{q['id']}: SQL không trả về đúng 1 giá trị: {rows[:3]}")
                continue
            if abs(float(rows[0][0]) - float(ans)) > VERIFY_ABS_TOL:
                errors.append(f"{q['id']}: SQL ra {rows[0][0]} khác đáp số {ans}")
    finally:
        conn.close()
    return errors


def distribution(questions: list[dict | Question]) -> dict[str, dict[str, int]]:
    qs = [asdict(q) if isinstance(q, Question) else q for q in questions]
    return {
        "category": dict(Counter(q["category"] for q in qs)),
        "template": dict(Counter(q["template"] for q in qs)),
        "difficulty": dict(Counter(q["difficulty"] for q in qs)),
    }


def write_jsonl(questions: list[Question], out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def _report(qs, errors, label: str) -> int:
    print(f"{label}: {len(qs)} câu hỏi")
    for k, v in distribution(qs).items():
        print(f"  Theo {k}: {v}")
    if errors:
        print(f"KIỂM TRA THẤT BẠI: {len(errors)} lỗi")
        for e in errors[:20]:
            print("  -", e)
        return 1
    print("Kiểm tra: không trùng lặp, mọi đáp số tính lại bằng SQL đều khớp.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/sample.db")
    parser.add_argument("--out", default="eval/questions.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="giới hạn số câu, ví dụ 400")
    parser.add_argument("--verify-only", metavar="JSONL", default=None,
                        help="chỉ kiểm tra một file câu hỏi có sẵn trên --db, không sinh mới")
    args = parser.parse_args()

    if args.verify_only:
        with open(args.verify_only, encoding="utf-8") as f:
            loaded = [json.loads(line) for line in f if line.strip()]
        raise SystemExit(_report(loaded, verify(args.db, loaded), f"Đọc {args.verify_only}"))

    qs = generate(args.db, args.limit)
    write_jsonl(qs, args.out)
    raise SystemExit(_report(qs, verify(args.db, qs), f"Đã sinh -> {args.out}"))
