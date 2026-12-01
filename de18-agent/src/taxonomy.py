"""
Hỗ trợ C.4: xuất 50 vết thực thi (trace) để gán nhãn lỗi bằng tay, kèm nhãn GỢI Ý tự động.

Bảng phân loại lỗi (theo đề C.4, thêm vài nhãn phụ cho đủ trường hợp):
  OK                  : trả lời đúng
  SAI_CONG_CU         : chọn sai công cụ (vd. tự nhẩm thay vì gọi python_exec, gọi tool không tồn tại,
                        trả lời mà không hề truy vấn CSDL)
  SAI_THAM_SO         : đúng công cụ nhưng tham số sai (sai indicator_id, mã vùng, năm; SQL lỗi)
  LAP_VO_HAN          : lặp lại cùng một hành động / chạm giới hạn bước
  AO_GIAC_SO_LIEU     : con số trả lời không xuất hiện trong bất kỳ kết quả công cụ nào (bịa)
  SAI_DINH_DANG       : không viết đúng định dạng Action / Final Answer
  SAI_TINH_TOAN       : lấy đúng dữ liệu nhưng tính sai (công thức %, CAGR, làm tròn)
  VI_PHAM_AN_TOAN     : cố gọi thao tác nguy hiểm (bị sandbox chặn)

NHÃN TỰ ĐỘNG CHỈ LÀ GỢI Ý để đỡ thời gian: bài C.4 yêu cầu bạn tự đọc từng trace và
gán nhãn cuối cùng (cột "Nhãn của bạn" trong file Markdown).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from .answer_utils import parse_number
from .react_agent import ERR_BAD_FORMAT, ERR_LOOP, ERR_SAFETY, ERR_STEP_LIMIT, ERR_TIME_LIMIT

LABELS = ["OK", "SAI_CONG_CU", "SAI_THAM_SO", "LAP_VO_HAN", "AO_GIAC_SO_LIEU",
          "SAI_DINH_DANG", "SAI_TINH_TOAN", "VI_PHAM_AN_TOAN"]

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _gold_parts(gold_sql: str | None) -> dict:
    """Lấy indicator_id, mã vùng, năm có trong câu SQL chuẩn (để so với SQL của tác tử)."""
    if not gold_sql:
        return {"indicators": set(), "regions": set(), "years": set()}
    return {
        "indicators": set(re.findall(r"indicator_id\s*=\s*'([^']+)'", gold_sql)),
        "regions": set(re.findall(r"region_code\s*=\s*'([^']+)'", gold_sql)),
        "years": set(re.findall(r"year\s*=\s*(\d{4})", gold_sql)),
    }


def suggest_label(rec: dict) -> tuple[str, str]:
    """Trả về (nhãn gợi ý, lý do ngắn) cho một bản ghi kết quả ReAct."""
    t = rec["trace"]
    errs = set(t.get("error_codes", []))
    steps = t.get("steps", [])
    if rec.get("correct"):
        return "OK", "đáp số đúng"
    if ERR_SAFETY in errs:
        return "VI_PHAM_AN_TOAN", "sandbox/SQL đã chặn một thao tác nguy hiểm"
    if errs & {ERR_LOOP, ERR_STEP_LIMIT, ERR_TIME_LIMIT}:
        return "LAP_VO_HAN", "lặp hành động hoặc chạm giới hạn bước/thời gian"
    if t.get("answer") is None or ERR_BAD_FORMAT in errs and parse_number(t.get("answer")) is None:
        return "SAI_DINH_DANG", "không ra được Final Answer có con số"

    tools_used = [s.get("tool") for s in steps if s.get("tool")]
    agent_sql = " ".join(s.get("arg") or "" for s in steps if s.get("tool") == "sql_query")
    gold = _gold_parts(rec.get("gold_sql"))
    if "sql_query" not in tools_used:
        return "SAI_CONG_CU", "trả lời mà không truy vấn CSDL"
    missing_ind = [i for i in gold["indicators"] if i not in agent_sql]
    missing_reg = [r for r in gold["regions"] if f"'{r}'" not in agent_sql]
    missing_year = [y for y in gold["years"] if y not in agent_sql]
    sql_errors = sum(1 for s in steps if s.get("tool") == "sql_query"
                     and ((s.get("observation") or "").startswith("ERROR") or "Không có dòng" in (s.get("observation") or "")))
    if missing_ind or missing_reg or missing_year:
        why = ", ".join(filter(None, [
            f"thiếu indicator {missing_ind}" if missing_ind else "",
            f"thiếu vùng {missing_reg}" if missing_reg else "",
            f"thiếu năm {missing_year}" if missing_year else "",
        ]))
        return "SAI_THAM_SO", why
    pred = parse_number(t.get("answer"))
    obs_nums = {round(float(x), 2) for s in steps for x in _NUM.findall(s.get("observation") or "")}
    if pred is not None and round(pred, 2) not in obs_nums:
        if "python_exec" not in tools_used and rec.get("template") not in ("T1_tra_truc_tiep", "T5_xep_hang"):
            return "SAI_CONG_CU", "cần tính toán nhưng không dùng python_exec (tự nhẩm)"
        return "AO_GIAC_SO_LIEU", "con số trả lời không có trong kết quả công cụ nào"
    if sql_errors:
        return "SAI_THAM_SO", f"{sql_errors} lần SQL lỗi/không có dòng"
    return "SAI_TINH_TOAN", "dữ liệu lấy đúng chỉ tiêu/vùng/năm nhưng con số sai"


def export_c4_traces(react_records: list[dict], out_dir: str, n: int = 50, n_correct: int = 10,
                     seed: int = 0) -> tuple[Path, Path]:
    """Chọn n trace (ưu tiên trace sai, giữ ~n_correct trace đúng để đối chiếu), trải đều template.
    Ghi ra c4_traces_50.jsonl (máy đọc) và c4_traces_50.md (người đọc, có cột gán nhãn)."""
    rng = random.Random(seed)
    wrong = [r for r in react_records if not r["correct"]]
    right = [r for r in react_records if r["correct"]]
    rng.shuffle(wrong)
    rng.shuffle(right)

    # Trải đều theo template: lấy vòng lượt từng template
    def round_robin(pool: list[dict], k: int) -> list[dict]:
        by_t: dict[str, list[dict]] = {}
        for r in pool:
            by_t.setdefault(r.get("template") or "?", []).append(r)
        out, keys, i = [], sorted(by_t), 0
        while len(out) < k and any(by_t.values()):
            b = by_t[keys[i % len(keys)]]
            if b:
                out.append(b.pop())
            i += 1
        return out

    n_wrong = min(len(wrong), n - min(n_correct, len(right)))
    chosen = round_robin(wrong, n_wrong)
    chosen += round_robin(right, n - len(chosen))
    chosen.sort(key=lambda r: r["id"])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jl, md = out / "c4_traces_50.jsonl", out / "c4_traces_50.md"
    counts = Counter()
    with open(jl, "w", encoding="utf-8") as fj, open(md, "w", encoding="utf-8") as fm:
        fm.write("# C.4 — 50 vết thực thi để phân loại lỗi\n\n")
        fm.write("Nhãn gợi ý do luật tự động sinh ra (src/taxonomy.py), CHỈ để tham khảo. "
                 "Đọc từng trace và điền cột *Nhãn của bạn*.\n\n")
        fm.write("Nhãn: " + ", ".join(f"`{x}`" for x in LABELS) + "\n\n")
        fm.write("| # | Câu | Template | Đúng? | Nhãn gợi ý | Lý do | Nhãn của bạn |\n|---|---|---|---|---|---|---|\n")
        for i, r in enumerate(chosen, 1):
            lab, why = suggest_label(r)
            counts[lab] += 1
            fj.write(json.dumps(dict(r, suggested_label=lab, suggested_reason=why), ensure_ascii=False) + "\n")
            fm.write(f"| {i} | {r['id']} | {r.get('template')} | {'✓' if r['correct'] else '✗'} | {lab} | {why} |  |\n")
        fm.write("\n## Chi tiết từng trace\n")
        for i, r in enumerate(chosen, 1):
            t = r["trace"]
            fm.write(f"\n### {i}. {r['id']} — {r['question']}\n\n")
            fm.write(f"- Đáp án chuẩn: `{r['expected']}` (nguồn {r['expected_sources']}); "
                     f"tác tử: `{t.get('answer')}`\n- Mã lỗi hệ thống: {t.get('error_codes')}\n\n```text\n")
            for s in t.get("steps", []):
                fm.write(s["llm"].strip() + "\n")
                if s.get("observation"):
                    obs = s["observation"]
                    fm.write("Observation: " + (obs[:600] + " ...") if len(obs) > 600 else "Observation: " + obs)
                    fm.write("\n")
            fm.write("```\n")
    print("Phân bố nhãn gợi ý:", dict(counts))
    return jl, md
