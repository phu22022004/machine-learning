"""
Đọc con số và nguồn trong câu trả lời cuối của tác tử, và chấm đúng/sai (D.4).

Định dạng câu trả lời mong muốn:  "Final Answer: 314.8 | Sources: NGTK2025_PL_B35"
Nhưng model nhỏ hay viết lệch, ví dụ "314,8 triệu đồng (năm 2024) | Sources: ...",
nên phần đọc số phải chịu được: dấu phẩy thập phân kiểu Việt Nam, dấu chấm phân cách
hàng nghìn (2.415.165), và con số năm (2024) lẫn vào.
"""

from __future__ import annotations

import re

REL_TOL = 0.001  # 0,1%: ngưỡng sai số tương đối của đề bài D.4

_NUM_TOKEN = re.compile(r"-?\d[\d.,]*")


def _token_to_float(tok: str) -> float | None:
    tok = tok.rstrip(".,")
    neg = tok.startswith("-")
    body = tok.lstrip("-")
    if not body:
        return None
    if "." in body and "," in body:
        # Có cả hai: dấu xuất hiện SAU CÙNG là dấu thập phân, dấu kia là phân cách nghìn.
        dec = "." if body.rfind(".") > body.rfind(",") else ","
        thou = "," if dec == "." else "."
        body = body.replace(thou, "").replace(dec, ".")
    elif body.count(",") > 1:
        body = body.replace(",", "")            # 2,415,165 -> 2415165
    elif body.count(",") == 1:
        body = body.replace(",", ".")           # 1,79 -> 1.79 (kiểu Việt Nam)
    elif body.count(".") > 1:
        body = body.replace(".", "")            # 2.415.165 -> 2415165
    try:
        v = float(body)
    except ValueError:
        return None
    return -v if neg else v


def answer_part(answer: str | None) -> str:
    """Phần trước 'Sources:' (và trước dấu '|')."""
    if not answer:
        return ""
    head = re.split(r"\|?\s*Sources?\s*:", answer, maxsplit=1, flags=re.I)[0]
    return head.split("|")[0]


def parse_number(answer: str | None) -> float | None:
    """Lấy con số đáp án. Bỏ qua các số trông như năm (1990-2035) nếu còn số khác."""
    nums = [_token_to_float(t) for t in _NUM_TOKEN.findall(answer_part(answer))]
    nums = [x for x in nums if x is not None]
    if not nums:
        return None
    non_year = [x for x in nums if not (x.is_integer() and 1990 <= x <= 2035)]
    return (non_year or nums)[0]


def normalize_answer(answer: str | None) -> float | None:
    """Khoá dùng để bỏ phiếu: con số làm tròn 2 chữ số (đáp án chuẩn cũng làm tròn 2 chữ số),
    để '1,79' và '1.7900' được tính là cùng một đáp án."""
    v = parse_number(answer)
    return None if v is None else round(v, 2)


def extract_sources(answer: str | None) -> list[str]:
    """Danh sách source_id sau 'Sources:'."""
    if not answer:
        return []
    m = re.search(r"Sources?\s*:\s*(.*)", answer, flags=re.I | re.S)
    if not m:
        return []
    parts = re.split(r"[,;\s]+", m.group(1).strip())
    return [p.strip(" .[]()'\"") for p in parts if p.strip(" .[]()'\"") and p.strip().upper() != "NONE"]


def is_correct(pred: float | None, expected: float, rel_tol: float = REL_TOL) -> bool:
    """Đúng nếu sai số tương đối ≤ 0,1%, HOẶC làm tròn 2 chữ số thì trùng đáp án chuẩn
    (đáp án chuẩn đã làm tròn 2 chữ số; với số rất nhỏ như -0.08, sai số làm tròn
    có thể vượt 0,1% dù model tính đúng)."""
    if pred is None:
        return False
    if expected == 0:
        return abs(pred) < 0.005
    if abs(pred - expected) / abs(expected) <= rel_tol:
        return True
    return abs(round(pred, 2) - expected) < 1e-9
