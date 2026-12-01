"""
Tool doc_search: tìm theo từ khoá trên bảng indicators/sources, giúp tác tử
biết indicator_id/tên bảng đúng trước khi gọi sql_query. Bản tối thiểu dùng
so khớp từ khoá đơn giản (không cần embedding/FAISS — xem kế hoạch mục 6.2/A.1).
"""

from __future__ import annotations

import sqlite3
import unicodedata
from dataclasses import dataclass


def _normalize(text: str) -> str:
    """Bỏ dấu tiếng Việt và hạ chữ thường để so khớp không phân biệt dấu/hoa-thường."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.lower()


@dataclass
class DocHit:
    indicator_id: str
    name_vi: str
    unit: str
    scope: str
    score: int


def doc_search(db_path: str, query: str, top_k: int = 5) -> list[DocHit]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT indicator_id, name_vi, unit, scope, definition FROM indicators"
        ).fetchall()
    finally:
        conn.close()

    q_tokens = set(_normalize(query).split())
    hits: list[DocHit] = []
    for indicator_id, name_vi, unit, scope, definition in rows:
        haystack = _normalize(f"{indicator_id} {name_vi} {scope} {definition or ''}")
        score = sum(1 for t in q_tokens if t and t in haystack)
        if score > 0:
            hits.append(DocHit(indicator_id, name_vi, unit, scope, score))

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]


def doc_search_as_observation(db_path: str, query: str, top_k: int = 5) -> str:
    hits = doc_search(db_path, query, top_k)
    if not hits:
        return "Không tìm thấy chỉ tiêu nào khớp từ khoá."
    lines = [f"{h.indicator_id} | {h.name_vi} ({h.unit}) | lĩnh vực: {h.scope}" for h in hits]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    db = sys.argv[1] if len(sys.argv) > 1 else "data/sample.db"
    print(doc_search_as_observation(db, "dân số"))
