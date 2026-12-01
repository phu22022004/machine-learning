"""
Tool sql_query: chỉ cho phép câu lệnh SELECT trên SQLite, không cho sửa/xoá dữ liệu.
Dùng cho tác tử truy vấn bảng observations/indicators/sources (xem data/schema.sql).
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

MAX_ROWS = 200  # chặn truy vấn trả về quá nhiều dòng, tốn token khi đưa vào observation

_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|PRAGMA|CREATE|REPLACE)\b",
    re.IGNORECASE,
)


@dataclass
class SqlResult:
    ok: bool
    rows: list[tuple] | None = None
    columns: list[str] | None = None
    error: str | None = None

    def as_observation(self) -> str:
        if not self.ok:
            return f"ERROR: {self.error}"
        if not self.rows:
            return "Không có dòng nào khớp."
        header = ", ".join(self.columns or [])
        body = "\n".join(str(r) for r in self.rows)
        return f"{header}\n{body}"


def sql_query(db_path: str, query: str) -> SqlResult:
    stripped = query.strip().rstrip(";")
    if not stripped.lower().startswith("select"):
        return SqlResult(ok=False, error="Chỉ cho phép câu lệnh SELECT.")
    if _FORBIDDEN.search(stripped):
        return SqlResult(ok=False, error="Câu lệnh chứa từ khoá bị cấm (chỉ đọc, không ghi).")
    if ";" in stripped:
        return SqlResult(ok=False, error="Không cho phép nhiều câu lệnh trong một lần gọi.")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)  # mở chỉ-đọc ở tầng OS luôn
    try:
        cur = conn.execute(stripped)
        rows = cur.fetchmany(MAX_ROWS + 1)
        columns = [d[0] for d in cur.description] if cur.description else []
        truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]
        if truncated:
            columns = columns  # giữ nguyên, chỉ cảnh báo qua observation
        return SqlResult(ok=True, rows=rows, columns=columns)
    except sqlite3.Error as e:
        return SqlResult(ok=False, error=str(e))
    finally:
        conn.close()


if __name__ == "__main__":
    import sys
    db = sys.argv[1] if len(sys.argv) > 1 else "data/sample.db"
    print(sql_query(db, "SELECT name FROM sqlite_master WHERE type='table'").as_observation())
    print(sql_query(db, "DELETE FROM observations").as_observation())  # phải bị chặn
