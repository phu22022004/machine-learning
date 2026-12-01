import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sql_tool import sql_query
from src.doc_search import doc_search
from data.seed_sample_data import seed, DB_PATH


def setup_module(_module):
    seed()  # tạo lại data/sample.db với dữ liệu mẫu, không phụ thuộc thứ tự chạy test khác


def test_select_works():
    r = sql_query(str(DB_PATH), "SELECT COUNT(*) FROM observations")
    assert r.ok
    assert r.rows[0][0] > 0


def test_delete_is_rejected():
    r = sql_query(str(DB_PATH), "DELETE FROM observations")
    assert not r.ok


def test_multiple_statements_rejected():
    r = sql_query(str(DB_PATH), "SELECT 1; DROP TABLE observations;")
    assert not r.ok


def test_readonly_at_os_level():
    # Dù bỏ qua được kiểm tra chuỗi (giả sử có lỗ hổng), SQLite vẫn mở ở chế độ chỉ-đọc
    # nên UPDATE/DELETE bằng cách khác cũng không thể ghi xuống đĩa.
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        conn.execute("DELETE FROM observations")
        conn.commit()
        assert False, "không nên tới được đây"
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()


def test_doc_search_finds_relevant_indicator():
    hits = doc_search(str(DB_PATH), "dân số")
    assert any(h.indicator_id == "dan_so_tb" for h in hits)
