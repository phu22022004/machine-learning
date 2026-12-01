-- Schema đề xuất (dạng "long format"): một dòng = một con số, dễ sinh câu hỏi.
-- Xem tài liệu kế hoạch mục 6.3.

CREATE TABLE IF NOT EXISTS observations (
  indicator_id TEXT NOT NULL,   -- ví dụ 'dan_so_trung_binh'
  region_code  TEXT NOT NULL,   -- 'VN' (toàn quốc) hoặc mã vùng kinh tế, xem region_map
  year         INTEGER NOT NULL,
  value        REAL NOT NULL,
  source_id    TEXT NOT NULL,
  FOREIGN KEY (indicator_id) REFERENCES indicators(indicator_id),
  FOREIGN KEY (source_id) REFERENCES sources(source_id)
);

CREATE TABLE IF NOT EXISTS indicators (
  indicator_id TEXT PRIMARY KEY,
  name_vi      TEXT NOT NULL,
  unit         TEXT NOT NULL,
  scope        TEXT NOT NULL,   -- lĩnh vực: dân số / lao động / giáo dục / y tế / doanh nghiệp
  definition   TEXT,
  -- Loại chỉ tiêu, quyết định template câu hỏi nào có nghĩa (scripts/gen_questions.py):
  --   'tong'  : đại lượng cộng dồn được (dân số, số doanh nghiệp...) -> hỏi tăng trưởng %, CAGR, tỷ trọng vùng/cả nước
  --   'muc'   : mức bình quân, không cộng dồn (năng suất lao động...) -> hỏi tăng trưởng %, CAGR, không hỏi tỷ trọng
  --   'ty_le' : tỷ lệ/tỷ số (%, ‰, số con/phụ nữ...) -> hỏi chênh lệch (điểm), không hỏi % tăng trưởng hay tỷ trọng
  kind         TEXT NOT NULL DEFAULT 'muc'
);

CREATE TABLE IF NOT EXISTS regions (
  region_code TEXT PRIMARY KEY,  -- 'VN' hoặc mã vùng kinh tế
  name_vi     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
  source_id   TEXT PRIMARY KEY,
  publication TEXT NOT NULL,    -- ví dụ 'Niên giám Thống kê 2023'
  table_no    TEXT,
  page        INTEGER,
  url         TEXT
);

CREATE TABLE IF NOT EXISTS region_map (
  old_code TEXT,
  old_name TEXT,
  new_code TEXT,
  new_name TEXT,
  effective_date TEXT
);

CREATE INDEX IF NOT EXISTS idx_obs_lookup ON observations(indicator_id, region_code, year);
