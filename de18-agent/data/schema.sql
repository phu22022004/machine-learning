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
  definition   TEXT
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
