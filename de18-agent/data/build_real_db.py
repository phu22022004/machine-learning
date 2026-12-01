"""
Tạo CSDL số liệu THẬT (D.1) từ Niên giám Thống kê quốc gia 2025 (Cục Thống kê, xuất bản 7/2026).

Nguồn: https://www.nso.gov.vn/default/2026/07/nien-giam-thong-ke-2025/
File PDF: https://www.nso.gov.vn/wp-content/uploads/2026/07/NG-TOAN-QUOC-2025-1.pdf (1557 trang)

Số liệu đã được trích từ PDF ra `data/real/ngtk2025_vung.csv` bằng
`scripts/extract_ngtk_browser.js` (xem cách chạy lại trong file đó). File CSV ở dạng
"wide": mỗi dòng = 1 chỉ tiêu × 1 vùng, các năm và giá trị cách nhau bởi dấu ';'.
Script này chỉ đọc CSV + metadata bên dưới, kiểm tra tính nhất quán, rồi nạp vào SQLite
đúng `data/schema.sql`.

Vì sao dùng PHỤ LỤC 34 tỉnh (biểu số 6, 11, ...) thay cho các biểu 63 tỉnh ở thân Niên giám:
- Phụ lục có chuỗi ĐỦ 6 năm liền nhau 2020-2025; biểu 63 tỉnh bỏ năm 2021.
- Phụ lục gộp theo 6 vùng kinh tế MỚI (sau sắp xếp tỉnh 01/7/2025), số liệu các năm cũ
  đã được Cục Thống kê tính lại theo địa giới mới, nên so sánh giữa các năm là nhất quán.
- Ta chỉ dùng dòng CẢ NƯỚC + 6 vùng, không dùng cấp tỉnh (đúng yêu cầu D.1).

Giáo dục và y tế cấp vùng chỉ có số năm 2025 (biểu 142-151). Để có chuỗi thời gian,
thêm số liệu cả nước nhiều năm từ biểu 333 (giáo viên, học sinh) và 340 (giường bệnh, bác sĩ).

Chạy (từ thư mục de18-agent/):
    python data/build_real_db.py               # tạo data/real.db
    python data/build_real_db.py --out x.db
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent
CSV_PATH = HERE / "real" / "ngtk2025_vung.csv"
SCHEMA_PATH = HERE / "schema.sql"
DEFAULT_DB = HERE / "real.db"

PDF_URL = "https://www.nso.gov.vn/wp-content/uploads/2026/07/NG-TOAN-QUOC-2025-1.pdf"

# 6 vùng kinh tế - xã hội theo cách phân vùng dùng trong Phụ lục 34 tỉnh của NGTK 2025.
REGIONS = {
    "VN": "Cả nước",
    "DBSH": "Đồng bằng sông Hồng",
    "TDMNPB": "Trung du và miền núi phía Bắc",
    "BTB": "Bắc Trung Bộ",
    "DHNTB_TN": "Duyên hải Nam Trung Bộ và Tây Nguyên",
    "DNB": "Đông Nam Bộ",
    "DBSCL": "Đồng bằng sông Cửu Long",
    # Một số biểu doanh nghiệp (55, 56, 66) có dòng "Không xác định": doanh nghiệp không phân bổ
    # được về vùng nào (chủ yếu dầu khí). Cần dòng này để tổng các vùng khớp cả nước.
    "KXD": "Không xác định (doanh nghiệp không phân bổ theo vùng)",
}

# indicator_id -> (tên, đơn vị, lĩnh vực, loại, định nghĩa/ghi chú)
INDICATORS = {
    # --- Dân số ---
    "dan_so_tb": ("Dân số trung bình", "nghìn người", "dân số", "tong", None),
    "ty_so_gioi_tinh": ("Tỷ số giới tính của dân số", "nam/100 nữ", "dân số", "ty_le", None),
    "tong_ty_suat_sinh": ("Tổng tỷ suất sinh", "con/phụ nữ", "dân số", "ty_le", None),
    "ty_le_tang_dan_so": ("Tỷ lệ tăng dân số", "%", "dân số", "ty_le", None),
    "tuoi_tho_tb": ("Tuổi thọ trung bình tính từ lúc sinh", "năm", "dân số", "ty_le", None),
    # --- Lao động ---
    "luc_luong_lao_dong": ("Lực lượng lao động từ 15 tuổi trở lên", "nghìn người", "lao động", "tong", None),
    "lao_dong_co_viec_lam": ("Số lao động có việc làm trong nền kinh tế", "nghìn người", "lao động", "tong", None),
    "ty_le_lao_dong_phi_chinh_thuc": ("Tỷ lệ lao động có việc làm phi chính thức", "%", "lao động", "ty_le", None),
    "ty_le_lao_dong_qua_dao_tao": ("Tỷ lệ lao động từ 15 tuổi trở lên đã qua đào tạo", "%", "lao động", "ty_le", None),
    "nang_suat_lao_dong": ("Năng suất lao động", "triệu đồng/lao động", "lao động", "muc",
                           "Giá hiện hành"),
    "ty_le_that_nghiep": ("Tỷ lệ thất nghiệp trong độ tuổi lao động", "%", "lao động", "ty_le", None),
    # --- Doanh nghiệp ---
    "so_dn_dang_hd": ("Số doanh nghiệp đang hoạt động tại thời điểm 31/12", "doanh nghiệp", "doanh nghiệp", "tong", None),
    "so_dn_tren_1000_dan": ("Số doanh nghiệp đang hoạt động bình quân trên 1000 dân", "doanh nghiệp/1000 dân",
                            "doanh nghiệp", "ty_le", None),
    "so_dn_co_kqsxkd": ("Số doanh nghiệp đang hoạt động có kết quả sản xuất kinh doanh tại thời điểm 31/12",
                        "doanh nghiệp", "doanh nghiệp", "tong", None),
    "lao_dong_trong_dn": ("Tổng số lao động trong các doanh nghiệp đang hoạt động có kết quả sản xuất kinh doanh",
                          "người", "doanh nghiệp", "tong", None),
    "ty_suat_loi_nhuan_dn": ("Tỷ suất lợi nhuận của doanh nghiệp đang hoạt động có kết quả sản xuất kinh doanh",
                             "%", "doanh nghiệp", "ty_le", None),
    # --- Giáo dục ---
    "so_giao_vien_pt": ("Số giáo viên phổ thông trực tiếp giảng dạy tại thời điểm 30/9", "người", "giáo dục", "tong",
                        "Năm 2025 = năm học 2025-2026"),
    "so_hoc_sinh_pt": ("Số học sinh phổ thông tại thời điểm 30/9", "người", "giáo dục", "tong",
                       "Năm 2025 = năm học 2025-2026"),
    "hs_binh_quan_lop": ("Số học sinh phổ thông bình quân một lớp học", "học sinh", "giáo dục", "ty_le",
                         "Năm 2025 = năm học 2025-2026"),
    "hs_binh_quan_giao_vien": ("Số học sinh phổ thông bình quân một giáo viên", "học sinh", "giáo dục", "ty_le",
                               "Năm 2025 = năm học 2025-2026"),
    "so_giao_vien_pt_nghin": ("Số giáo viên phổ thông trực tiếp giảng dạy (cả nước, chuỗi nhiều năm)", "nghìn người",
                              "giáo dục", "tong", "Năm N = năm học N-(N+1), thời điểm 30/9/N"),
    "so_hoc_sinh_pt_nghin": ("Số học sinh phổ thông (cả nước, chuỗi nhiều năm)", "nghìn học sinh", "giáo dục", "tong",
                             "Năm N = năm học N-(N+1), thời điểm 30/9/N"),
    # --- Y tế ---
    "so_bac_si_cong_lap": ("Số bác sĩ trong khu vực công lập", "người", "y tế", "tong", None),
    "ty_le_sdd_can_nang_theo_tuoi": ("Tỷ lệ trẻ em dưới 5 tuổi bị suy dinh dưỡng thể nhẹ cân (cân nặng theo tuổi)",
                                     "%", "y tế", "ty_le", None),
    "ty_le_sdd_chieu_cao_theo_tuoi": ("Tỷ lệ trẻ em dưới 5 tuổi bị suy dinh dưỡng thể thấp còi (chiều cao theo tuổi)",
                                      "%", "y tế", "ty_le", None),
    "ty_le_sdd_can_nang_theo_chieu_cao": ("Tỷ lệ trẻ em dưới 5 tuổi bị suy dinh dưỡng thể gầy còm (cân nặng theo chiều cao)",
                                          "%", "y tế", "ty_le", None),
    "so_giuong_benh_nghin": ("Số giường bệnh (cả nước)", "nghìn giường", "y tế", "tong",
                             "Không gồm giường của trạm y tế xã, phường, cơ quan, xí nghiệp"),
    "giuong_benh_tren_1van_dan": ("Số giường bệnh bình quân 1 vạn dân (cả nước)", "giường", "y tế", "ty_le",
                                  "Không gồm giường của trạm y tế xã, phường, cơ quan, xí nghiệp"),
    "so_bac_si_nghin": ("Số bác sĩ (cả nước)", "nghìn người", "y tế", "tong",
                        "2019-2021 không gồm bác sĩ tuyến Trung ương; 2020-2021 không gồm bác sĩ ngoài công lập"),
    "bac_si_tren_1van_dan": ("Số bác sĩ bình quân 1 vạn dân (cả nước)", "người", "y tế", "ty_le",
                             "2019-2021 không gồm bác sĩ tuyến Trung ương; 2020-2021 không gồm bác sĩ ngoài công lập"),
}

# Tên biểu, dùng cho bảng sources (doc_search tìm được theo tên biểu).
TABLE_TITLES = {
    "6": "Dân số trung bình phân theo địa phương",
    "11": "Tỷ số giới tính của dân số phân theo địa phương",
    "16": "Tổng tỷ suất sinh phân theo địa phương",
    "19": "Tỷ lệ tăng dân số phân theo địa phương",
    "24": "Tuổi thọ trung bình tính từ lúc sinh phân theo địa phương",
    "31": "Lực lượng lao động từ 15 tuổi trở lên phân theo địa phương",
    "32": "Số lao động có việc làm trong nền kinh tế phân theo địa phương",
    "33": "Tỷ lệ lao động có việc làm phi chính thức phân theo địa phương",
    "34": "Tỷ lệ lao động từ 15 tuổi trở lên đã qua đào tạo phân theo địa phương",
    "35": "Năng suất lao động phân theo địa phương",
    "38": "Tỷ lệ thất nghiệp trong độ tuổi lao động phân theo địa phương",
    "53": "Số doanh nghiệp đang hoạt động tại thời điểm 31/12 hàng năm phân theo địa phương",
    "54": "Số doanh nghiệp đang hoạt động bình quân trên 1000 dân phân theo địa phương",
    "55": "Số doanh nghiệp đang hoạt động có kết quả SXKD tại thời điểm 31/12 phân theo địa phương",
    "56": "Tổng số lao động trong các doanh nghiệp đang hoạt động có kết quả SXKD phân theo địa phương",
    "66": "Tỷ suất lợi nhuận của doanh nghiệp đang hoạt động có kết quả SXKD phân theo địa phương",
    "142": "Số giáo viên phổ thông trực tiếp giảng dạy tại thời điểm 30/9/2025 phân theo địa phương",
    "143": "Số học sinh phổ thông tại thời điểm 30/9/2025 phân theo địa phương",
    "146": "Số học sinh phổ thông bình quân một lớp học tại thời điểm 30/9/2025 phân theo địa phương",
    "147": "Số học sinh phổ thông bình quân một giáo viên tại thời điểm 30/9/2025 phân theo địa phương",
    "149": "Số bác sĩ trong khu vực công lập phân theo địa phương",
    "151": "Tỷ lệ trẻ em dưới 5 tuổi bị suy dinh dưỡng năm 2025 phân theo địa phương",
    "333": "Số giáo viên và học sinh phổ thông tại thời điểm 30/9",
    "340": "Số giường bệnh và số bác sĩ",
}

# Chỉ tiêu 'tong' có tổng 6 vùng phải xấp xỉ cả nước (sai số do làm tròn từng vùng).
SUM_CHECK_REL_TOL = 0.002  # 0,2%


def read_csv(path: Path = CSV_PATH) -> list[dict]:
    """Đọc CSV wide -> danh sách observation (long format)."""
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            years = [int(y) for y in row["years"].split(";")]
            values = [float(v) for v in row["values"].split(";")]
            if len(years) != len(values):
                raise ValueError(f"Số năm khác số giá trị: {row}")
            for y, v in zip(years, values):
                out.append({
                    "indicator_id": row["indicator_id"], "region_code": row["region_code"],
                    "year": y, "value": v, "source_id": row["source_id"], "page": int(row["page"]),
                })
    return out


def source_rows(obs: list[dict]) -> list[tuple]:
    """Một source_id = một biểu. Trang = trang in (số in ở chân trang) đầu tiên của biểu."""
    first_page: dict[str, int] = {}
    for o in obs:
        sid = o["source_id"]
        first_page[sid] = min(first_page.get(sid, 10**9), o["page"])
    rows = []
    for sid, page in sorted(first_page.items()):
        table_no = sid.rsplit("_B", 1)[1]
        part = "Phụ lục 34 tỉnh, " if "_PL_" in sid else ""
        publication = f"Niên giám Thống kê 2025 ({part}Biểu {table_no}: {TABLE_TITLES[table_no]})"
        rows.append((sid, publication, table_no, page, PDF_URL))
    return rows


def validate(obs: list[dict]) -> list[str]:
    """Trả về danh sách lỗi; rỗng nghĩa là dữ liệu nhất quán."""
    errors = []
    seen = set()
    for o in obs:
        key = (o["indicator_id"], o["region_code"], o["year"])
        if key in seen:
            errors.append(f"trùng khoá {key}")
        seen.add(key)
        if o["indicator_id"] not in INDICATORS:
            errors.append(f"chỉ tiêu không có metadata: {o['indicator_id']}")
        if o["region_code"] not in REGIONS:
            errors.append(f"mã vùng lạ: {o['region_code']}")

    # Tổng 6 vùng ≈ cả nước, cho các chỉ tiêu cộng dồn có đủ 6 vùng.
    by_key = {(o["indicator_id"], o["region_code"], o["year"]): o["value"] for o in obs}
    regions = [r for r in REGIONS if r not in ("VN", "KXD")]
    for (iid, region, year), vn_value in by_key.items():
        if region != "VN" or INDICATORS.get(iid, ("",) * 4)[3] != "tong":
            continue
        parts = [by_key.get((iid, r, year)) for r in regions]
        if any(p is None for p in parts):
            continue  # chỉ tiêu chỉ có số cả nước
        total = sum(parts) + by_key.get((iid, "KXD", year), 0.0)
        if abs(total - vn_value) > SUM_CHECK_REL_TOL * abs(vn_value):
            errors.append(f"{iid} {year}: tổng vùng {total:.1f} lệch cả nước {vn_value:.1f}")
    return errors


def build(db_path: Path = DEFAULT_DB, csv_path: Path = CSV_PATH) -> int:
    obs = read_csv(csv_path)
    errors = validate(obs)
    if errors:
        raise ValueError("Dữ liệu không nhất quán:\n" + "\n".join(errors))

    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.executemany(
            "INSERT INTO indicators (indicator_id, name_vi, unit, scope, definition, kind) VALUES (?, ?, ?, ?, ?, ?)",
            [(iid, name, unit, scope, definition or name, kind)
             for iid, (name, unit, scope, kind, definition) in INDICATORS.items()],
        )
        conn.executemany("INSERT INTO regions VALUES (?, ?)", list(REGIONS.items()))
        conn.executemany("INSERT INTO sources VALUES (?, ?, ?, ?, ?)", source_rows(obs))
        conn.executemany(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?)",
            [(o["indicator_id"], o["region_code"], o["year"], o["value"], o["source_id"]) for o in obs],
        )
        conn.commit()
    finally:
        conn.close()
    return len(obs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_DB))
    args = parser.parse_args()
    n = build(Path(args.out))
    print(f"Đã tạo {args.out}: {n} quan sát THẬT từ Niên giám Thống kê 2025, "
          f"{len(INDICATORS)} chỉ tiêu, 6 vùng + cả nước.")
