/*
 * Trích số liệu cấp CẢ NƯỚC + 6 VÙNG từ PDF Niên giám Thống kê 2025 ra CSV
 * (data/real/ngtk2025_vung.csv), dùng pdf.js ngay trong trình duyệt.
 *
 * Vì sao chạy trong trình duyệt: máy chủ code (cloud) bị chặn mạng tới nso.gov.vn, còn
 * trình duyệt thì mở được. Không cần tải PDF (16 MB) về máy.
 *
 * Cách chạy lại:
 *   1. Mở https://www.nso.gov.vn/ trong trình duyệt (cùng origin với file PDF).
 *   2. Mở DevTools > Console, dán toàn bộ file này, Enter.
 *   3. Đợi ~30 giây; CSV được in ra console và copy vào clipboard (copy()).
 *   4. So SHA-256 in ra với `sha256sum data/real/ngtk2025_vung.csv` để chắc chắn khớp.
 *   Rồi chạy `python data/build_real_db.py` để kiểm tra tổng vùng = cả nước và tạo data/real.db.
 *
 * Cách trích: mỗi dòng chữ của trang PDF được ghép lại theo toạ độ (các mảnh chữ sát nhau
 * < 1.2 đơn vị được nối thành 1 token, vì PDF hay tách "1517,4" thành "1517," + "4").
 * Sau đó lấy dòng CẢ NƯỚC, 6 vùng (và "Không xác định" ở biểu 55/56/66), số dạng
 * "97582,7" / "1.898,5" -> 97582.7 / 1898.5. Số trang ghi trong CSV là trang IN ở chân trang.
 */
(async () => {
  const PDF = '/wp-content/uploads/2026/07/NG-TOAN-QUOC-2025-1.pdf';
  if (!window.pdfjsLib) {
    await new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js';
      s.onload = res; s.onerror = rej; document.head.appendChild(s);
    });
    pdfjsLib.GlobalWorkerOptions.workerSrc =
      'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';
  }
  const pdf = await pdfjsLib.getDocument({ data: await (await fetch(PDF)).arrayBuffer() }).promise;

  // Ghép các mảnh chữ thành dòng; token cách nhau bởi " | ".
  async function mlines(n) {
    const tc = await (await pdf.getPage(n)).getTextContent();
    const rows = {};
    for (const it of tc.items) {
      if (!it.str.trim()) continue;
      const y = Math.round(it.transform[5] / 3) * 3;
      (rows[y] = rows[y] || []).push({ x: it.transform[4], w: it.width, s: it.str });
    }
    return Object.keys(rows).map(Number).sort((a, b) => b - a).map(y => {
      const toks = []; let cur = null;
      for (const it of rows[y].sort((a, b) => a.x - b.x)) {
        if (cur && it.x - (cur.x + cur.w) < 1.2) { cur.s += it.s; cur.w = it.x + it.w - cur.x; }
        else { if (cur) toks.push(cur); cur = { ...it }; }
      }
      if (cur) toks.push(cur);
      return toks.map(t => t.s.trim()).join(' | ');
    });
  }

  const REG = [['VN', /^CẢ NƯỚC/], ['DBSH', /^Đồng bằng sông Hồng/],
    ['TDMNPB', /^T ?rung du và miền núi phía Bắc/], ['BTB', /^Bắc Trung Bộ/],
    ['DHNTB_TN', /^Duyên hải Nam Trung Bộ/], ['DNB', /^Đông Nam Bộ/],
    ['DBSCL', /^Đồng bằng sông Cửu Long/], ['KXD', /^Không xác định/]];
  const NUM = /^-?\d{1,3}(\.\d{3})+(,\d+)?$|^-?\d+(,\d+)?$/;
  const toNum = s => s.replace(/\./g, '').replace(',', '.');
  const nums = line => line.split(' | ').map(t => t.trim()).filter(t => NUM.test(t)).map(toNum);
  const isAscii = l => /^[\x20-\x7E]*$/.test(l);

  // Đọc 1 biểu (có thể trải 2-3 trang "(Tiếp theo)").
  async function table(start, tno) {
    const res = {}; let years = null;
    for (let n = start; n < start + 4; n++) {
      const L = await mlines(n);
      const head = L.slice(0, 4).join(' ');
      if (n > start && !(new RegExp('(^|\\D)' + tno + '(\\D|$)').test(head) && /Tiếp theo|Cont/.test(head))) break;
      const printed = +((L[L.length - 1].match(/\b(\d{3,4})\b/) || [])[1]);
      if (!years) {
        const hy = [];
        for (const l of L.slice(0, 14)) {
          if (/^CẢ NƯỚC|^Đồng bằng|^Duyên hải/.test(l)) break;
          for (const m of l.matchAll(/\b(20\d\d)\b/g)) hy.push(+m[1]);
        }
        years = [...new Set(hy)];
      }
      for (let i = 0; i < L.length; i++) {
        const J = L[i].replace(/ \| /g, ' ');
        for (const [code, rx] of REG) {
          if (rx.test(J) && !res[code]) {
            let v = nums(L[i]);
            // tên vùng tiếng Việt một dòng, số nằm ở dòng tên tiếng Anh ngay dưới
            if (!v.length && L[i + 1] && isAscii(L[i + 1])) v = nums(L[i + 1]);
            if (v.length) res[code] = { v, printed };
          }
        }
      }
    }
    return { years, res };
  }

  // [số biểu, trang PDF đầu tiên, [[indicator_id, cột]]]. Biểu giáo dục/y tế chỉ có năm 2025.
  const SPECS = [[6, 1160, [['dan_so_tb', 0]]], [11, 1170, [['ty_so_gioi_tinh', 0]]],
    [16, 1179, [['tong_ty_suat_sinh', 0]]], [19, 1185, [['ty_le_tang_dan_so', 0]]],
    [24, 1194, [['tuoi_tho_tb', 0]]], [31, 1207, [['luc_luong_lao_dong', 0]]],
    [32, 1209, [['lao_dong_co_viec_lam', 0]]], [33, 1211, [['ty_le_lao_dong_phi_chinh_thuc', 0]]],
    [34, 1213, [['ty_le_lao_dong_qua_dao_tao', 0]]], [35, 1215, [['nang_suat_lao_dong', 0]]],
    [38, 1219, [['ty_le_that_nghiep', 0]]], [53, 1254, [['so_dn_dang_hd', 0]]],
    [54, 1256, [['so_dn_tren_1000_dan', 0]]], [55, 1258, [['so_dn_co_kqsxkd', 0]]],
    [56, 1260, [['lao_dong_trong_dn', 0]]], [66, 1284, [['ty_suat_loi_nhuan_dn', 0]]],
    [142, 1438, [['so_giao_vien_pt', 0]]], [143, 1440, [['so_hoc_sinh_pt', 0]]],
    [146, 1446, [['hs_binh_quan_lop', 0]]], [147, 1448, [['hs_binh_quan_giao_vien', 0]]],
    [149, 1458, [['so_bac_si_cong_lap', 0]]],
    [151, 1462, [['ty_le_sdd_can_nang_theo_tuoi', 0], ['ty_le_sdd_chieu_cao_theo_tuoi', 1],
      ['ty_le_sdd_can_nang_theo_chieu_cao', 2]]]];
  const SNAPSHOT_2025 = new Set([142, 143, 146, 147, 149, 151]);

  const rows = [], problems = [];
  for (const [tno, p, inds] of SPECS) {
    const r = await table(p, tno);
    const sid = 'NGTK2025_PL_B' + tno;
    for (const [iid, col] of inds) {
      for (const [code] of REG) {
        const x = r.res[code];
        if (!x) { if (code !== 'KXD') problems.push(`${tno}:${code} thiếu`); continue; }
        if (code === 'KXD' && ![55, 56, 66].includes(tno)) continue;
        let years = r.years, vals = x.v;
        if (SNAPSHOT_2025.has(tno)) { years = [2025]; vals = [x.v[col]]; }
        if (vals.length !== years.length) { problems.push(`${tno}:${code} số cột lệch`); continue; }
        rows.push([iid, code, sid, x.printed, years.join(';'), vals.join(';')].join(','));
      }
    }
  }

  // Chuỗi cả nước nhiều năm: biểu 333 (trang PDF 850) và 340 (trang PDF 900).
  const L850 = await mlines(850), L900 = await mlines(900);
  const pick = (L, rx) => { const l = L.find(l => rx.test(l)); return l ? nums(l) : null; };
  const SCHOOL = [2020, 2022, 2023, 2024, 2025];  // năm học N-(N+1), thời điểm 30/9/N
  const NAT = [
    ['so_giao_vien_pt_nghin', 'NGTK2025_B333', 849, SCHOOL, pick(L850, /^\(Thous\. persons\)/)],
    ['so_hoc_sinh_pt_nghin', 'NGTK2025_B333', 849, SCHOOL, pick(L850, /^Number of pupils/)],
    ['so_giuong_benh_nghin', 'NGTK2025_B340', 899, [2019, 2020, 2021, 2022, 2023], pick(L900, /^Number of patient beds/)],
    ['giuong_benh_tren_1van_dan', 'NGTK2025_B340', 899, [2019, 2020, 2021, 2022, 2023],
      pick(L900, /^Patient bed per 10,000 inhabitants \| \(Bed\)/)],
    ['so_bac_si_nghin', 'NGTK2025_B340', 899, [2019, 2020, 2021, 2022], pick(L900, /^Number of doctors/)],
    ['bac_si_tren_1van_dan', 'NGTK2025_B340', 899, [2019, 2020, 2021, 2022],
      pick(L900, /^Doctor per 10,000 inhabitants \(Person\)/)]];
  for (const [iid, sid, pg, years, v] of NAT) {
    if (!v || v.length !== years.length) { problems.push(`${iid} lỗi`); continue; }
    rows.push([iid, 'VN', sid, pg, years.join(';'), v.join(';')].join(','));
  }

  // Giữ đúng thứ tự dòng của CSV đã commit: KXD đứng sau DBSCL của từng chỉ tiêu (đã đúng
  // vì REG liệt kê KXD cuối cùng).
  const csv = 'indicator_id,region_code,source_id,page,years,values\n' + rows.join('\n') + '\n';
  const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(csv)))]
    .map(b => b.toString(16).padStart(2, '0')).join('');
  console.log(csv);
  console.log('Vấn đề:', problems.length ? problems : 'không có');
  console.log('SHA-256:', hash);
  try { copy(csv); } catch (e) { /* copy() chỉ có trong DevTools console */ }
})();
