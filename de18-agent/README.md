# Đề tài 18 — Tác tử LLM: lập kế hoạch và tìm kiếm

Code cho đề tài bài tập lớn môn ML (TS. Phạm Văn Khánh). Kế hoạch và tri thức nền đầy đủ nằm ở tài liệu nhóm:
https://claude.ai/artifact/8e1W1VYyeHUaZwGxfPvwZL (mục 2 là kế hoạch rút gọn cho hạn báo cáo 3/12/2026).

## Cấu trúc

```
de18-agent/
  src/
    sandbox.py        # Tool python_exec — chạy code Python trong sandbox không mạng (A.1)
    sql_tool.py        # Tool sql_query — chỉ cho phép SELECT trên SQLite (A.1)
    doc_search.py       # Tool doc_search — tìm theo từ khoá trên bảng indicators/sources (A.1)
    config.py          # Cấu hình endpoint LLM (vLLM/Ollama, OpenAI-compatible)
    react_agent.py       # Vòng lặp ReAct: Thought → Action → Observation (A.1)
    llm_client.py        # Client gọi LLM thật + FakeLLMClient để test offline
    sampling.py          # Self-consistency và best-of-n + verifier (A.2)
    mcts.py              # MCTS/UCT trên chuỗi suy luận (A.3)
    eval_harness.py       # Khung đánh giá: accuracy, tool call, token, latency, an toàn (A.4)
  data/
    schema.sql          # Schema CSDL: observations, indicators, sources, regions, region_map
    real/ngtk2025_vung.csv # Số liệu THẬT trích từ Niên giám Thống kê 2025 (cả nước + 6 vùng)
    build_real_db.py      # Kiểm tra + nạp CSV thật -> data/real.db (D.1)
    seed_sample_data.py   # Dữ liệu MẪU (bịa, không phải số liệu GSO thật) để test pipeline
  scripts/
    gen_questions.py      # Sinh bộ câu hỏi từ template (D.2)
    extract_ngtk_browser.js # Trích lại CSV thật từ PDF Niên giám (chạy trong console trình duyệt)
  tests/
    test_sandbox.py       # Kiểm tra sandbox chặn mạng, chặn lệnh nguy hiểm, có timeout
    test_react_smoke.py    # Chạy thử ReAct với FakeLLMClient (không cần model thật)
  requirements.txt
```

## Chạy thử (chưa cần model thật)

```bash
cd de18-agent
pip install -r requirements.txt
python data/seed_sample_data.py          # tạo data/sample.db với dữ liệu MẪU
python -m pytest tests/ -v               # chạy test, dùng FakeLLMClient
```

## Dữ liệu thật (D.1) và bộ 400 câu hỏi (D.2)

```bash
cd de18-agent
python data/build_real_db.py     # tạo data/real.db từ data/real/ngtk2025_vung.csv, kiểm tra tổng vùng = cả nước
python -m scripts.gen_questions --db data/real.db --out eval/questions.jsonl --limit 400
```

- **Nguồn:** Niên giám Thống kê quốc gia 2025, Cục Thống kê, xuất bản 7/2026
  ([trang ấn phẩm](https://www.nso.gov.vn/default/2026/07/nien-giam-thong-ke-2025/),
  [PDF](https://www.nso.gov.vn/wp-content/uploads/2026/07/NG-TOAN-QUOC-2025-1.pdf)).
- **Phạm vi:** 30 chỉ tiêu, 5 lĩnh vực (dân số 5, lao động 6, doanh nghiệp 5, giáo dục 6, y tế 8),
  cả nước + 6 vùng, 750 quan sát. Dân số/lao động: 2020-2025; doanh nghiệp: 2020-2024 hoặc 2025.
  Giáo dục và y tế cấp vùng chỉ có năm 2025 (Niên giám không có chuỗi vùng), nên thêm chuỗi
  cả nước nhiều năm từ biểu 333 (giáo viên, học sinh) và 340 (giường bệnh, bác sĩ).
- **6 vùng là vùng MỚI** theo Phụ lục 34 tỉnh của Niên giám 2025 (sau sắp xếp tỉnh 01/7/2025):
  `DBSH`, `TDMNPB`, `BTB` (Bắc Trung Bộ), `DHNTB_TN` (Duyên hải Nam Trung Bộ và Tây Nguyên),
  `DNB`, `DBSCL`. Cục Thống kê đã tính lại số các năm cũ theo địa giới mới, nên chuỗi so sánh
  được qua các năm. Mã `KXD` = dòng "Không xác định" (doanh nghiệp dầu khí... không phân bổ
  về vùng), chỉ có ở biểu 55, 56, 66, giữ lại để tổng vùng khớp cả nước, không dùng sinh câu hỏi.
- **Kiểm tra:** `build_real_db.py` từ chối nạp nếu tổng 6 vùng (+ KXD) lệch cả nước quá 0,2% ở
  bất kỳ chỉ tiêu cộng dồn nào. File CSV khớp từng byte với kết quả chạy lại
  `scripts/extract_ngtk_browser.js` (so SHA-256).
- **Câu hỏi:** template phụ thuộc loại chỉ tiêu (`indicators.kind`): tỷ trọng vùng chỉ hỏi với
  đại lượng cộng dồn; với tỷ lệ (%, ‰...) hỏi chênh lệch (điểm %) thay vì "% tăng trưởng", và
  không hỏi CAGR. Lấy mẫu 400 câu chia đều 3 mức khó, xoay vòng giữa các template (seed 42).
- **Kiểm chứng đáp số:** mỗi câu kèm 1 câu `sql` tính lại đáp số trực tiếp trên CSDL;
  `python -m scripts.gen_questions --db data/real.db --verify-only eval/questions.jsonl` chạy lại
  toàn bộ và báo lỗi nếu lệch, trùng câu, hoặc thiếu nguồn.

## Chạy với model thật

GPU nhóm hiện có: **NVIDIA GeForce GTX 1650, 4096 MiB VRAM** (kiểm tra 1/12/2026). 4GB VRAM
**không đủ** cho Qwen2.5-7B kể cả bản lượng tử hoá 4-bit (AWQ cần ~5GB) — đề xuất 7B trong tài
liệu kế hoạch chỉ dùng được khi chạy trên Google Colab (GPU T4, 16GB), không dùng được trên máy này.

### Cách 1 — Ollama trên máy có GPU 1650 (khuyên dùng, cài đơn giản nhất trên Windows)

1. Cài Ollama: https://ollama.com/download
2. Chạy: `ollama pull qwen2.5:3b` (bản quantize mặc định, ~2 GB, vừa VRAM 4GB)
3. Cấu hình mặc định trong `src/config.py` đã trỏ sẵn tới Ollama (`localhost:11434/v1`,
   model `qwen2.5:3b`) — không cần sửa gì nếu dùng đúng model này.
4. Chạy thử: `python -m src.react_agent --db data/sample.db --question "..."`

Nếu `qwen2.5:3b` vẫn chậm/đầy VRAM (còn ứng dụng khác dùng GPU), thử `qwen2.5:1.5b` nhỏ hơn
nữa, sửa `model` trong `src/config.py` tương ứng.

### Cách 2 — Google Colab (khuyên dùng cho thí nghiệm A và D): `notebooks/de18_A_D_colab.ipynb`

Mở notebook trên Colab (File → Open notebook → GitHub → `phu22022004/machine-learning`, nhánh
`a-d-colab-notebook`, hoặc `main` sau khi merge), chọn GPU T4, `Runtime → Run all`. Notebook tự
clone repo, dựng `data/real.db`, sinh 400 câu, nạp **Qwen2.5-7B-Instruct 4-bit** ngay trong notebook
(không cần server), rồi chạy lần lượt A.1 → A.4, D.3 → D.5 và xuất 50 trace cho C.4.

- Đổi model: sửa **một dòng** `MODEL_SIZE = "7B"` thành `"3B"` (nhanh hơn ~2 lần).
- Backend: `BACKEND = "hf"` (transformers + bitsandbytes, mặc định, ổn định trên T4) hoặc `"vllm"`
  (nhanh hơn nếu cài được). `"sim"` = LLM giả lập, chỉ để kiểm tra code khi không có GPU.
- `QUICK_TEST = True` chạy thử vài câu (~10 phút); đổi `False` để chạy đầy đủ cho báo cáo.
- `SAVE_TO_DRIVE = True` để lưu kết quả vào Google Drive: Colab ngắt giữa chừng thì chạy lại,
  notebook bỏ qua các câu đã xong.

Kết quả (trong `results/<MODEL_SIZE>_<BACKEND>/`): `react.jsonl`, `single.jsonl`, `samples.jsonl`
(dùng chung cho SC và best-of-n), `mcts.jsonl`, `bang_cung_ngan_sach.md` (bảng D.3),
`accuracy_vs_compute.png` (đường cong D.4), `latency.json`, `redteam.json` (an toàn),
`answers_with_evidence.jsonl` (D.5), `c4_traces_50.md` / `.jsonl` (C.4).

### Kiến trúc code thí nghiệm

| File | Vai trò |
|---|---|
| `src/engine.py` | Driver batch: mỗi lời giải là một generator `yield` ra yêu cầu gọi LLM; driver gom yêu cầu của mọi câu hỏi thành một batch GPU. |
| `src/react_agent.py` | A.1: `react_gen` (ReAct), `direct_gen` (lời nhắc đơn), giới hạn bước/thời gian, phát hiện lặp, bằng chứng (SQL, Python, nguồn) cho D.5. |
| `src/sampling.py` | A.2: verifier luật có điểm 0-1, bỏ phiếu đa số, best-of-n kiểu B.3 (chọn ngẫu nhiên trong lời giải được chấp nhận) và biến thể điểm cao nhất. |
| `src/mcts.py` | A.3: MCTS/UCT, LLM đề xuất k bước con, rollout + verifier làm hàm giá trị, dừng theo ngân sách token, ghi đáp án sau mỗi vòng. |
| `src/experiments.py` | A.4/D.3/D.4: chạy + checkpoint từng câu, đánh giá ở mọi mức ngân sách, bảng cùng ngân sách, đồ thị, độ trễ tuần tự, red-team, thẻ trả lời D.5. |
| `src/taxonomy.py` | Chọn 50 trace cho C.4 kèm nhãn lỗi gợi ý (bạn gán nhãn cuối cùng bằng tay). |
| `src/local_llm.py` | `HFClient` (transformers 4-bit) và `VLLMClient`, `make_llm(backend, model_size)`. |
| `src/answer_utils.py` | Đọc số trong câu trả lời (dấu phẩy thập phân, phân cách nghìn, bỏ số năm), chấm đúng/sai ≤ 0,1%. |

**So sánh cùng ngân sách token (D.3):** chi phí một câu = tổng token prompt + completion của mọi
lời gọi LLM. SC/BoN sinh sẵn `N_SAMPLES` mẫu; ở ngân sách B chỉ dùng các mẫu đầu có tổng token ≤ B.
MCTS ghi đáp án sau mỗi vòng; ở ngân sách B lấy đáp án vòng cuối còn trong ngân sách. Nhờ vậy một
lần chạy cho cả đường cong. Bảng D.3 so trên cùng tập câu của MCTS.

Notebook được sinh từ `notebooks/build_notebook.py`; sửa script đó rồi chạy lại thay vì sửa tay file `.ipynb`.

## Ghi chú quan trọng — đọc trước khi dùng cho báo cáo thật

- **`data/seed_sample_data.py` chỉ tạo dữ liệu BỊA để test code chạy được.** Số liệu thật dùng cho báo cáo nằm ở `data/real/` và `data/real.db` (xem mục "Dữ liệu thật" ở trên).
- **Sandbox trong `sandbox.py` chạy bằng subprocess, KHÔNG phải Docker**, vì môi trường code này không có Docker daemon chạy được. Nó áp dụng: giới hạn RAM/CPU qua `resource`, timeout, kiểm tra AST để chặn các import nguy hiểm (`socket`, `requests`, `urllib`, `os.system`, `subprocess`...). Đây là sandbox "best-effort", **không cô lập mạnh như Docker `--network none`** — nếu máy nhóm có Docker chạy được, nên đổi sang dùng Docker (code mẫu Docker có trong tài liệu kế hoạch, mục 6.4a).
- **Code thí nghiệm chưa được chạy với model thật** trong phiên viết code (môi trường không có GPU và không tải được model). Test dùng `FakeLLMClient` và `tests/sim_llm.py` (LLM giả lập) để kiểm tra luồng code, và `HFClient` đã được thử với một model Qwen2 tí hon khởi tạo ngẫu nhiên. Số liệu cho báo cáo phải lấy từ lần chạy notebook trên Colab.
