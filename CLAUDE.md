# Bối cảnh cho Claude — Đề tài 18 (môn ML, TS. Phạm Văn Khánh)

Đọc file này trước khi làm bất cứ việc gì trong repo. Đây là bài tập lớn môn Học máy,
nhóm 3 người (chủ repo: Loki, GitHub: phu22022004), **hạn báo cáo: 3/12/2026**.

## Đề bài tóm tắt

Tác tử LLM dùng công cụ, lập kế hoạch và tìm kiếm:
- **A.** ReAct + 3 tool (sandbox Python, truy vấn SQL, tra tài liệu), self-consistency,
  best-of-n + verifier, MCTS/UCT, khung đánh giá.
- **B.** 5 bài chứng minh lý thuyết (POMDP belief update, cận Hoeffding cho bỏ phiếu đa số,
  best-of-n với TPR/FPR, UCT O(ln N), bỏ phiếu tuần tự).
- **C.** Bài tập tính toán (C.1, C.2 tính số; C.3 chạy tay MCTS; C.4 phân loại lỗi).
- **D.** Ứng dụng: tác tử phân tích số liệu thống kê kinh tế – xã hội Việt Nam,
  ≥400 câu hỏi có đáp số kiểm chứng được, sandbox không mạng, trích nguồn.

**Tài liệu kế hoạch đầy đủ** (lý thuyết, chứng minh, lời giải C.1/C.2, kiến trúc, kế hoạch
theo giờ cho hạn 3/12): https://claude.ai/artifact/8e1W1VYyeHUaZwGxfPvwZL — đọc mục 2
(kế hoạch rút gọn) và mục 3-7 (tri thức nền, chứng minh, tài liệu tham khảo) trước khi code
thêm, để không làm trùng hoặc lệch hướng.

## GPU của nhóm — RÀNG BUỘC QUAN TRỌNG

Máy chạy thật có **GPU NVIDIA GeForce GTX 1650, chỉ 4096 MiB (4GB) VRAM**. Model 7B mà
tài liệu kế hoạch gốc đề xuất (kể cả bản AWQ 4-bit, cần ~5GB) **không chạy được trên máy
này**. Đã đổi mặc định sang **Ollama + Qwen2.5-3B-Instruct** (xem `de18-agent/src/config.py`).
Nếu cần model 7B để so sánh chất lượng, chạy trên Google Colab (có GPU T4, 16GB).

## Trạng thái code hiện tại (đã xong, đã test — xem lịch sử commit để biết chi tiết)

Toàn bộ code nằm trong `de18-agent/`. Đã làm và đã có test (35 test, chạy qua
`FakeLLMClient`, không cần model thật):

- `src/sandbox.py` — tool `python_exec`: sandbox bằng subprocess (KHÔNG phải Docker, vì môi
  trường code không có Docker daemon chạy được), chặn mạng/lệnh hệ thống qua AST + runtime,
  giới hạn RAM/CPU/timeout.
- `src/sql_tool.py` — tool `sql_query`: chỉ cho SELECT trên SQLite, mở ở chế độ chỉ-đọc.
- `src/doc_search.py` — tool `doc_search`: tìm chỉ tiêu theo từ khoá, bỏ dấu tiếng Việt.
- `src/react_agent.py` — vòng lặp ReAct (Thought/Action/Observation), log trace, mã lỗi
  E3 (sai định dạng), E4 (chạm giới hạn bước), E8 (vi phạm an toàn, sandbox chặn).
- `src/sampling.py` — self-consistency (bỏ phiếu đa số) và best-of-n + verifier luật.
- `src/mcts.py` — MCTS/UCT tối thiểu (c=√2, k=2 nhánh, sâu 3).
- `src/eval_harness.py` — chạy 1 phương pháp trên bộ câu hỏi, ghi trace, tổng hợp
  accuracy/citation accuracy/tool call/token/latency/vi phạm an toàn, in bảng Markdown.
- `scripts/gen_questions.py` — sinh câu hỏi từ 5 template (tra số liệu, tăng trưởng,
  tỷ trọng vùng, CAGR, xếp hạng), đáp số tính bằng code từ CSDL, không viết tay.
- `data/schema.sql`, `data/seed_sample_data.py` — schema CSDL (long format) + **dữ liệu
  MẪU bịa ra** chỉ để test pipeline, KHÔNG PHẢI số liệu GSO thật.
- **D.1 xong (1/12/2026):** `data/real/ngtk2025_vung.csv` + `data/build_real_db.py` -> `data/real.db`.
  Số liệu THẬT từ Niên giám Thống kê 2025 (Cục Thống kê), 30 chỉ tiêu × 5 lĩnh vực, cả nước +
  6 vùng MỚI (Phụ lục 34 tỉnh: DBSH, TDMNPB, BTB, DHNTB_TN, DNB, DBSCL), 750 quan sát, đã kiểm
  tra tổng vùng = cả nước. Cách trích lại: `scripts/extract_ngtk_browser.js`. Chi tiết ở README.
- **D.2 (phần code) xong:** `gen_questions.py` sinh 400 câu trên `data/real.db`, template theo
  `indicators.kind`. Còn lại: duyệt tay ~30 câu.

Đọc `de18-agent/README.md` để biết cách chạy thử (có FakeLLMClient, không cần model) và
cách chạy với Ollama thật.

## Việc còn thiếu — làm theo đúng thứ tự này

1. ~~**D.1 — Dữ liệu thật**~~ — XONG, xem mục trạng thái ở trên.
2. **D.2 — 400 câu hỏi thật:** `python data/build_real_db.py` rồi `python -m scripts.gen_questions
   --db data/real.db --out eval/questions.jsonl --limit 400` (đã chạy được), còn duyệt tay ~30 câu.
3. **Code A + D cho Colab — XONG (1/12/2026, nhánh `a-d-colab-notebook`):**
   `notebooks/de18_A_D_colab.ipynb` (sinh từ `notebooks/build_notebook.py`) chạy toàn bộ A.1-A.4,
   D.3-D.5 và xuất 50 trace cho C.4. Model: Qwen2.5-7B-Instruct 4-bit (`MODEL_SIZE` đổi sang "3B" một dòng).
   Code: `src/engine.py` (batch generator), `src/experiments.py`, `src/taxonomy.py`, `src/local_llm.py`.
4. **Chạy notebook trên Colab** với `QUICK_TEST=False`, lấy `results/7B_hf/` cho báo cáo (bảng cùng
   ngân sách, đồ thị, latency, red-team). Chưa có kết quả với model thật.
5. **C.3:** cần cái cây MCTS giảng viên cung cấp đề mới giải được — hỏi người có đề.
6. **Báo cáo + slide:** ghép phần lý thuyết (B, C) từ tài liệu kế hoạch với kết quả thực
   nghiệm D.

## Quy tắc khi code tiếp trong repo này

- Không viết tay đáp số câu hỏi — luôn tính bằng code từ CSDL.
- Không sửa `sandbox.py` để cho phép mạng — tool `python_exec` phải luôn chạy cô lập.
- Chạy `python -m pytest de18-agent/tests/ -v` trước khi commit, đảm bảo không phá test cũ.
- Sửa notebook qua `notebooks/build_notebook.py` rồi sinh lại, không sửa tay `.ipynb`.
- `data/sample.db`, `data/real.db`, `eval/questions.jsonl`, `data/traces/` là file sinh ra, đã có trong
  `.gitignore` — không commit các file này (nhất là khi đã có dữ liệu thật, để tránh nhầm
  dữ liệu mẫu với dữ liệu thật, và tránh file CSDL lớn trong git).
