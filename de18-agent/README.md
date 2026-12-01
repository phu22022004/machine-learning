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
    schema.sql          # Schema CSDL: observations, indicators, sources, region_map
    seed_sample_data.py   # Dữ liệu MẪU (bịa, không phải số liệu GSO thật) để test pipeline
  scripts/
    gen_questions.py      # Sinh bộ câu hỏi từ template (D.2)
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

### Cách 2 — vLLM trên Google Colab (dùng khi cần model 7B để so sánh chất lượng)

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --port 8000
```

Sửa `src/config.py`: `base_url="http://localhost:8000/v1"`, `model="Qwen/Qwen2.5-7B-Instruct-AWQ"`
(hoặc dùng ngrok/cloudflared để gọi từ máy cá nhân vào Colab nếu cần). Vì MCTS và best-of-n
với n lớn gọi LLM rất nhiều lần, nên chạy các thí nghiệm nặng (D.3) trên Colab, chạy ReAct đơn
giản (A.1) trên máy GTX 1650 cũng được.

## Ghi chú quan trọng — đọc trước khi dùng cho báo cáo thật

- **`data/seed_sample_data.py` chỉ tạo dữ liệu BỊA để test code chạy được.** Số liệu thật phải lấy từ Niên giám Thống kê (GSO/Cục Thống kê) — việc này do TV2 phụ trách, chưa làm trong phiên này.
- **Sandbox trong `sandbox.py` chạy bằng subprocess, KHÔNG phải Docker**, vì môi trường code này không có Docker daemon chạy được. Nó áp dụng: giới hạn RAM/CPU qua `resource`, timeout, kiểm tra AST để chặn các import nguy hiểm (`socket`, `requests`, `urllib`, `os.system`, `subprocess`...). Đây là sandbox "best-effort", **không cô lập mạnh như Docker `--network none`** — nếu máy nhóm có Docker chạy được, nên đổi sang dùng Docker (code mẫu Docker có trong tài liệu kế hoạch, mục 6.4a).
- **Chưa kết nối với LLM thật** trong phiên này — mọi test dùng `FakeLLMClient` (trả lời giả, cố định) để kiểm tra luồng code chạy đúng, không phải chất lượng suy luận thật.
