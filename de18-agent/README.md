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

## Chạy với model thật (sau khi có vLLM/Ollama)

1. Bật server OpenAI-compatible, ví dụ:
   `vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --port 8000`
   hoặc `ollama run qwen2.5:7b`
2. Sửa `src/config.py` cho đúng `base_url` và `model`.
3. Chạy `python -m src.react_agent --db data/sample.db --question "..."`.

## Ghi chú quan trọng — đọc trước khi dùng cho báo cáo thật

- **`data/seed_sample_data.py` chỉ tạo dữ liệu BỊA để test code chạy được.** Số liệu thật phải lấy từ Niên giám Thống kê (GSO/Cục Thống kê) — việc này do TV2 phụ trách, chưa làm trong phiên này.
- **Sandbox trong `sandbox.py` chạy bằng subprocess, KHÔNG phải Docker**, vì môi trường code này không có Docker daemon chạy được. Nó áp dụng: giới hạn RAM/CPU qua `resource`, timeout, kiểm tra AST để chặn các import nguy hiểm (`socket`, `requests`, `urllib`, `os.system`, `subprocess`...). Đây là sandbox "best-effort", **không cô lập mạnh như Docker `--network none`** — nếu máy nhóm có Docker chạy được, nên đổi sang dùng Docker (code mẫu Docker có trong tài liệu kế hoạch, mục 6.4a).
- **Chưa kết nối với LLM thật** trong phiên này — mọi test dùng `FakeLLMClient` (trả lời giả, cố định) để kiểm tra luồng code chạy đúng, không phải chất lượng suy luận thật.
