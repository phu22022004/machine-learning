"""Cấu hình endpoint LLM. Sửa BASE_URL/MODEL khi đã có vLLM hoặc Ollama chạy thật.

GPU của nhóm (kiểm tra 1/12/2026): NVIDIA GeForce GTX 1650, 4096 MiB VRAM.
4GB VRAM KHÔNG đủ cho Qwen2.5-7B (kể cả bản AWQ 4-bit cần ~5GB).
=> Mặc định dùng Ollama + Qwen2.5-3B-Instruct (bản quantize q4, ~2-2.5GB VRAM),
   nhẹ hơn nhiều so với đề xuất ban đầu trong tài liệu kế hoạch (7B).
   Nếu cần chạy 7B cho thí nghiệm so sánh, dùng Google Colab (GPU T4, 16GB).
"""

from dataclasses import dataclass


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434/v1"   # Ollama mặc định; vLLM thường là :8000/v1
    model: str = "qwen2.5:3b"                        # đủ nhẹ cho GTX 1650 4GB; đổi "qwen2.5:7b" nếu chạy trên Colab
    api_key: str = "EMPTY"                          # vLLM/Ollama không cần key thật
    max_tokens: int = 512
    timeout_s: int = 60


DEFAULT_CONFIG = LLMConfig()
