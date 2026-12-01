"""Cấu hình endpoint LLM. Sửa BASE_URL/MODEL khi đã có vLLM hoặc Ollama chạy thật."""

from dataclasses import dataclass


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:8000/v1"   # vLLM mặc định; Ollama thường là :11434/v1
    model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"   # đổi sang "qwen2.5:7b" nếu dùng Ollama
    api_key: str = "EMPTY"                          # vLLM/Ollama không cần key thật
    max_tokens: int = 512
    timeout_s: int = 60


DEFAULT_CONFIG = LLMConfig()
