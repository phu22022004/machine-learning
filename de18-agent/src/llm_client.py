"""
Client gọi LLM. Có hai lớp:
  - LLMClient: gọi server OpenAI-compatible thật (vLLM/Ollama).
  - FakeLLMClient: trả lời được lập trình sẵn theo thứ tự, dùng để test
    vòng lặp ReAct/sampling/MCTS KHÔNG CẦN model thật đang chạy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import LLMConfig, DEFAULT_CONFIG


@dataclass
class ChatResult:
    text: str
    total_tokens: int = 0


class LLMClient:
    """Gọi một server OpenAI-compatible thật (vLLM, Ollama, ...)."""

    def __init__(self, config: LLMConfig = DEFAULT_CONFIG):
        self.config = config
        self._client = None  # khởi tạo lười (lazy), để FakeLLMClient không cần cài gói `openai`

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI  # import trong hàm: tránh lỗi nếu chưa cài package
            self._client = OpenAI(base_url=self.config.base_url, api_key=self.config.api_key)
        return self._client

    def chat(self, messages: list[dict], temperature: float = 0.0, stop: list[str] | None = None) -> ChatResult:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.config.max_tokens,
            stop=stop,
            timeout=self.config.timeout_s,
        )
        text = resp.choices[0].message.content or ""
        total = getattr(resp.usage, "total_tokens", 0) if resp.usage else 0
        return ChatResult(text=text, total_tokens=total)


@dataclass
class FakeLLMClient:
    """Trả lời theo kịch bản cố định — dùng cho test offline, không cần model thật.

    `script` là danh sách chuỗi trả lời, mỗi lần gọi `chat()` trả về phần tử tiếp
    theo. Hết kịch bản thì lặp lại phần tử cuối.
    """
    script: list[str] = field(default_factory=list)
    _i: int = 0

    def chat(self, messages: list[dict], temperature: float = 0.0, stop: list[str] | None = None) -> ChatResult:
        if not self.script:
            return ChatResult(text="Final Answer: 0 | Sources: NONE", total_tokens=10)
        text = self.script[min(self._i, len(self.script) - 1)]
        self._i += 1
        return ChatResult(text=text, total_tokens=len(text.split()))
