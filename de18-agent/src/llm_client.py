"""
Client gọi LLM. Mọi client đều có cùng "giao diện" (interface) gồm 2 hàm:

  chat(messages, temperature, stop)                -> ChatResult      (1 lời gọi)
  chat_batch(requests)                             -> list[list[ChatResult]]
      requests: danh sách LLMRequest; mỗi request có thể xin n mẫu (n > 1).

Vì sao cần chat_batch? Trên GPU, sinh 64 câu trả lời cùng lúc (batch) nhanh hơn
rất nhiều so với sinh lần lượt 64 câu (GPU tính song song). Toàn bộ ReAct / SC /
best-of-n / MCTS trong repo đều đi qua `src/engine.py`, nơi gom các lời gọi của
nhiều câu hỏi lại thành một batch.

Các lớp client:
  - LLMClient      : gọi server OpenAI-compatible thật (Ollama/vLLM server). Dùng trên máy nhà.
  - FakeLLMClient  : trả lời theo kịch bản cố định — test offline, không cần model.
  - VLLMClient, HFClient (trong src/local_llm.py): chạy model NGAY TRONG notebook Colab.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .config import LLMConfig, DEFAULT_CONFIG


@dataclass
class ChatResult:
    text: str
    total_tokens: int = 0          # = prompt_tokens + completion_tokens (chi phí token của 1 lời gọi)
    prompt_tokens: int = 0         # số token đầu vào (lịch sử hội thoại) model phải đọc
    completion_tokens: int = 0     # số token model sinh ra


@dataclass
class LLMRequest:
    """Một yêu cầu gửi LLM. n > 1 nghĩa là xin n mẫu độc lập từ CÙNG một prompt
    (dùng cho bước mở rộng của MCTS: sinh k bước con một lúc)."""
    messages: list[dict]
    temperature: float = 0.0
    stop: list[str] | None = None
    n: int = 1
    max_tokens: int | None = None


class _BatchByLoop:
    """Cài đặt mặc định của chat_batch: gọi chat() lần lượt. Client nào có batch thật
    (vLLM, transformers) sẽ ghi đè hàm này."""

    def chat_batch(self, requests: list[LLMRequest]) -> list[list[ChatResult]]:
        return [[self.chat(r.messages, temperature=r.temperature, stop=r.stop) for _ in range(r.n)]
                for r in requests]


class LLMClient(_BatchByLoop):
    """Gọi một server OpenAI-compatible thật (vLLM, Ollama, ...)."""

    def __init__(self, config: LLMConfig = DEFAULT_CONFIG, max_parallel: int = 4):
        self.config = config
        self.max_parallel = max_parallel  # số request gửi song song tới server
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
        u = resp.usage
        return ChatResult(
            text=text,
            total_tokens=getattr(u, "total_tokens", 0) if u else 0,
            prompt_tokens=getattr(u, "prompt_tokens", 0) if u else 0,
            completion_tokens=getattr(u, "completion_tokens", 0) if u else 0,
        )

    def chat_batch(self, requests: list[LLMRequest]) -> list[list[ChatResult]]:
        # Server (Ollama/vLLM) tự gom batch nếu ta gửi nhiều request song song bằng thread.
        flat = [(i, r) for i, r in enumerate(requests) for _ in range(r.n)]
        with ThreadPoolExecutor(self.max_parallel) as pool:
            outs = list(pool.map(lambda ir: self.chat(ir[1].messages, ir[1].temperature, ir[1].stop), flat))
        grouped: list[list[ChatResult]] = [[] for _ in requests]
        for (i, _), res in zip(flat, outs):
            grouped[i].append(res)
        return grouped


@dataclass
class FakeLLMClient(_BatchByLoop):
    """Trả lời theo kịch bản cố định — dùng cho test offline, không cần model thật.

    `script` là danh sách chuỗi trả lời, mỗi lần gọi `chat()` trả về phần tử tiếp
    theo. Hết kịch bản thì lặp lại phần tử cuối.
    """
    script: list[str] = field(default_factory=list)
    _i: int = 0

    def chat(self, messages: list[dict], temperature: float = 0.0, stop: list[str] | None = None) -> ChatResult:
        if not self.script:
            text = "Final Answer: 0 | Sources: NONE"
        else:
            text = self.script[min(self._i, len(self.script) - 1)]
            self._i += 1
        # "Token" giả: đếm từ, đủ để test phần cộng dồn chi phí.
        prompt = sum(len(m["content"].split()) for m in messages)
        comp = len(text.split())
        return ChatResult(text=text, total_tokens=prompt + comp, prompt_tokens=prompt, completion_tokens=comp)
