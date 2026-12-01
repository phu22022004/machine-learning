"""
Bộ điều phối batch (driver) cho mọi phương pháp: ReAct, self-consistency, best-of-n, MCTS.

Ý tưởng (trực giác trước):
  Mỗi lời giải (một "tác tử" đang chạy trên một câu hỏi) được viết dưới dạng một
  *generator* Python. Mỗi khi cần hỏi LLM, generator `yield` ra một LLMRequest và
  TẠM DỪNG. Driver gom request của TẤT CẢ generator đang chạy, gửi LLM một lần
  (một batch), rồi trả kết quả về cho từng generator để chúng chạy tiếp (gọi tool,
  thêm Observation...) cho đến lần hỏi LLM sau.

  Giống Node.js: generator ≈ async function, `yield` ≈ `await`, driver ≈ event loop
  dùng Promise.all để gửi nhiều request cùng lúc.

Nhờ vậy 400 câu hỏi ReAct chạy song song trên GPU thay vì lần lượt từng câu.

Ví dụ:
    def gen():
        res = yield LLMRequest(messages=[...])     # nhận list[ChatResult] (n phần tử)
        return res[0].text
    run_all([gen(), gen()], llm)  ->  ["...", "..."]
"""

from __future__ import annotations

import time
from typing import Any, Callable, Generator, Iterable

from .llm_client import ChatResult, LLMRequest

AgentGen = Generator[LLMRequest, list[ChatResult], Any]


def run_all(
    gens: Iterable[AgentGen],
    llm,
    max_concurrent: int = 64,
    on_done: Callable[[int, Any], None] | None = None,
    progress: bool = True,
) -> list[Any]:
    """Chạy tất cả generator đến khi xong, gom lời gọi LLM thành batch.

    max_concurrent: số generator chạy đồng thời tối đa (giới hạn VRAM / bộ nhớ).
    on_done(i, kết_quả): gọi ngay khi generator thứ i xong — dùng để ghi checkpoint.
    """
    gens = list(gens)
    results: list[Any] = [None] * len(gens)
    pending: dict[int, LLMRequest] = {}   # generator i đang chờ request này
    next_idx = 0
    n_done = 0
    t0 = time.time()

    def _start(i: int):
        """Chạy generator i tới lần yield đầu tiên."""
        nonlocal n_done
        try:
            pending[i] = next(gens[i])
        except StopIteration as stop:
            results[i] = stop.value
            n_done += 1
            if on_done:
                on_done(i, stop.value)

    while next_idx < len(gens) and len(pending) < max_concurrent:
        _start(next_idx)
        next_idx += 1

    while pending:
        ids = list(pending.keys())
        outs = llm.chat_batch([pending[i] for i in ids])   # MỘT lần gọi GPU cho cả batch
        for i, out in zip(ids, outs):
            try:
                pending[i] = gens[i].send(out)               # generator chạy tiếp tới yield sau
            except StopIteration as stop:
                del pending[i]
                results[i] = stop.value
                n_done += 1
                if on_done:
                    on_done(i, stop.value)
        # nạp thêm generator mới vào chỗ trống
        while next_idx < len(gens) and len(pending) < max_concurrent:
            _start(next_idx)
            next_idx += 1
        if progress:
            print(f"\r  xong {n_done}/{len(gens)} | đang chạy {len(pending)} | {time.time() - t0:.0f}s",
                  end="", flush=True)
    if progress:
        print()
    return results


def run_one(gen: AgentGen, llm) -> Any:
    """Chạy một generator duy nhất (không batch) — dùng cho test và đo latency tuần tự."""
    return run_all([gen], llm, max_concurrent=1, progress=False)[0]
