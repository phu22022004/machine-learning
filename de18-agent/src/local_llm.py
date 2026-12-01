"""
Chạy LLM NGAY TRONG notebook (Google Colab, GPU T4 16GB) — không cần server riêng.

Hai backend, cùng giao diện chat()/chat_batch() như src/llm_client.py:

  HFClient   : Hugging Face `transformers` + lượng tử hoá 4-bit bằng `bitsandbytes`.
               Mặc định, vì cài đặt đơn giản và chạy ổn định trên T4.
  VLLMClient : `vllm` (bản AWQ 4-bit). Nhanh hơn nhiều nhờ continuous batching và
               prefix caching, nhưng cài lâu và tuỳ phiên bản có thể không hỗ trợ T4.
               Dùng nếu cài được; lỗi thì quay về HFClient.

Lượng tử hoá 4-bit (4-bit quantization) là gì? Mỗi trọng số của model bình thường lưu
bằng 16 bit; lượng tử hoá nén còn 4 bit -> model 7B từ ~15GB xuống ~5GB, vừa GPU T4,
đổi lại chất lượng giảm nhẹ.

Đổi model chỉ cần sửa MỘT biến: MODEL_SIZE = "7B" hoặc "3B" (xem make_llm()).
"""

from __future__ import annotations

import time

from .llm_client import ChatResult, LLMRequest

# Tên model trên Hugging Face Hub cho từng cỡ. "awq" là bản đã lượng tử hoá sẵn cho vLLM.
MODEL_PRESETS = {
    "7B": {"hf": "Qwen/Qwen2.5-7B-Instruct", "awq": "Qwen/Qwen2.5-7B-Instruct-AWQ"},
    "3B": {"hf": "Qwen/Qwen2.5-3B-Instruct", "awq": "Qwen/Qwen2.5-3B-Instruct-AWQ"},
}


def _cut_at_stop(text: str, stop: list[str] | None) -> str:
    """Cắt văn bản tại chuỗi dừng đầu tiên (ví dụ 'Observation:'), giống API OpenAI."""
    if not stop:
        return text
    cut = len(text)
    for s in stop:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


class HFClient:
    """transformers + bitsandbytes 4-bit. Sinh theo batch có left-padding."""

    def __init__(self, model_name: str, max_new_tokens: int = 384,
                 max_batch: int = 24, max_batch_tokens: int = 40_000, load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.max_batch = max_batch                  # tối đa bao nhiêu chuỗi sinh cùng lúc
        self.max_batch_tokens = max_batch_tokens    # chặn tràn VRAM: batch × độ dài ≤ ngưỡng này

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"   # model sinh tiếp ở bên phải -> phải đệm (pad) bên trái
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        quant = None
        if load_in_4bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",            # kiểu 4-bit NF4, chuẩn cho LLM
                bnb_4bit_compute_dtype=torch.float16,  # T4 không hỗ trợ bfloat16 nhanh -> dùng fp16
                bnb_4bit_use_double_quant=True,
            )
        kw = dict(quantization_config=quant, device_map="auto" if torch.cuda.is_available() else None)
        try:   # transformers >= 4.56 dùng `dtype`, bản cũ dùng `torch_dtype`
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, **kw)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, **kw)
        self.model.eval()

    # ---- giao diện chung -------------------------------------------------
    def chat(self, messages, temperature: float = 0.0, stop=None) -> ChatResult:
        return self.chat_batch([LLMRequest(messages, temperature, stop)])[0][0]

    def chat_batch(self, requests: list[LLMRequest]) -> list[list[ChatResult]]:
        # 1) Trải phẳng: request xin n mẫu -> n chuỗi riêng (cùng prompt).
        flat = []  # (chỉ số request, prompt text, temperature, stop, max_tokens)
        for i, r in enumerate(requests):
            prompt = self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True)
            for _ in range(r.n):
                flat.append((i, prompt, r.temperature, r.stop, r.max_tokens or self.max_new_tokens))

        results: list[ChatResult | None] = [None] * len(flat)
        # 2) Gom nhóm theo (temperature, stop, max_tokens) vì generate() chỉ nhận 1 cấu hình mỗi lần.
        groups: dict[tuple, list[int]] = {}
        for j, (_, _, temp, stop, mt) in enumerate(flat):
            groups.setdefault((round(temp, 3), tuple(stop or []), mt), []).append(j)

        for (temp, stop, mt), idxs in groups.items():
            # Sắp theo độ dài prompt để các chuỗi trong 1 batch dài gần bằng nhau (ít token đệm).
            idxs.sort(key=lambda j: len(flat[j][1]))
            start = 0
            while start < len(idxs):
                # Chọn cỡ batch sao cho batch × (độ dài prompt dài nhất + max_new) ≤ max_batch_tokens.
                end = start
                while end < len(idxs) and end - start < self.max_batch:
                    longest = len(self.tok(flat[idxs[end]][1]).input_ids) + mt
                    if (end - start + 1) * longest > self.max_batch_tokens and end > start:
                        break
                    end += 1
                chunk = idxs[start:end]
                outs = self._generate([flat[j][1] for j in chunk], temp, list(stop), mt)
                for j, res in zip(chunk, outs):
                    results[j] = res
                start = end

        grouped: list[list[ChatResult]] = [[] for _ in requests]
        for j, (i, *_rest) in enumerate(flat):
            grouped[i].append(results[j])
        return grouped

    # ---- sinh văn bản cho 1 batch -----------------------------------------
    def _generate(self, prompts: list[str], temperature: float, stop: list[str], max_new: int) -> list[ChatResult]:
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        gen_kwargs = dict(
            max_new_tokens=max_new,
            pad_token_id=self.tok.pad_token_id,
            tokenizer=self.tok,                 # cần cho stop_strings
            stop_strings=stop or None,          # dừng sớm khi gặp "Observation:"
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kwargs)

        prompt_len = enc.input_ids.shape[1]
        results = []
        for row in range(len(prompts)):
            n_prompt = int(enc.attention_mask[row].sum())          # token thật (không tính đệm)
            new_ids = out[row, prompt_len:]
            # token sinh ra thật: bỏ phần pad/eos ở cuối
            valid = [t for t in new_ids.tolist() if t not in (self.tok.pad_token_id, self.tok.eos_token_id)]
            text = _cut_at_stop(self.tok.decode(valid, skip_special_tokens=True), stop)
            results.append(ChatResult(text=text, prompt_tokens=n_prompt, completion_tokens=len(valid),
                                      total_tokens=n_prompt + len(valid)))
        return results


class VLLMClient:
    """vLLM chạy trong tiến trình notebook (offline inference), model AWQ 4-bit."""

    def __init__(self, model_name: str, max_new_tokens: int = 384, max_model_len: int = 8192,
                 gpu_memory_utilization: float = 0.85):
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.max_new_tokens = max_new_tokens
        self.llm = LLM(
            model=model_name,
            quantization="awq" if "AWQ" in model_name else None,
            dtype="half",                     # T4 không có bfloat16
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,       # các prompt chung system prompt -> tái dùng KV cache
        )
        self.tok = self.llm.get_tokenizer()

    def chat(self, messages, temperature: float = 0.0, stop=None) -> ChatResult:
        return self.chat_batch([LLMRequest(messages, temperature, stop)])[0][0]

    def chat_batch(self, requests: list[LLMRequest]) -> list[list[ChatResult]]:
        prompts, params = [], []
        for r in requests:
            prompts.append(self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True))
            params.append(self.SamplingParams(
                n=r.n, temperature=r.temperature, top_p=0.95 if r.temperature > 0 else 1.0,
                max_tokens=r.max_tokens or self.max_new_tokens, stop=r.stop,
            ))
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        grouped = []
        for o in outs:
            n_prompt = len(o.prompt_token_ids)
            grouped.append([
                ChatResult(text=c.text, prompt_tokens=n_prompt, completion_tokens=len(c.token_ids),
                           total_tokens=n_prompt + len(c.token_ids))
                for c in o.outputs
            ])
        return grouped


def make_llm(backend: str = "hf", model_size: str = "7B", **kwargs):
    """Tạo client theo backend ("hf" hoặc "vllm") và cỡ model ("7B" hoặc "3B")."""
    preset = MODEL_PRESETS[model_size]
    t0 = time.time()
    if backend == "vllm":
        client = VLLMClient(preset["awq"], **kwargs)
    elif backend == "hf":
        client = HFClient(preset["hf"], **kwargs)
    else:
        raise ValueError("backend phải là 'hf' hoặc 'vllm'")
    print(f"Đã nạp {backend}:{model_size} sau {time.time() - t0:.0f}s")
    return client
