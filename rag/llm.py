"""LLM local via Transformers, avec comptage des tokens et de la latence."""
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
# Prix pour estimer un équivalent API (USD par million de tokens). En local : 0.
PRICE_IN = float(os.getenv("PRICE_IN_PER_M", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_M", "0"))


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    llm_seconds: float = 0.0
    tool_calls: list = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return round(self.tokens_in * PRICE_IN / 1e6 + self.tokens_out * PRICE_OUT / 1e6, 6)


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float16
                                                 if device == "mps" else torch.float32)
    return tok, model.to(device).eval(), device


def chat(messages: list[dict], usage: Usage, tools: list | None = None,
         max_new_tokens: int = 400) -> tuple[str, str]:
    """Renvoie (texte généré, stop_reason)."""
    import torch
    tok, model, device = _load()
    prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                     tokenize=False)
    ids = tok(prompt, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = out[0, ids["input_ids"].shape[1]:]
    usage.llm_seconds += time.perf_counter() - t0
    usage.llm_calls += 1
    usage.tokens_in += int(ids["input_ids"].shape[1])
    usage.tokens_out += int(new.shape[0])
    stop = "max_tokens" if new.shape[0] >= max_new_tokens else "end_turn"
    return tok.decode(new, skip_special_tokens=True).strip(), stop
