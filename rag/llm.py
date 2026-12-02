"""LLM locaux via Transformers, avec comptage des tokens et de la latence.

Deux rôles : le générateur de l'agent (LLM_MODEL) et le juge de l'évaluation
(JUDGE_MODEL, d'une autre famille pour limiter l'auto-préférence). Les révisions
Hugging Face sont figées pour que les résultats soient reproductibles.
"""
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "microsoft/Phi-4-mini-instruct")
# Prix pour estimer un équivalent API (USD par million de tokens). En local : 0.
PRICE_IN = float(os.getenv("PRICE_IN_PER_M", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUT_PER_M", "0"))
# Révisions exactes (commits Hugging Face) des modèles utilisés pour les résultats du README.
REVISIONS = {
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1": "1427fd652930e4ba29e8149678df786c240d8825",
}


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


@lru_cache(maxsize=3)
def _load(name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rev = REVISIONS.get(name)
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, dtype=torch.float16 if device == "mps" else torch.float32)
    return tok, model.to(device).eval(), device


def _stop_without_tool_call(start: int, tool_token: int, n: int = 3):
    """Critère d'arrêt : stoppe si les n premiers tokens n'ouvrent pas un appel d'outil."""
    import torch
    from transformers import StoppingCriteria

    class _Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            new = input_ids[0, start:].tolist()
            done = len(new) >= n and tool_token not in new[:n]
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool,
                              device=input_ids.device)
    return _Stop()


def chat(messages: list[dict], usage: Usage, tools: list | None = None,
         max_new_tokens: int = 400, model: str | None = None, prefill: str = "",
         tool_call_or_stop: bool = False) -> tuple[str, str]:
    """Décodage glouton (température 0). Renvoie (texte généré, stop_reason).

    prefill : début imposé de la réponse (ex. '{"evidence": "' pour forcer le JSON) ;
    il est renvoyé avec le texte généré.
    tool_call_or_stop : arrête la génération dès les premiers tokens s'ils n'ouvrent pas
    un appel d'outil (étapes de l'agent après la première : le modèle a fini de chercher).
    """
    import torch
    from transformers import StoppingCriteriaList
    tok, llm, device = _load(model or LLM_MODEL)
    prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                     tokenize=False) + prefill
    ids = tok(prompt, return_tensors="pt").to(device)
    n_in = int(ids["input_ids"].shape[1])
    extra = {}
    if tool_call_or_stop:
        extra["stopping_criteria"] = StoppingCriteriaList([_stop_without_tool_call(
            n_in, tok.convert_tokens_to_ids("<tool_call>"))])
    t0 = time.perf_counter()
    with torch.no_grad():
        out = llm.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id, **extra)
    new = out[0, n_in:]
    usage.llm_seconds += time.perf_counter() - t0
    usage.llm_calls += 1
    usage.tokens_in += n_in
    usage.tokens_out += int(new.shape[0])
    stop = "max_tokens" if new.shape[0] >= max_new_tokens else "end_turn"
    return prefill + tok.decode(new, skip_special_tokens=True).strip(), stop
