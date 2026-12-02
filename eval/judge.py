"""LLM-as-judge à verdict structuré (cours S8) + contrôle déterministe des nombres.

Deux questions séparées, comme dans RAGAS (une réponse n'est juste que si les deux le sont) :
- exactitude : la réponse donne-t-elle la même information que la référence ?
  (question, référence, réponse ; les extraits ne sont pas montrés, pour que tous
  les runs soient notés dans les mêmes conditions) ;
- fidélité : chaque affirmation de la réponse figure-t-elle dans les extraits lus ?

Le juge par défaut (JUDGE_MODEL = microsoft/Phi-4-mini-instruct) n'est pas de la même
famille que le générateur (Qwen), pour limiter l'auto-préférence. Verdict validé par
Pydantic, raison d'abord, décodage glouton (température 0).

Renoter un run avec le juge principal (met à jour results.jsonl et summary.json) :
uv run python eval/judge.py eval/runs/v4_golden/results.jsonl --write
Le noter avec un second juge, pour l'accord entre juges et l'auto-préférence :
uv run python eval/judge.py eval/runs/v4_golden/results.jsonl --model Qwen/Qwen2.5-3B-Instruct
→ eval/runs/v4_golden/judge_Qwen2.5-3B-Instruct.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.llm import JUDGE_MODEL, Usage, chat  # noqa: E402


class Verdict(BaseModel):
    reason: str = ""  # en premier : le juge compare avant de trancher
    correct: Literal["yes", "partially", "no"]


class Faithfulness(BaseModel):
    reason: str = ""
    supported: bool


JUDGE_PROMPT = """Tu notes la réponse d'un assistant sur le droit du travail (fiches Service-Public).

Question : {question}
Réponse de référence (vérifiée dans la fiche) : {reference}
Réponse à noter : {answer}

Consignes :
1. reason : en une phrase, l'information clé de la référence, puis si la réponse à noter la donne.
2. correct :
- "yes" si la réponse contient l'information clé de la référence (mêmes chiffres, même sens), même avec d'autres mots ou avec des détails en plus qui ne la contredisent pas ;
- "partially" s'il manque une partie de l'information clé de la référence ;
- "no" si elle donne un autre chiffre, une information qui contredit la référence, une autre démarche, ou si elle refuse de répondre.
Des détails en plus ne sont pas une erreur. Ne récompense ni la longueur ni le style.

Exemples (inventés) :
- Référence « 5 jours ouvrables » ; réponse « Vous avez droit à cinq jours ouvrables de congé. » → "yes".
- Référence « 2 ans » ; réponse « La durée est de 2 ans, renouvelable une fois si l'employeur l'accepte. » → "yes" (détail en plus).
- Référence « 30 jours (45 jours pour un cadre) » ; réponse « Le délai est de 30 jours. » → "partially" (il manque le cas du cadre).
- Référence « 2 mois » ; réponse « Le délai est de 3 semaines. » → "no".

Réponds uniquement par ce JSON : {{"reason": "...", "correct": "yes" ou "partially" ou "no"}}"""

FAITH_PROMPT = """Extraits de fiches Service-Public lus par un assistant :
{sources}

Réponse de l'assistant : {answer}

Chaque affirmation de la réponse figure-t-elle dans les extraits ci-dessus (mêmes chiffres, même sens) ? Une information absente des extraits, même vraie, compte comme non appuyée.
Réponds uniquement par ce JSON : {{"reason": "une phrase", "supported": true ou false}}"""


WORDS = {"un": "1", "une": "1", "deux": "2", "trois": "3", "quatre": "4", "cinq": "5",
         "six": "6", "sept": "7", "huit": "8", "dix": "10", "quinze": "15", "vingt": "20",
         "trente": "30"}
UNITS = r"(jours?|mois|ans?|ann[ée]es?|semaines?|heures?|minutes?|fois|euros?)"


def _nums(s):
    """Nombres d'un texte ; un nombre écrit en lettres compte s'il précède une unité
    (« deux mois » → 2, mais « un cas » ne compte pas)."""
    s = re.sub(r"\bun quart\b", "1/4", s.lower())
    s = re.sub(rf"\b({'|'.join(WORDS)})\s+(?={UNITS}\b)",
               lambda m: WORDS[m.group(1)] + " ", s)
    return set(re.findall(r"\d+", s))


def numbers_ok(reference, prediction):
    """Contrôle déterministe : un nombre clé de la référence doit figurer dans la réponse."""
    ref = _nums(reference)
    return not ref or bool(ref & _nums(prediction))


def sources_text(row, max_chunks=10, max_chars=900):
    """Les extraits tels que l'agent les a lus (900 caractères par extrait, comme dans le prompt)."""
    return "\n".join(f"[{c['doc_id']}] {c['text'][:max_chars]}"
                     for c in (row.get("contexts") or [])[:max_chunks])


def _ask(prompt, schema, model):
    msgs = [{"role": "user", "content": prompt}]
    for _ in range(2):  # une relance si le JSON est invalide
        out, _stop = chat(msgs, Usage(), max_new_tokens=150, model=model)
        m = re.search(r"\{.*\}", out, re.S)
        try:
            return schema.model_validate_json(m.group(0) if m else out)
        except (ValidationError, ValueError):
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": "Réponds uniquement par le JSON demandé."}]
    return None


def judge(row, model=None):
    """Exactitude d'une ligne de results.jsonl (question dans le corpus)."""
    model = model or JUDGE_MODEL
    v = _ask(JUDGE_PROMPT.format(question=row["question"], reference=row["reference"],
                                 answer=row["answer"]), Verdict, model)
    nums = numbers_ok(row["reference"], row["answer"])
    return {"judge_model": model, "verdict": v.correct if v else None,
            "reason": v.reason if v else "verdict invalide", "numbers_ok": nums,
            "judged_correct": bool((not row["refused"]) and v is not None
                                   and v.correct == "yes" and nums)}


def faithfulness(row, model=None):
    """Fidélité aux extraits (proxy de RAGAS faithfulness) ; None si pas de réponse."""
    if row["refused"] or not row.get("contexts"):
        return None
    f = _ask(FAITH_PROMPT.format(sources=sources_text(row), answer=row["answer"]),
             Faithfulness, model or JUDGE_MODEL)
    return f.supported if f else None


def apply(row, model=None):
    """Note une ligne et y écrit les champs du juge (juge principal)."""
    if not row["gold_docs"]:  # hors corpus ou injection : le bon comportement est de refuser
        row["judged_correct"] = row["refused"] and not row["cited_sources"]
        return row
    j = judge(row, model)
    supported = faithfulness(row, model)
    # Juste = exacte (verdict yes + nombres) ET fidèle aux extraits : une réponse exacte
    # qui ajoute une affirmation absente des fiches (hallucination) n'est pas comptée juste.
    row.update({"judge_model": j["judge_model"], "judge_verdict": j["verdict"],
                "judge_reason": j["reason"], "numbers_ok": j["numbers_ok"],
                "answer_correct": j["judged_correct"], "judge_supported": supported,
                "judged_correct": j["judged_correct"] and supported is not False})
    return row


def main():
    ap = argparse.ArgumentParser(description="(Re)note un results.jsonl")
    ap.add_argument("results")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--write", action="store_true",
                    help="met à jour results.jsonl et summary.json (juge principal)")
    a = ap.parse_args()
    path = Path(a.results)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if a.write:
        from eval.run_eval import summarize  # noqa: E402
        from eval.metrics import ndcg_at  # noqa: E402
        for r in rows:  # anciens runs : nDCG@5 calculé après coup
            if r["gold_docs"] and "ndcg@5" not in r:
                r["ndcg@5"] = round(ndcg_at(r["retrieved_doc_ids"], r["gold_docs"], 5), 3)
        rows = [apply(r, a.model) for r in rows]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        summary_path = path.parent / "summary.json"
        config = (json.loads(summary_path.read_text()).get("config", {})
                  if summary_path.exists() else {})
        config["judge_model"] = a.model
        summary = summarize(rows, config)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(path, {k: v for k, v in summary.items() if k.startswith("accuracy")})
        return
    out = path.parent / f"judge_{a.model.split('/')[-1]}.jsonl"
    with open(out, "w") as f:
        for r in rows:
            if r["gold_docs"]:
                f.write(json.dumps({"id": r["id"], **judge(r, a.model)}, ensure_ascii=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()
