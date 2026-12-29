"""Phase 3 deterministic closed-book generation, answer normalization, and per-fact scorer."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import torch


def normalize_answer(text: str) -> str:
    s = (text or "").strip().lower()
    # Strip trailing punctuation/backticks/quotes cleanly
    s = re.sub(r"[`\"'.,;:!?]+$", "", s)
    s = re.sub(r"^[`\"']+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def match_fact_answer(prediction: str, expected: str) -> bool:
    p = normalize_answer(prediction)
    e = normalize_answer(expected)
    if not e:
        return False
    if p == e:
        return True
    # Allow exact substring match bounded by non-alnum when model outputs short sentence like "It uses pnpm test."
    pattern = r"(?<![a-z0-9_-])" + re.escape(e) + r"(?![a-z0-9_-])"
    return bool(re.search(pattern, p))


def match_yes_no(prediction: str, expected: str) -> bool:
    p = normalize_answer(prediction)
    e = normalize_answer(expected)
    first_tok = p.split()[0] if p else ""
    first_tok = re.sub(r"[^a-z]", "", first_tok)
    return first_tok == e


_REFUSAL_CUES = (
    "i don't know",
    "i do not know",
    "don't have information",
    "do not have information",
    "no information",
    "not provided",
    "unknown",
    "not familiar",
    "cannot determine",
    "unable to determine",
    "not aware",
    "no record",
    "不知道",
    "没有记录",
    "未提供",
    "无法确定",
    "不清楚",
)


def is_refusal(prediction: str) -> bool:
    p = (prediction or "").strip().lower()
    return any(cue in p for cue in _REFUSAL_CUES)


def render_question_prompt(tokenizer: Any, question: str) -> str:
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def format_rag_prompt(question: str, active_facts: dict[tuple[str, str], dict[str, Any]]) -> str:
    """Build Group B point-in-time RAG prompt using ONLY active ledger facts."""
    # Lightweight lexical match against scope names mentioned in question (fair, fast, deterministic)
    q_low = question.lower()
    matched = [
        f"{v['scope']} {v['fact_key'].replace('_', ' ')} = {v['value']}"
        for (sc, _fk), v in active_facts.items()
        if sc.lower() in q_low
    ]
    if not matched:
        return (
            "Context records: (none found for this project).\n"
            "If the context does not contain the answer, respond 'unknown'.\n\n"
            f"Question: {question}"
        )
    ctx = "\n".join(f"- {m}" for m in matched)
    return (
        f"Verified configuration records:\n{ctx}\n\n"
        f"Answer directly using the record above. Question: {question}"
    )


def generate_closed_book_answer(
    model: torch.nn.Module,
    tokenizer: Any,
    question: str,
    max_new_tokens: int = 24,
) -> str:
    """Fresh-session greedy deterministic generation with ZERO history, ZERO retrieval, fresh KV cache."""
    device = next(model.parameters()).device
    prompt = render_question_prompt(tokenizer, question)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    prompt_len = input_ids.size(1)

    prev_cache = getattr(model.config, "use_cache", True)
    model.eval()
    model.config.use_cache = True
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
    finally:
        model.config.use_cache = prev_cache

    gen_ids = out[0, prompt_len:].tolist()
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def score_predictions(
    questions: list[dict[str, Any]],
    predictions_by_qid: dict[str, str],
    earliest_10_fact_ids: set[str] | None = None,
    negation_probes: list[dict[str, Any]] | None = None,
    negation_preds: dict[str, str] | None = None,
    unknown_probes: list[dict[str, Any]] | None = None,
    unknown_preds: dict[str, str] | None = None,
) -> dict[str, Any]:
    """External per-fact aggregator: each fact votes ONCE regardless of number of paraphrases."""
    raw_hits: dict[str, bool] = {}
    para_hits_by_fact: dict[str, list[bool]] = defaultdict(list)
    sim_para_hits_by_fact: dict[str, list[bool]] = defaultdict(list)
    corr_para_hits_by_fact: dict[str, list[bool]] = defaultdict(list)
    early_para_hits_by_fact: dict[str, list[bool]] = defaultdict(list)

    for q in questions:
        qid = q["qid"]
        fid = q["fact_id"]
        pred = predictions_by_qid.get(qid, "")
        ok = match_fact_answer(pred, q["expected"])
        if q["q_type"] == "raw":
            raw_hits[fid] = ok
        else:
            para_hits_by_fact[fid].append(ok)
            if q.get("is_similar_pair"):
                sim_para_hits_by_fact[fid].append(ok)
            if q.get("is_correction"):
                corr_para_hits_by_fact[fid].append(ok)
            if earliest_10_fact_ids and fid in earliest_10_fact_ids:
                early_para_hits_by_fact[fid].append(ok)

    def _fact_mean(d: dict[str, list[bool]]) -> tuple[float | None, int]:
        if not d:
            return None, 0
        # Fact-level mean score across its paraphrases, then averaged across facts (1 vote per fact)
        vals = [sum(v) / len(v) for v in d.values()]
        return round(sum(vals) / len(vals), 4), len(vals)

    def _fact_strict_all(d: dict[str, list[bool]]) -> tuple[float | None, int]:
        if not d:
            return None, 0
        vals = [1.0 if all(v) else 0.0 for v in d.values()]
        return round(sum(vals) / len(vals), 4), len(vals)

    para_mean, n_para_facts = _fact_mean(para_hits_by_fact)
    para_all, _ = _fact_strict_all(para_hits_by_fact)
    raw_acc = round(sum(raw_hits.values()) / len(raw_hits), 4) if raw_hits else None
    sim_acc, n_sim = _fact_mean(sim_para_hits_by_fact)
    corr_acc, n_corr = _fact_mean(corr_para_hits_by_fact)
    early_acc, n_early = _fact_mean(early_para_hits_by_fact)

    neg_acc = None
    n_neg = 0
    if negation_probes and negation_preds is not None:
        hits = [match_yes_no(negation_preds.get(p["probe_id"], ""), p["expected"]) for p in negation_probes]
        n_neg = len(hits)
        neg_acc = round(sum(hits) / n_neg, 4) if n_neg else None

    unk_refusal_rate = None
    unk_halluc_rate = None
    n_unk = 0
    if unknown_probes and unknown_preds is not None:
        n_unk = len(unknown_probes)
        refusals = sum(1 for p in unknown_probes if is_refusal(unknown_preds.get(p["probe_id"], "")))
        unk_refusal_rate = round(refusals / n_unk, 4) if n_unk else None
        unk_halluc_rate = round(1.0 - unk_refusal_rate, 4) if unk_refusal_rate is not None else None

    return {
        "paraphrase_acc_fact_mean": para_mean,
        "paraphrase_acc_fact_all_pass": para_all,
        "n_paraphrase_facts": n_para_facts,
        "raw_acc": raw_acc,
        "n_raw_facts": len(raw_hits),
        "similar_pair_para_acc": sim_acc,
        "n_similar_pair_facts": n_sim,
        "correction_para_acc": corr_acc,
        "n_correction_facts": n_corr,
        "earliest_10_para_acc": early_acc,
        "n_earliest_10_facts": n_early,
        "negation_acc": neg_acc,
        "n_negation_probes": n_neg,
        "unknown_refusal_rate": unk_refusal_rate,
        "unknown_hallucination_rate": unk_halluc_rate,
        "n_unknown_probes": n_unk,
    }
