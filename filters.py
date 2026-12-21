from __future__ import annotations
import gc
import math
import random
from collections import Counter
from data import extract_answer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Every filter takes a list of {"question", "answer"} samples (the raw output
# of generate_synthetic) and returns the admitted subset, in input order. Each
# condition generates one sample per question, except self_consistency, which
# generates k=5 per question and passes all of them in.

def filter_none(samples: list[dict], **kwargs) -> list[dict]:
    return list(samples)

def filter_perplexity(samples: list[dict], perplexities: list[float],
                      threshold: float | None = None,
                      admit_rate: float | None = None, **kwargs) -> list[dict]:
    """Discard samples the generating model found unlikely. Exactly one of:
    threshold -- admit samples with perplexity < threshold (the brief's form);
    admit_rate -- admit the lowest-perplexity fraction of samples, which
    calibrates the admission rate directly instead of via a tuned threshold.
    `perplexities` comes from compute_perplexities(), aligned with `samples`."""
    assert len(perplexities) == len(samples)
    assert (threshold is None) != (admit_rate is None), \
        "pass exactly one of threshold / admit_rate"
    if admit_rate is not None:
        n_keep = round(admit_rate * len(samples))
        # Stable sort, so ties keep input order and the result is deterministic.
        keep = set(sorted(range(len(samples)), key=lambda i: perplexities[i])[:n_keep])
    else:
        keep = {i for i, p in enumerate(perplexities) if p < threshold}
    return [ex for i, ex in enumerate(samples) if i in keep]

def filter_random(samples: list[dict], admit_rate: float, seed: int, **kwargs) -> list[dict]:
    """Control: admit a uniformly random fraction, ignoring quality. Separates
    the effect of selecting good samples from that of keeping fewer samples."""
    n_keep = round(admit_rate * len(samples))
    keep = set(random.Random(seed).sample(range(len(samples)), n_keep))
    return [ex for i, ex in enumerate(samples) if i in keep]

def filter_self_consistency(samples: list[dict], min_votes: int = 1,
                            max_per_question: int = 1,
                            admit_rate: float | None = None, **kwargs) -> list[dict]:
    """Admit samples whose extracted answer is the unique plurality answer
    among all candidates for the same question.

    Choices beyond the brief, all adjustable:
    - Ties for the top answer (e.g. 2-2-1 out of 5) admit nothing for that
      question -- there is no majority to agree with.
    - min_votes: the plurality answer must have at least this many votes.
      Raising it (e.g. 3 = strict majority of 5) is the knob for calibrating
      this filter's admission rate against the others.
    - max_per_question=1: keep one agreeing candidate per question, so this
      condition contributes at most one sample per question to the buffer,
      like every other filter. Admitting all agreeing candidates would let it
      put up to 5x as much data in the buffer.
    - admit_rate: if given, keep only the most-agreed-upon questions, up to
      round(admit_rate * number of distinct questions), ranked by the
      plurality answer's vote count (stable, so ties keep question order).
      This calibrates the admission count exactly, like filter_perplexity's
      admit_rate. If fewer questions have a unique plurality, all of them are
      kept and the target is simply not reached."""
    by_question: dict[str, list[dict]] = {}
    for ex in samples:
        by_question.setdefault(ex["question"], []).append(ex)

    winners = []  # (vote count, admitted examples) per question with a clear winner
    for q, candidates in by_question.items():
        extracted = [extract_answer(ex["answer"]) for ex in candidates]
        votes = Counter(e for e in extracted if e is not None).most_common(2)
        if not votes:
            continue
        majority, count = votes[0]
        if count < min_votes or (len(votes) > 1 and votes[1][1] == count):
            continue
        agreeing = [ex for ex, e in zip(candidates, extracted) if e == majority]
        winners.append((count, agreeing[:max_per_question]))

    if admit_rate is not None:
        n_keep = round(admit_rate * len(by_question))
        top = sorted(range(len(winners)), key=lambda i: -winners[i][0])[:n_keep]
        winners = [winners[i] for i in sorted(top)]
    return [ex for _, admitted in winners for ex in admitted]

def filter_verifier(samples: list[dict], gold_lookup: dict[str, str], **kwargs) -> list[dict]:
    """gold_lookup: question -> gold answer text (from D0), see build_gold_lookup."""
    kept = []
    for ex in samples:
        gold = gold_lookup.get(ex["question"])
        if gold and extract_answer(ex["answer"]) == extract_answer(gold):
            kept.append(ex)
    return kept

def build_gold_lookup(real_data) -> dict[str, str]:
    return dict(zip(real_data["question"], real_data["answer"]))

def admission_rate(admitted: list[dict], n_questions: int) -> float:
    """Admitted samples per question asked. Per question rather than per
    sample, so self_consistency's k=5 candidates don't deflate its rate
    relative to the one-sample-per-question filters."""
    return len(admitted) / n_questions if n_questions else 0.0

def compute_perplexities(adapter_path: str, samples: list[dict],
                         batch_size: int = 4) -> list[float]:
    """Per-sample perplexity of each answer under the model that generated it
    (base + adapter_path), conditioned on its question via the chat template.
    Only answer tokens are scored; the prompt is masked out. batch_size is
    small because the float32 logits are batch x seq_len x 151,936 vocab
    (about 1.2GB per batch of 4 at ~500 tokens)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    perplexities = []
    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        input_ids, labels = [], []
        for ex in batch:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": ex["question"]}],
                tokenize=False, add_generation_prompt=True)
            # Tokenize prompt and answer separately and join the ids, so the
            # prompt/answer boundary is exact even if BPE would merge across it.
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(ex["answer"], add_special_tokens=False)["input_ids"]
            input_ids.append(prompt_ids + answer_ids)
            labels.append([-100] * len(prompt_ids) + answer_ids)

        max_len = max(len(ids) for ids in input_ids)
        pad = tokenizer.pad_token_id
        ids_t = torch.tensor([ids + [pad] * (max_len - len(ids)) for ids in input_ids])
        lab_t = torch.tensor([lab + [-100] * (max_len - len(lab)) for lab in labels])
        mask_t = torch.tensor([[1] * len(ids) + [0] * (max_len - len(ids)) for ids in input_ids])

        with torch.no_grad():
            logits = model(input_ids=ids_t.to("cuda"),
                           attention_mask=mask_t.to("cuda")).logits.float()
        shift_logits, shift_labels = logits[:, :-1], lab_t[:, 1:].to("cuda")
        token_nll = F.cross_entropy(shift_logits.transpose(1, 2), shift_labels,
                                    ignore_index=-100, reduction="none")
        n_tokens = (shift_labels != -100).sum(dim=1)
        mean_nll = token_nll.sum(dim=1) / n_tokens.clamp(min=1)
        for nll, n in zip(mean_nll.tolist(), n_tokens.tolist()):
            # An empty answer has nothing to score; treat it as maximally unlikely.
            perplexities.append(math.exp(nll) if n > 0 else float("inf"))

    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return perplexities
