"""Frozen small-LM surprisal prior for real-prose MDL scoring (`oracle1`).

Uses an independent open-weight causal language model (`gpt2` 124M by default)
on equal-length token windows (`max_length=128`) so document length cannot act
as a shortcut. Strictly isolated to `CrawlDocument.text` strings.
"""

from __future__ import annotations

import gc
import os
from typing import Any, Sequence

import numpy as np


def should_use_lm_prior(texts: Sequence[str]) -> bool:
    """Decide whether to activate the GPU frozen-LM prior.

    Controlled by `MERIDIAN_LM_PRIOR`:
      - `"off"` (default): disabled for fast CPU Tier-1 index construction;
        neural epistemic inspection runs at query time in Engine 3 (`--rerank`).
      - `"on"`: force enabled (requires torch & transformers)
      - `"auto"`: opt-in mode enabling when CUDA is available, corpus has >= 2000 docs,
        and median word count is >= 70 words (real multi-sentence prose).
    """
    mode = os.environ.get("MERIDIAN_LM_PRIOR", "off").strip().lower()
    if mode == "off":
        return False
    if mode == "on":
        return True
    if len(texts) < 2000:
        return False

    sample_words = [len(t.split()) for t in texts[: min(len(texts), 500)]]
    if float(np.median(sample_words)) < 70.0:
        return False

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _load_causal_lm(model_id: str, device: str, dtype: Any) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, local_files_only=True
        )
    except OSError:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)

    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = model.to(device).eval()
    return model, tok


def compute_lm_surprisal_features(
    texts: Sequence[str],
    *,
    model_id: str = "gpt2",
    batch_size: int = 64,
    max_length: int = 128,
) -> dict[str, np.ndarray]:
    """Score per-document LM surprisal and burstiness on fixed-length windows.

    Returns float32 arrays of shape `(len(texts),)`:
      - `nll_over_ent`: mean token negative log-likelihood / mean predictive entropy
      - `p90_nll`: 90th-percentile token NLL (captures factual/specificity spikes)
      - `std_nll`: standard deviation of token NLL across the window
      - `mean_nll`: mean token NLL
    """
    import torch

    n = len(texts)
    nll_over_ent = np.zeros(n, dtype=np.float32)
    p90_nll = np.zeros(n, dtype=np.float32)
    std_nll = np.zeros(n, dtype=np.float32)
    mean_nll = np.zeros(n, dtype=np.float32)

    if n == 0:
        return {
            "nll_over_ent": nll_over_ent,
            "p90_nll": p90_nll,
            "std_nll": std_nll,
            "mean_nll": mean_nll,
        }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model, tok = _load_causal_lm(model_id, device=device, dtype=dtype)

    try:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_texts = [str(t) if t else " " for t in texts[start:end]]
            enc = tok(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            if enc["input_ids"].shape[1] < 2:
                continue

            with torch.inference_mode():
                logits = model(**enc).logits[:, :-1, :].float()
                labels = enc["input_ids"][:, 1:]
                mask = enc["attention_mask"][:, 1:].bool()
                log_probs = torch.log_softmax(logits, dim=-1)
                tok_nll = -log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                tok_ent = -(log_probs.exp() * log_probs).sum(dim=-1)

            nll_cpu = tok_nll.detach().cpu().numpy()
            ent_cpu = tok_ent.detach().cpu().numpy()
            mask_cpu = mask.detach().cpu().numpy()

            for offset in range(end - start):
                valid = mask_cpu[offset]
                vals = nll_cpu[offset][valid]
                evals = ent_cpu[offset][valid]
                if len(vals) < 2:
                    continue
                m = float(vals.mean())
                em = float(evals.mean())
                idx = start + offset
                mean_nll[idx] = m
                nll_over_ent[idx] = m / max(em, 1e-4)
                p90_nll[idx] = float(np.percentile(vals, 90))
                std_nll[idx] = float(vals.std())
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "nll_over_ent": nll_over_ent,
        "p90_nll": p90_nll,
        "std_nll": std_nll,
        "mean_nll": mean_nll,
    }
