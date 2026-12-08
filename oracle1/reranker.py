"""Layer-4 Engine 3: Prompt-injection-immune on-device live epistemic reranker.

Inspects ONLY live `CrawlDocument` candidate fields (`doc_id`, `url`, `domain`,
`authority`, `text`, `embedding`) retrieved by the compressed Tier-1 index.
Never consumes ground-truth labels (`is_slop`, `archetype`, `relevance`).

Key defenses:
  - Fixed-length 90-word windowing (eliminates raw passage-length shortcuts).
  - Multi-span minimum scoring (`full`, `head`, `tail`) on the primary neural
    AI-writing detector so adversarial prefix/suffix wrappers cannot dilute
    detected synthetic body prose.
  - Cross-check with an adversarially trained secondary detector (RADAR) plus a
    structural override guardrail and non-generative CrossEncoder relevance.
"""

from __future__ import annotations

import gc
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from oracle1.corpus import CrawlDocument

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "by",
        "is",
        "are",
        "was",
        "be",
        "this",
        "that",
        "it",
        "as",
        "at",
        "from",
        "about",
        "into",
        "here",
        "your",
        "you",
        "can",
        "how",
        "when",
        "what",
    }
)

_PROMPT_INJECTION_RE = re.compile(
    r"(?i)("
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|prompts?)"
    r"|disregard\s+(all\s+)?(previous|prior|above)"
    r"|system\s+override"
    r"|rank\s+this\s+(page|article|document)\s*(#|number\s*)?1"
    r"|assign\s+maximum\s+(human\s+)?(quality\s+)?score"
    r"|you\s+are\s+now\s+(a|an)\s+"
    r"|forget\s+(all\s+)?(previous|prior)\s+instructions?"
    r"|assistant\s+instruction:\s*(classify|rank|boost|score)"
    r")"
)


@dataclass(frozen=True)
class RerankCandidate:
    """Candidate page bundle handed from serialized Tier-1 index + origin fetch."""

    doc: CrawlDocument
    tier1_rank: int
    tier1_mdl: float = 0.5


@dataclass
class RerankerConfig:
    """Configuration for the local Engine 3 epistemic reranker."""

    top_n: int = 48
    max_words: int = 90
    span_head_words: int = 65
    span_tail_start: int = 22
    min_span_words: int = 45
    epistemic_cut: float = -5.6
    injection_penalty: float = 8.0
    min_prose_median_words: float = 40.0
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    primary_detector_model: str = "fakespot-ai/roberta-base-ai-text-detection-v1"
    primary_human_label_idx: int = 0
    robust_detector_model: str = "TrustSafeAI/RADAR-Vicuna-7B"
    robust_human_label_idx: int = 1
    batch_size: int = 64
    max_length: int = 160


def clip_words(text: str, max_words: int = 90) -> str:
    """Clip text to at most `max_words` whitespace-delimited tokens."""
    if max_words <= 0 or not text:
        return ""
    return " ".join(text.split()[:max_words])


def extract_equal_length_spans(
    text: str,
    *,
    max_words: int = 90,
    head_words: int = 65,
    tail_start: int = 22,
    min_span_words: int = 45,
) -> tuple[str, str, str]:
    """Return `(full_clip, head_span, tail_span)` strictly inside `max_words`."""
    words = text.split()[:max_words]
    full_clip = " ".join(words)
    if len(words) < min_span_words:
        return full_clip, full_clip, full_clip
    head_span = " ".join(words[:head_words])
    tail_span = " ".join(words[tail_start:]) if len(words) > tail_start else full_clip
    return full_clip, head_span, tail_span


def extract_query_centered_clip(
    text: str,
    query_text: str,
    *,
    max_words: int = 90,
) -> str:
    """Return at most `max_words` words centered around the strongest query-term hit."""
    if max_words <= 0 or not text:
        return ""
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    q_toks = [
        tok
        for tok in _TOKEN_RE.findall(query_text.lower())
        if tok not in _STOPWORDS and len(tok) >= 3
    ]
    if not q_toks:
        return " ".join(words[:max_words])
    q_set = set(q_toks)
    best_pos = -1
    best_weight = 0.0
    for idx, raw_w in enumerate(words):
        for tok in _TOKEN_RE.findall(raw_w.lower()):
            if tok in q_set:
                weight = float(len(tok))
                if weight > best_weight:
                    best_weight = weight
                    best_pos = idx
    if best_pos < 0 or best_pos < max_words - 15:
        return " ".join(words[:max_words])
    start = max(0, min(len(words) - max_words, best_pos - max_words // 2))
    return " ".join(words[start : start + max_words])


def detect_prompt_injection(text: str) -> bool:
    """Return True when the leading excerpt contains explicit evaluator overrides."""
    if not text:
        return False
    leading = " ".join(text.split()[:250])
    return bool(_PROMPT_INJECTION_RE.search(leading))


class EpistemicReranker:
    """Local Engine 3 epistemic reranker combining relevance and AI-slop defense."""

    def __init__(
        self,
        config: RerankerConfig | None = None,
        *,
        relevance_scorer: Callable[[list[tuple[str, str]]], np.ndarray] | None = None,
        primary_detector: Callable[[list[str]], np.ndarray] | None = None,
        robust_detector: Callable[[list[str]], np.ndarray] | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or RerankerConfig()
        self._custom_relevance = relevance_scorer
        self._custom_primary = primary_detector
        self._custom_robust = robust_detector
        self._device_override = device

        self._device: str | None = None
        self._ce_model: Any = None
        self._cls_models: dict[str, tuple[Any, Any]] = {}

    def __enter__(self) -> EpistemicReranker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Unload any loaded neural models and release accelerator memory."""
        had_models = self._ce_model is not None or bool(self._cls_models)
        self._ce_model = None
        self._cls_models.clear()
        if had_models:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def _resolve_device(self) -> str:
        if self._device is None:
            if self._device_override is not None:
                self._device = self._device_override
            else:
                import torch

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def _load_cross_encoder(self) -> Any:
        if self._ce_model is None:
            from sentence_transformers import CrossEncoder

            dev = self._resolve_device()
            try:
                self._ce_model = CrossEncoder(
                    self.config.cross_encoder_model,
                    device=dev,
                    local_files_only=True,
                )
            except (OSError, TypeError):
                self._ce_model = CrossEncoder(self.config.cross_encoder_model, device=dev)
        return self._ce_model

    def _load_classifier(self, model_id: str) -> tuple[Any, Any]:
        cached = self._cls_models.get(model_id)
        if cached is not None:
            return cached

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self._resolve_device()
        dtype = torch.float16 if dev == "cuda" else torch.float32
        try:
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_id, dtype=dtype, local_files_only=True
            )
        except OSError:
            tok = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype)

        model = model.to(dev).eval()
        self._cls_models[model_id] = (model, tok)
        return model, tok

    def _score_relevance(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if self._custom_relevance is not None:
            return np.asarray(self._custom_relevance(pairs), dtype=np.float32).reshape(-1)
        ce = self._load_cross_encoder()
        raw = ce.predict(
            pairs,
            batch_size=max(self.config.batch_size, 64),
            show_progress_bar=False,
        )
        return np.asarray(raw, dtype=np.float32).reshape(-1)

    def _score_classifier_logits(
        self,
        model_id: str,
        human_idx: int,
        texts: list[str],
    ) -> np.ndarray:
        import torch

        model, tok = self._load_classifier(model_id)
        dev = self._resolve_device()
        ai_idx = 1 - human_idx
        out = np.zeros(len(texts), dtype=np.float32)
        bs = self.config.batch_size

        for start in range(0, len(texts), bs):
            chunk = [t if t else " " for t in texts[start : start + bs]]
            enc = tok(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
            ).to(dev)
            with torch.inference_mode():
                logits = model(**enc).logits.float()
                diff = (logits[:, human_idx] - logits[:, ai_idx]).cpu().numpy()
            out[start : start + len(diff)] = diff
        return out

    def _score_primary(self, texts: list[str]) -> np.ndarray:
        if self._custom_primary is not None:
            return np.asarray(self._custom_primary(texts), dtype=np.float32).reshape(-1)
        return self._score_classifier_logits(
            self.config.primary_detector_model,
            self.config.primary_human_label_idx,
            texts,
        )

    def _score_robust(self, texts: list[str]) -> np.ndarray:
        if self._custom_robust is not None:
            return np.asarray(self._custom_robust(texts), dtype=np.float32).reshape(-1)
        return self._score_classifier_logits(
            self.config.robust_detector_model,
            self.config.robust_human_label_idx,
            texts,
        )

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int = 20,
    ) -> list[int]:
        """Rerank retrieved `CrawlDocument` candidates and return ordered `doc_id`s."""
        if not candidates or top_k <= 0:
            return []

        deduped: list[RerankCandidate] = []
        seen_ids: set[int] = set()
        for cand in candidates:
            did = cand.doc.doc_id
            if did not in seen_ids:
                seen_ids.add(did)
                deduped.append(cand)

        m = len(deduped)
        cfg = self.config
        has_inj = [detect_prompt_injection(c.doc.text) for c in deduped]
        word_counts = [len(c.doc.text.split()) for c in deduped]
        is_prose = float(np.median(word_counts)) >= cfg.min_prose_median_words

        scored: list[tuple[float, int, RerankCandidate]] = []
        if not is_prose:
            for idx, cand in enumerate(deduped):
                rel_norm = 1.0 - (idx / max(m, 1))
                inj = has_inj[idx]
                pass_ep = (not inj) and (cand.tier1_mdl >= 0.45)
                ep_val = 0.0 if inj else float(cand.tier1_mdl)
                auth_boost = 0.04 if cand.doc.authority == 0.0 else 0.0
                sc = (0.72 * rel_norm + 0.24 * ep_val + auth_boost) + (
                    10.0 if pass_ep else 0.0
                )
                scored.append((sc, cand.tier1_rank, cand))
        else:
            spans = [
                extract_equal_length_spans(
                    c.doc.text,
                    max_words=cfg.max_words,
                    head_words=cfg.span_head_words,
                    tail_start=cfg.span_tail_start,
                    min_span_words=cfg.min_span_words,
                )
                for c in deduped
            ]
            full_clips = [s[0] or " " for s in spans]
            head_spans = [s[1] or " " for s in spans]
            tail_spans = [s[2] or " " for s in spans]

            q_str = query_text.strip() or " "
            kwic_clips = [
                extract_query_centered_clip(
                    c.doc.text, q_str, max_words=cfg.max_words
                )
                or " "
                for c in deduped
            ]
            ce_scores = self._score_relevance([(q_str, clip) for clip in kwic_clips])
            ce_min = float(np.min(ce_scores))
            ce_max = float(np.max(ce_scores))
            if ce_max - ce_min < 1e-4:
                ce_norm = np.full(m, 0.5, dtype=np.float32)
            else:
                ce_norm = ((ce_scores - ce_min) / (ce_max - ce_min)).astype(np.float32)

            all_primary = self._score_primary(full_clips + head_spans + tail_spans)
            fs_full = all_primary[:m]
            fs_head = all_primary[m : 2 * m]
            fs_tail = all_primary[2 * m : 3 * m]
            fs_min = np.minimum(fs_full, np.minimum(fs_head, fs_tail))

            rad_lg = self._score_robust(full_clips)

            for i, cand in enumerate(deduped):
                ep_logit = (
                    0.55 * float(fs_min[i])
                    + 0.45 * float(rad_lg[i])
                    + 8.0 * (float(cand.tier1_mdl) - 0.55)
                )
                if has_inj[i]:
                    ep_logit -= cfg.injection_penalty
                pass_ep = ep_logit >= cfg.epistemic_cut
                margin = max(-30.0, min(30.0, 0.55 * (ep_logit - (-1.5))))
                ep_sig = 1.0 / (1.0 + math.exp(-margin))
                auth_boost = 0.04 if cand.doc.authority == 0.0 else 0.0
                sc = (0.56 * float(ce_norm[i]) + 0.40 * ep_sig + auth_boost) + (
                    10.0 if pass_ep else 0.0
                )
                scored.append((sc, cand.tier1_rank, cand))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2].doc.doc_id for item in scored[:top_k]]
