"""Shareable, composable Trust Lenses backed by Rust `meridian-rank` Personalized PageRank."""

from __future__ import annotations

import copy
import json
import re
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from oracle1.rust_rank_bridge import compose_trust_lenses_rust

LENS_FORMAT = "meridian-lens/v1"
_MAX_CUSTOM_LENSES = 20
_MAX_DOMAINS_PER_LENS = 256
_MAX_SUFFIXES_PER_LENS = 16
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,47}$")
_SUFFIX_RE = re.compile(r"^\.[a-z0-9][a-z0-9.-]{0,30}[a-z0-9]$")
_DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,251}[a-z0-9]$")


def normalize_domain(domain: str) -> str:
    """Normalize a domain or URL to a lowercase bare hostname without `www.`."""
    d = str(domain or "").strip().lower()
    if "://" in d:
        d = urlparse(d).netloc
    d = d.split("/")[0].split(":")[0].strip().rstrip(".")
    if d.startswith("www."):
        d = d[4:]
    return d


def sanitize_domains(domains: Sequence[str], *, limit: int = _MAX_DOMAINS_PER_LENS) -> list[str]:
    """Validate, normalize, deduplicate, and cap a sequence of domain strings."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in domains:
        norm = normalize_domain(str(raw))
        if not norm or "." not in norm or not _DOMAIN_RE.match(norm):
            continue
        if norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
            if len(cleaned) >= limit:
                break
    return cleaned


def sanitize_suffixes(suffixes: Sequence[str], *, limit: int = _MAX_SUFFIXES_PER_LENS) -> list[str]:
    """Validate and normalize domain suffixes (e.g. `.edu`, `.ac.uk`)."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in suffixes:
        s = str(raw or "").strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = "." + s
        if not _SUFFIX_RE.match(s):
            continue
        if s not in seen:
            seen.add(s)
            cleaned.append(s)
            if len(cleaned) >= limit:
                break
    return cleaned


def _slugify(name: str, fallback: str = "custom-lens") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")[:48]
    if len(slug) < 2:
        slug = fallback
    if not _SLUG_RE.match(slug):
        return fallback
    return slug


def _clamp_weight(weight: float) -> float:
    w = float(weight)
    if not np.isfinite(w):
        return 1.0
    return round(max(0.1, min(3.0, w)), 2)


@dataclass
class TrustLens:
    """A transparent, shareable ranking perspective evaluated locally in Rust."""

    id: str
    name: str
    description: str
    author: str
    builtin: bool
    enabled: bool
    weight: float
    domains: list[str] = field(default_factory=list)
    suffixes: list[str] = field(default_factory=list)
    prefer_indie: bool = False
    demote_domains: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "format": LENS_FORMAT,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "author": self.author,
            "weight": _clamp_weight(self.weight),
            "domains": list(self.domains),
            "suffixes": list(self.suffixes),
            "prefer_indie": bool(self.prefer_indie),
            "demote_domains": list(self.demote_domains),
        }


_BUILTIN_LENSES: tuple[TrustLens, ...] = (
    TrustLens(
        id="science-universities",
        name="Science & Universities",
        description="Boost peer-reviewed journals, university labs, national research institutes, and .edu/.ac.uk/.gov sources.",
        author="Meridian Built-in",
        builtin=True,
        enabled=False,
        weight=1.0,
        domains=[
            "arxiv.org",
            "pubmed.ncbi.nlm.nih.gov",
            "doi.org",
            "nature.com",
            "science.org",
            "nih.gov",
            "nasa.gov",
            "mit.edu",
            "ox.ac.uk",
            "berkeley.edu",
            "harvard.edu",
            "stanford.edu",
            "cam.ac.uk",
            "lbl.gov",
            "jgi.doe.gov",
            "pnas.org",
            "plos.org",
            "frontiersin.org",
            "sciencedirect.com",
            "springer.com",
        ],
        suffixes=[".edu", ".ac.uk", ".gov", ".gov.uk", ".edu.au"],
    ),
    TrustLens(
        id="medical-evidence",
        name="Medical & Clinical Evidence",
        description="Prioritize clinical trials, peer-reviewed biomedical literature, and public health authorities.",
        author="Meridian Built-in",
        builtin=True,
        enabled=False,
        weight=1.0,
        domains=[
            "pubmed.ncbi.nlm.nih.gov",
            "nih.gov",
            "ncbi.nlm.nih.gov",
            "cdc.gov",
            "who.int",
            "mayoclinic.org",
            "cochranelibrary.com",
            "thelancet.com",
            "nejm.org",
            "bmj.com",
            "jamanetwork.com",
            "cancer.gov",
            "cancerresearchuk.org",
            "nhs.uk",
            "medlineplus.gov",
            "hopkinsmedicine.org",
            "clevelandclinic.org",
            "doi.org",
            "arxiv.org",
            "ox.ac.uk",
        ],
        suffixes=[".gov", ".nhs.uk"],
    ),
    TrustLens(
        id="open-source-eng",
        name="Open-Source & Engineering",
        description="Favor official documentation, standards bodies, source repositories, and engineering deep dives.",
        author="Meridian Built-in",
        builtin=True,
        enabled=False,
        weight=1.0,
        domains=[
            "github.com",
            "gitlab.com",
            "rust-lang.org",
            "docs.rs",
            "python.org",
            "mozilla.org",
            "developer.mozilla.org",
            "kernel.org",
            "ietf.org",
            "w3.org",
            "postgresql.org",
            "sqlite.org",
            "llvm.org",
            "gnu.org",
            "apache.org",
            "linuxfoundation.org",
            "arxiv.org",
            "lwn.net",
        ],
        suffixes=[],
    ),
    TrustLens(
        id="indie-web",
        name="Indie Web & Personal Blogs",
        description="Lift independent writers, personal research notebooks, and zero-authority indie blogs.",
        author="Meridian Built-in",
        builtin=True,
        enabled=False,
        weight=1.0,
        domains=[
            "neocities.org",
            "bearblog.dev",
            "themarginalian.org",
            "gwern.net",
            "danluu.com",
            "jvns.ca",
            "rachelbythebay.com",
            "lobste.rs",
            "indieweb.org",
            "substack.com",
        ],
        suffixes=[],
        prefer_indie=True,
    ),
    TrustLens(
        id="encyclopedia-reference",
        name="Encyclopedias & Textbooks",
        description="Emphasize open textbooks, encyclopedias, and foundational reference articles.",
        author="Meridian Built-in",
        builtin=True,
        enabled=False,
        weight=1.0,
        domains=[
            "en.wikipedia.org",
            "wikipedia.org",
            "britannica.com",
            "libretexts.org",
            "openstax.org",
            "khanacademy.org",
            "plato.stanford.edu",
            "merriam-webster.com",
            "smithsonianmag.com",
            "nationalgeographic.com",
        ],
        suffixes=[],
    ),
)

_BUILTIN_IDS = frozenset(lens.id for lens in _BUILTIN_LENSES)


@dataclass(frozen=True)
class LensScoreResult:
    """Normalized Rust Personalized PageRank domain scores and UI transparency badges."""

    domain_scores: dict[str, float]
    matched_lenses: dict[str, list[str]]
    demoted_domains: set[str]
    indie_boost: float


def domain_matches_lens(norm_domain: str, lens: TrustLens) -> bool:
    """Return True when normalized hostname directly, subdomain-, or suffix-matches `lens`."""
    if not norm_domain:
        return False
    for seed in lens.domains:
        if norm_domain == seed or norm_domain.endswith("." + seed):
            return True
    return any(norm_domain.endswith(sfx) for sfx in lens.suffixes)


def score_domains_with_lenses_rust(
    candidate_domains: Sequence[str],
    *,
    bookmarks: Sequence[str],
    active_lenses: Sequence[TrustLens],
) -> LensScoreResult:
    """Evaluate active Trust Lenses + bookmarks inside Rust `meridian_rank_compose_trust_lenses`."""
    unique_cands: list[str] = []
    seen_c: set[str] = set()
    for raw in candidate_domains:
        nd = normalize_domain(raw)
        if nd and nd not in seen_c:
            seen_c.add(nd)
            unique_cands.append(nd)

    norm_bookmarks = sanitize_domains(bookmarks)
    active = list(active_lenses)

    demoted: set[str] = set()
    matched_map: dict[str, list[str]] = {}
    max_indie_w = 0.0
    for lens in active:
        for dom in lens.demote_domains:
            demoted.add(dom)
        if lens.prefer_indie:
            max_indie_w = max(max_indie_w, float(lens.weight))
        for cand in unique_cands:
            if domain_matches_lens(cand, lens):
                matched_map.setdefault(cand, []).append(lens.name)

    indie_boost = round(min(0.14, 0.09 * max_indie_w), 4) if max_indie_w > 0.0 else 0.0

    if not unique_cands or (not active and not norm_bookmarks):
        return LensScoreResult(
            domain_scores={},
            matched_lenses=matched_map,
            demoted_domains=demoted,
            indie_boost=indie_boost,
        )

    # Build strict Sybil-safe domain graph: only seed/bookmark/suffix edges, zero edges to unrelated nodes.
    node_id: dict[str, int] = {}

    def _intern(key: str) -> int:
        idx = node_id.get(key)
        if idx is None:
            idx = len(node_id)
            node_id[key] = idx
        return idx

    for cand in unique_cands:
        _intern(cand)
    for bm in norm_bookmarks:
        _intern(bm)
    for lens in active:
        for sd in lens.domains:
            _intern(sd)
        for sfx in lens.suffixes:
            _intern(f"__suffix__:{sfx}")

    all_seeds: set[str] = set(norm_bookmarks)
    all_suffixes: set[str] = set()
    for lens in active:
        all_seeds.update(lens.domains)
        all_suffixes.update(lens.suffixes)

    edges: set[tuple[int, int]] = set()
    all_dom_nodes = [k for k in node_id if not k.startswith("__suffix__:")]
    for dom in all_dom_nodes:
        did = node_id[dom]
        for seed in all_seeds:
            if dom != seed and dom.endswith("." + seed):
                sid = node_id[seed]
                edges.add((did, sid))
                edges.add((sid, did))
    for cand in unique_cands:
        cid = node_id[cand]
        for sfx in all_suffixes:
            if cand.endswith(sfx):
                aid = node_id[f"__suffix__:{sfx}"]
                edges.add((cid, aid))
                edges.add((aid, cid))

    rust_lenses: list[tuple[list[int], float]] = []
    if norm_bookmarks:
        bm_ids = list(dict.fromkeys(node_id[b] for b in norm_bookmarks))
        rust_lenses.append((bm_ids, 1.5))

    for lens in active:
        seed_ids: list[int] = []
        seen_s: set[int] = set()
        for sd in lens.domains:
            nid = node_id[sd]
            if nid not in seen_s:
                seen_s.add(nid)
                seed_ids.append(nid)
        for sfx in lens.suffixes:
            nid = node_id[f"__suffix__:{sfx}"]
            if nid not in seen_s:
                seen_s.add(nid)
                seed_ids.append(nid)
        if seed_ids:
            rust_lenses.append((seed_ids, float(lens.weight)))

    if not rust_lenses:
        return LensScoreResult(
            domain_scores={c: 0.0 for c in unique_cands},
            matched_lenses=matched_map,
            demoted_domains=demoted,
            indie_boost=indie_boost,
        )

    if edges:
        edge_list = sorted(edges)
        src_arr = np.asarray([e[0] for e in edge_list], dtype=np.int32)
        dst_arr = np.asarray([e[1] for e in edge_list], dtype=np.int32)
    else:
        src_arr = np.empty(0, dtype=np.int32)
        dst_arr = np.empty(0, dtype=np.int32)

    ppr_scores = compose_trust_lenses_rust(
        len(node_id),
        src_arr,
        dst_arr,
        rust_lenses,
        alpha=0.65,
        iters=25,
    )
    max_s = (
        max(
            (
                float(ppr_scores[idx])
                for key, idx in node_id.items()
                if not key.startswith("__suffix__:")
            ),
            default=0.0,
        )
        if ppr_scores.size > 0
        else 0.0
    )
    domain_scores: dict[str, float] = {}
    for cand in unique_cands:
        raw = float(ppr_scores[node_id[cand]])
        if max_s > 1e-18 and raw > 0.0:
            domain_scores[cand] = min(1.0, max(0.0, raw / max_s))
        else:
            domain_scores[cand] = 0.0

    return LensScoreResult(
        domain_scores=domain_scores,
        matched_lenses=matched_map,
        demoted_domains=demoted,
        indie_boost=indie_boost,
    )


class TrustLensStore:
    """Thread-safe local persistence store for built-in and custom shareable Trust Lenses."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._lenses: dict[str, TrustLens] = {}
        self._order: list[str] = []
        self._load_unlocked()

    def _init_builtins_unlocked(self) -> None:
        self._lenses = {lens.id: copy.deepcopy(lens) for lens in _BUILTIN_LENSES}
        self._order = [lens.id for lens in _BUILTIN_LENSES]

    def _load_unlocked(self) -> None:
        self._init_builtins_unlocked()
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return

        overrides = raw.get("overrides", {})
        if isinstance(overrides, dict):
            for lid, cfg in overrides.items():
                if lid in _BUILTIN_IDS and isinstance(cfg, dict):
                    lens = self._lenses[lid]
                    if "enabled" in cfg:
                        lens.enabled = bool(cfg["enabled"])
                    if "weight" in cfg:
                        try:
                            lens.weight = _clamp_weight(float(cfg["weight"]))
                        except (TypeError, ValueError):
                            pass

        custom = raw.get("custom", [])
        if isinstance(custom, list):
            for item in custom[:_MAX_CUSTOM_LENSES]:
                if not isinstance(item, dict):
                    continue
                try:
                    lens = self._parse_custom_lens(item)
                except ValueError:
                    continue
                if lens.id in _BUILTIN_IDS:
                    continue
                if lens.id not in self._lenses:
                    self._order.append(lens.id)
                self._lenses[lens.id] = lens

    def _save_unlocked(self) -> None:
        if self._path is None:
            return
        overrides = {
            lid: {"enabled": bool(self._lenses[lid].enabled), "weight": float(self._lenses[lid].weight)}
            for lid in self._order
            if lid in _BUILTIN_IDS
        }
        custom = [
            self._lenses[lid].to_dict()
            for lid in self._order
            if lid not in _BUILTIN_IDS
        ]
        payload = {"format": LENS_FORMAT, "overrides": overrides, "custom": custom}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    @staticmethod
    def _parse_custom_lens(payload: dict[str, Any], *, default_enabled: bool | None = None) -> TrustLens:
        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Trust lens must include a non-empty `name`")
        name = raw_name.strip()[:80]
        raw_id = payload.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            lens_id = _slugify(raw_id)
        else:
            lens_id = _slugify(name)
        if lens_id in _BUILTIN_IDS:
            raise ValueError(f"Cannot overwrite built-in lens ID `{lens_id}`")

        raw_domains = payload.get("domains") or []
        raw_suffixes = payload.get("suffixes") or []
        if not isinstance(raw_domains, list) or not isinstance(raw_suffixes, list):
            raise ValueError("Trust lens `domains` and `suffixes` must be lists")
        domains = sanitize_domains([str(d) for d in raw_domains])
        suffixes = sanitize_suffixes([str(s) for s in raw_suffixes])
        if not domains and not suffixes:
            raise ValueError("Trust lens must contain at least one valid domain or suffix")

        raw_demote = payload.get("demote_domains") or []
        demote = sanitize_domains([str(d) for d in raw_demote]) if isinstance(raw_demote, list) else []
        desc = str(payload.get("description", "") or "").strip()[:240]
        author = str(payload.get("author", "Community") or "Community").strip()[:80]
        enabled = (
            bool(default_enabled)
            if default_enabled is not None
            else bool(payload.get("enabled", True))
        )
        try:
            weight = _clamp_weight(float(payload.get("weight", 1.0)))
        except (TypeError, ValueError):
            weight = 1.0
        prefer_indie = bool(payload.get("prefer_indie", False))

        return TrustLens(
            id=lens_id,
            name=name,
            description=desc or "Custom shareable Trust Lens",
            author=author,
            builtin=False,
            enabled=enabled,
            weight=weight,
            domains=domains,
            suffixes=suffixes,
            prefer_indie=prefer_indie,
            demote_domains=demote,
        )

    def list_lenses(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(self._lenses[lid].to_dict()) for lid in self._order]

    def get_active_lenses(self, override_ids: Sequence[str] | None = None) -> list[TrustLens]:
        with self._lock:
            if override_ids is not None:
                selected: list[TrustLens] = []
                seen: set[str] = set()
                for raw_id in override_ids:
                    lid = str(raw_id or "").strip().lower()
                    if not lid or lid in seen:
                        continue
                    lens = self._lenses.get(lid)
                    if lens is None:
                        raise ValueError(f"Unknown trust lens: {lid}")
                    seen.add(lid)
                    selected.append(copy.deepcopy(lens))
                return selected
            return [
                copy.deepcopy(self._lenses[lid])
                for lid in self._order
                if self._lenses[lid].enabled
            ]

    def update_lens(
        self,
        lens_id: str,
        *,
        enabled: bool | None = None,
        weight: float | None = None,
    ) -> list[dict[str, Any]]:
        lid = str(lens_id or "").strip().lower()
        with self._lock:
            lens = self._lenses.get(lid)
            if lens is None:
                raise ValueError(f"Unknown trust lens: {lid}")
            if enabled is not None:
                lens.enabled = bool(enabled)
            if weight is not None:
                lens.weight = _clamp_weight(float(weight))
            self._save_unlocked()
            return [copy.deepcopy(self._lenses[k].to_dict()) for k in self._order]

    def create_custom_lens(
        self,
        name: str,
        *,
        domains: Sequence[str],
        description: str = "",
        suffixes: Sequence[str] = (),
        prefer_indie: bool = False,
        demote_domains: Sequence[str] = (),
        weight: float = 1.0,
        author: str = "You",
        enabled: bool = True,
        lens_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": LENS_FORMAT,
            "name": name,
            "description": description,
            "author": author,
            "weight": weight,
            "domains": list(domains),
            "suffixes": list(suffixes),
            "prefer_indie": prefer_indie,
            "demote_domains": list(demote_domains),
            "enabled": enabled,
        }
        if lens_id is not None:
            payload["id"] = lens_id
        return self.import_lens(payload)

    def import_lens(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Imported lens must be a JSON object")
        fmt = payload.get("format")
        if fmt is not None and fmt != LENS_FORMAT:
            raise ValueError(f"Unsupported lens format: {fmt!r} (expected {LENS_FORMAT!r})")

        lens = self._parse_custom_lens(
            payload,
            default_enabled=bool(payload.get("enabled", True)),
        )
        with self._lock:
            custom_count = sum(1 for lid in self._order if lid not in _BUILTIN_IDS)
            if lens.id not in self._lenses and custom_count >= _MAX_CUSTOM_LENSES:
                raise ValueError(f"Custom lens limit reached (max {_MAX_CUSTOM_LENSES})")
            if lens.id not in self._lenses:
                self._order.append(lens.id)
            self._lenses[lens.id] = lens
            self._save_unlocked()
            return copy.deepcopy(lens.to_dict())

    def export_lens(
        self,
        lens_id: str | None = None,
        *,
        bookmarks: Sequence[str] = (),
    ) -> dict[str, Any]:
        clean_id = (lens_id or "").strip().lower()
        if not clean_id or clean_id == "personal":
            cleaned_bm = sanitize_domains(bookmarks)
            return {
                "format": LENS_FORMAT,
                "id": "personal-trusted",
                "name": "Personal Trusted Sites",
                "description": "Exported personal trusted domains from Meridian.",
                "author": "You",
                "weight": 1.5,
                "domains": cleaned_bm,
                "suffixes": [],
                "prefer_indie": False,
                "demote_domains": [],
            }
        with self._lock:
            lens = self._lenses.get(clean_id)
            if lens is None:
                raise ValueError(f"Unknown trust lens: {clean_id}")
            return lens.to_export_dict()

    def delete_lens(self, lens_id: str) -> list[dict[str, Any]]:
        lid = str(lens_id or "").strip().lower()
        if lid in _BUILTIN_IDS:
            raise ValueError("Built-in trust lenses cannot be deleted")
        with self._lock:
            if lid not in self._lenses:
                raise ValueError(f"Unknown trust lens: {lid}")
            del self._lenses[lid]
            self._order = [k for k in self._order if k != lid]
            self._save_unlocked()
            return [copy.deepcopy(self._lenses[k].to_dict()) for k in self._order]
