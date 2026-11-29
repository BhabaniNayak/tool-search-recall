"""Arm A: BM25 over tool text, queried with the raw user utterance of each turn."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from .bm25 import Catalogue, TermMatrix, TokenizerConfig, rank_of, tokenize
from .data import PLUMBING, Tool, Turn, load_class_tools, load_single_turn_pool, load_turns

NOT_FOUND = np.iinfo(np.int32).max


@dataclass
class Universe:
    tools: list[Tool]
    index: dict[str, int]
    class_tools: dict[str, list[Tool]]
    mt_ids: list[str]        # all multi-turn class tools (8 scored classes + extra)
    st_ids: list[str]        # single-turn distractors

    @classmethod
    def build(cls) -> "Universe":
        ct = load_class_tools()
        mt = [t for v in ct.values() for t in v]
        st = load_single_turn_pool({t.name for t in mt})
        tools = mt + st
        return cls(tools, {t.id: i for i, t in enumerate(tools)}, ct, [t.id for t in mt], [t.id for t in st])

    def matrix(self, tok: TokenizerConfig, strip_prefix: bool) -> TermMatrix:
        return TermMatrix([tokenize(t.text(strip_prefix), tok) for t in self.tools])


def sample_distractors(u: Universe, native: list[str], n: int, regime: str, rng: np.random.Generator) -> list[str]:
    """`uniform`: draw from every non-native tool. `in_domain_first`: the other BFCL
    multi-turn classes (same authoring style, same 'This tool belongs to' prefix)
    are added first, then single-turn tools. The second is the harder, more
    realistic case of one organisation's catalogue growing."""
    nat = set(native)
    if n <= 0:
        return []
    other_mt = [t for t in u.mt_ids if t not in nat]
    if regime == "uniform":
        pool = other_mt + u.st_ids
        return list(rng.choice(pool, size=min(n, len(pool)), replace=False))
    if regime == "in_domain_first":
        rng.shuffle(other_mt)
        if n <= len(other_mt):
            return other_mt[:n]
        return other_mt + list(rng.choice(u.st_ids, size=min(n - len(other_mt), len(u.st_ids)), replace=False))
    raise ValueError(regime)


def run_split(
    u: Universe, tm: TermMatrix, turns: list[Turn], sizes: list[int | str], seeds: list[int],
    regime: str, tok: TokenizerConfig, k1: float = 1.2, b: float = 0.75, tag: dict | None = None,
):
    """Yield one record per (turn, gold tool, size, seed) with its rank, plus one
    'turn' record per turn with top-1 / top-2 scores (used for miss detection)."""
    tag = tag or {}
    by_entry: dict[str, list[Turn]] = {}
    for t in turns:
        by_entry.setdefault(t.entry_id, []).append(t)
    qcache = {t.query: tm.query_ids(tokenize(t.query, tok)) for t in turns}
    for eid, ets in by_entry.items():
        native_full = list(dict.fromkeys(x for t in ets for x in t.catalogue + t.missing))
        for size in sizes:
            for seed in (seeds if size != "native" else [0]):
                n_extra = 0 if size == "native" else max(0, int(size) - len(native_full))
                rng = np.random.default_rng(zlib.crc32(f"{eid}|{size}|{seed}|{regime}".encode()))
                rows_ids = native_full + sample_distractors(u, native_full, n_extra, regime, rng)
                cat = Catalogue(tm, np.array([u.index[x] for x in rows_ids]))
                pos = {x: i for i, x in enumerate(rows_ids)}
                for t in ets:
                    active = np.ones(len(rows_ids), bool)
                    for x in native_full:
                        if x not in t.catalogue:
                            active[pos[x]] = False
                    s = cat.scores(qcache[t.query], active, k1, b)
                    top = np.sort(s[active])[::-1]
                    base = dict(tag, split=t.split, regime=regime, size=size, seed=seed, entry=eid,
                                turn=t.turn, n_cat=int(active.sum()))
                    yield dict(base, kind="turn", tool="", plumbing=False, rank=-1,
                               top1=float(top[0]), top2=float(top[1]) if len(top) > 1 else 0.0,
                               is_miss=bool(t.missing), n_gold=len(t.gold))
                    if t.missing:
                        # paired counterfactual: same query, the withheld tool put back
                        act2 = active.copy()
                        for x in t.missing:
                            act2[pos[x]] = True
                        s2 = cat.scores(qcache[t.query], act2, k1, b)
                        for x in t.missing:
                            yield dict(base, kind="miss_restored", tool=x, plumbing=x in PLUMBING,
                                       rank=rank_of(s2, pos[x]), top1=float(s2.max()), top2=0.0,
                                       is_miss=True, n_gold=len(t.gold))
                    for g in t.gold:
                        yield dict(base, kind="gold", tool=g, plumbing=g in PLUMBING,
                                   rank=rank_of(s, pos[g]), top1=float(top[0]), top2=0.0,
                                   is_miss=False, n_gold=len(t.gold))
