"""Helpers shared by the live harnesses: a fixed turn sample and catalogues at
any size that are identical to the offline replay's (same CRC seeds)."""
from __future__ import annotations

import zlib

import numpy as np

from .eval import Universe, sample_distractors
from .schema import api_name


def sample_turns(turns, n: int, seed: int = 20261129):
    """Deterministic sample of n turns (ordered as in BFCL)."""
    if not n or n >= len(turns):
        return list(turns)
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(turns), size=n, replace=False))
    return [turns[i] for i in idx]


def catalogue_ids(u: Universe, entry_turns, eid: str, size, seed: int, regime: str = "uniform") -> list[str]:
    native_full = list(dict.fromkeys(x for t in entry_turns for x in t.catalogue + t.missing))
    if size == "native":
        return native_full
    n_extra = max(0, int(size) - len(native_full))
    rng = np.random.default_rng(zlib.crc32(f"{eid}|{size}|{seed}|{regime}".encode()))
    return native_full + sample_distractors(u, native_full, n_extra, regime, rng)


def unique_api_names(u: Universe, ids: list[str]) -> dict[str, str]:
    """tool id -> API-safe unique name. Native (multi-turn) names are kept as-is;
    distractors are sanitised and suffixed on collision."""
    out, used = {}, set()
    for tid in sorted(ids, key=lambda x: x.startswith("st:")):  # native first
        base = api_name(u.tools[u.index[tid]].name)
        name, k = base, 2
        while name in used:
            name = f"{base[:60]}_{k}"
            k += 1
        used.add(name)
        out[tid] = name
    return out
