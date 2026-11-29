"""BM25 tool retrieval, following the public description of
Anthropic's `tool_search_tool_bm25_20251119`:

  * indexed fields: tool name, description, argument names, argument descriptions
  * ranking: Okapi BM25
  * returns: top 5 by default

Not documented by the vendor (and therefore exposed as parameters and swept in
`scripts/sensitivity.py`): tokenisation, k1, b, stop-words, stemming, field
weighting. Defaults below are the Lucene/Elasticsearch defaults (k1=1.2, b=0.75),
no stemming, no stop-words, all fields concatenated with equal weight.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NONALNUM = re.compile(r"[^A-Za-z0-9]+")

# Small, fixed English stop-word list (kept in-repo so results never depend on a
# downloaded corpus version).
STOPWORDS = frozenset(
    """a an and are as at be by can for from has have if in into is it its of on or
    such that the their then there these this to was will with which who whom you your
    i me my we our us do does did should would could please also any all""".split()
)


def _stem(tok: str) -> str:
    """Deliberately tiny suffix stripper (an S-stemmer plus -ing/-ed). Enough to test
    whether morphology matters without importing a stemming library."""
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: len(tok) - len(suf)] + rep
    return tok


@dataclass(frozen=True)
class TokenizerConfig:
    split_identifiers: bool = True  # snake_case / camelCase -> words
    stopwords: bool = False
    stem: bool = False              # tiny in-repo suffix stripper
    stemmer: str = "none"           # "snowball": Snowball English (overrides `stem`)


_SNOWBALL = None


def _snowball():
    global _SNOWBALL
    if _SNOWBALL is None:
        import snowballstemmer
        _SNOWBALL = snowballstemmer.stemmer("english")
    return _SNOWBALL


@dataclass(frozen=True)
class BM25Config:
    name: str
    tok: TokenizerConfig
    k1: float
    b: float


# Lucene defaults, no linguistic processing: the vendor documents none of these.
DEFAULT = BM25Config("default", TokenizerConfig(), 1.2, 0.75)
# Best agreement with the live tool_search_tool_bm25_20251119 on 1,001 identical
# (query, catalogue) pairs from Arm B: top-1 agreement 92.4%, top-n overlap 90.3%
# (scripts/calibrate_live.py). Headline numbers use this configuration.
CALIBRATED = BM25Config("calibrated", TokenizerConfig(stopwords=True, stemmer="snowball"), 1.2, 1.0)
CONFIGS = {c.name: c for c in (DEFAULT, CALIBRATED)}


def tokenize(text: str, cfg: TokenizerConfig = TokenizerConfig()) -> list[str]:
    if cfg.split_identifiers:
        text = _CAMEL.sub(" ", text)
    toks = [t.lower() for t in _NONALNUM.split(text) if t]
    if cfg.stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    if cfg.stemmer == "snowball":
        toks = _snowball().stemWords(toks)
    elif cfg.stem:
        toks = [_stem(t) for t in toks]
    return toks


class TermMatrix:
    """Global doc x term count matrix for every tool we may ever index. A catalogue
    is a row subset; IDF / avgdl are recomputed per catalogue, as a vendor would
    when indexing the tool list it was handed."""

    def __init__(self, docs: list[list[str]]):
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs):
            counts: dict[int, int] = {}
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i); cols.append(j); vals.append(c)
        self.vocab = vocab
        self.tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32)
        self.doclen = np.asarray(self.tf.sum(axis=1)).ravel()

    def query_ids(self, toks: list[str]) -> np.ndarray:
        # repeated query terms count once (standard for short queries)
        return np.array(sorted({self.vocab[t] for t in toks if t in self.vocab}), dtype=np.int64)


def bm25_scores(tm: TermMatrix, rows: np.ndarray, qids: np.ndarray, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """Score every row in `rows` (a catalogue) against query term ids."""
    n = len(rows)
    if len(qids) == 0 or n == 0:
        return np.zeros(n, dtype=np.float32)
    sub = tm.tf[rows][:, qids].toarray()  # n x |q|
    df = (sub > 0).sum(axis=0)
    idf = np.log1p((n - df + 0.5) / (df + 0.5))  # Lucene's non-negative BM25 IDF
    dl = tm.doclen[rows]
    avgdl = dl.mean() if dl.mean() > 0 else 1.0
    denom = sub + k1 * (1 - b + b * dl / avgdl)[:, None]
    return ((sub * (k1 + 1)) / np.where(denom == 0, 1, denom) * idf).sum(axis=1)


class Catalogue:
    """A fixed row subset, sliced once and scored for many queries."""

    def __init__(self, tm: TermMatrix, rows: np.ndarray):
        self.rows = np.asarray(rows)
        self.sub = tm.tf[self.rows].tocsc()
        self.dl = tm.doclen[self.rows]
        self.tm = tm

    def scores(self, qids: np.ndarray, active: np.ndarray | None = None, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        n_all = len(self.rows)
        act = np.ones(n_all, bool) if active is None else active
        if len(qids) == 0:
            return np.zeros(n_all, np.float32)
        m = self.sub[:, qids].toarray()
        m[~act] = 0
        n = act.sum()
        df = (m > 0).sum(axis=0)
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        avgdl = self.dl[act].mean()
        denom = m + k1 * (1 - b + b * self.dl / avgdl)[:, None]
        s = ((m * (k1 + 1)) / denom * idf).sum(axis=1)
        s[~act] = -1.0  # inactive rows can never be returned
        return s


def rank_of(scores: np.ndarray, target_pos: int) -> int:
    """1-based rank with pessimistic tie-breaking: a target tied with k others is
    ranked after all of them. Zero-score targets are 'not retrieved' (rank = inf),
    matching an empty `tool_references` result."""
    s = scores[target_pos]
    if s <= 0:
        return np.iinfo(np.int32).max
    return int((scores >= s).sum())
