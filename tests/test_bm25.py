import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsr.bm25 import Catalogue, TermMatrix, TokenizerConfig, rank_of, tokenize  # noqa: E402


def test_tokenize_splits_identifiers():
    assert tokenize("pressBrakePedal get_user_id") == ["press", "brake", "pedal", "get", "user", "id"]
    assert tokenize("HTTPServer") == ["http", "server"]
    assert tokenize("pressBrakePedal", TokenizerConfig(split_identifiers=False)) == ["pressbrakepedal"]


def test_bm25_matches_hand_computation():
    docs = [["send", "message"], ["delete", "message", "message"], ["post", "tweet"]]
    tm = TermMatrix(docs)
    cat = Catalogue(tm, np.arange(3))
    s = cat.scores(tm.query_ids(["message"]), k1=1.2, b=0.75)
    n, df, avgdl = 3, 2, 7 / 3
    idf = math.log1p((n - df + 0.5) / (df + 0.5))
    exp0 = idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / avgdl))
    exp1 = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / avgdl))
    assert np.allclose(s, [exp0, exp1, 0.0], atol=1e-5)
    assert rank_of(s, 1) == 1 and rank_of(s, 2) > 10**6  # zero score = not retrieved


def test_inactive_rows_never_rank():
    tm = TermMatrix([["a"], ["a"], ["b"]])
    cat = Catalogue(tm, np.arange(3))
    s = cat.scores(tm.query_ids(["a"]), active=np.array([True, False, True]))
    assert s[1] < 0 and rank_of(s, 0) == 1
