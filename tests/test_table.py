"""CPU tests of the table: the hash (numpy only) and the read head (needs torch, skipped without it)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from table.hasher import DEAD, Hasher, is_prime  # noqa: E402

VOCAB = 50


def hasher(**kw):
    return Hasher(list(range(VOCAB)), 0, rows_per_head=64, **kw)


def test_columns_use_disjoint_prime_sized_row_ranges():
    h = hasher()
    assert h.n_cols == 12 and len(set(h.primes)) == 12 and all(is_prime(p) and p >= 64 for p in h.primes)
    ids = h.ids(np.random.default_rng(0).integers(0, VOCAB, (4, 200)))
    for c in range(h.n_cols):
        assert ids[..., c].min() >= h.offsets[c] and ids[..., c].max() < h.offsets[c] + h.primes[c]
    assert ids.max() < h.total_rows


def test_key_depends_only_on_the_last_n_tokens():
    h = hasher()
    a, b = np.array([[1, 2, 3, 4, 5, 6]]), np.array([[9, 8, 3, 4, 5, 6]])
    assert (h.ids(a)[0, -1] == h.ids(b)[0, -1]).all()            # same last four tokens
    c = np.array([[1, 2, 9, 4, 5, 6]])                           # only the 4-gram differs
    same = h.ids(a)[0, -1] == h.ids(c)[0, -1]
    assert same[:8].all() and not same[8:].all()


def test_window_with_history_equals_the_full_sequence():
    h = hasher()
    t = np.random.default_rng(1).integers(0, VOCAB, (1, 30))
    assert (h.ids(t)[:, 10:] == h.ids(t[:, 10:], prev=t[:, 7:10])).all()
    assert (h.ids(t) == h.ids(t, prev=np.full((1, 3), DEAD))).all()


def test_unigram_control_ignores_context():
    h = hasher(context=False)
    ids = h.ids(np.array([[1, 2, 3, 7, 5, 6, 4, 7]]))
    assert (ids[0, 3] == ids[0, 7]).all()


def test_save_and_load(tmp_path):
    h = hasher()
    h.save(str(tmp_path / "h.json"))
    assert Hasher.load(str(tmp_path / "h.json")).state() == h.state()


def test_untrained_head_adds_nothing():
    torch = pytest.importorskip("torch")
    from table.module import TableHead
    head = TableHead(16, 12, dim=8, conv_kernel=1)
    out = head(torch.randn(2, 5, 16), torch.randn(2, 5, 12, 8))
    out = out[0] if isinstance(out, tuple) else out
    assert float(out.abs().max()) == 0.0


def test_row_update_touches_only_the_rows_read():
    torch = pytest.importorskip("torch")
    from table.module import TrainRows
    r = TrainRows(20, 4, seed=0)
    before = r.rows.clone()
    r.adagrad(torch.tensor([3, 7]), torch.ones(2, 4), lr=0.1)
    changed = (r.rows != before).any(1).nonzero().flatten().tolist()
    assert changed == [3, 7]
