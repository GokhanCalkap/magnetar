import torch
from torch import nn

from looptable.table import NgramTable, TableAttachment, canonical_map, distinct_primes_below


class FakeTok:
    all_special_ids = [0]

    def __init__(self):
        self.vocab = {"<eos>": 0, "Ġhello": 1, "hello": 2, "ĠHello": 3, "Ġworld": 4, "!": 5}

    def get_vocab(self):
        return dict(self.vocab)

    def convert_tokens_to_string(self, toks):
        return "".join(toks).replace("Ġ", " ")


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, h, current_ut=0, **kw):
        return h + torch.tanh(self.lin(h))


class Inner(nn.Module):
    def __init__(self, vocab, d, n_layers, loops):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([Layer(d) for _ in range(n_layers)])
        self.loops = loops

    def forward(self, input_ids=None, past_key_values=None, **kw):
        h = self.emb(input_ids)
        for ut in range(self.loops):
            for layer in self.layers:
                h = layer(h, current_ut=ut)
        return h


class FakeLoopLM(nn.Module):
    def __init__(self, vocab=6, d=16, n_layers=4, loops=3):
        super().__init__()
        self.model = Inner(vocab, d, n_layers, loops)
        self.head = nn.Linear(d, vocab)

    def forward(self, input_ids):
        return self.head(self.model(input_ids=input_ids))


def make_table(d=16, seed=0):
    canon = canonical_map(FakeTok())
    return NgramTable(canon, hidden=d, heads=2, rows=1009, dim=8, seed=seed)


def test_canonical_map_merges_case_and_space():
    canon = canonical_map(FakeTok())
    assert canon[0] == 0
    assert canon[1] == canon[2] == canon[3]
    assert len({int(canon[i]) for i in (1, 4, 5)}) == 3


def test_primes_distinct():
    ps = distinct_primes_below(1000, 4)
    assert ps == [997, 991, 983, 977]


def test_hash_deterministic_and_in_range():
    t1, t2 = make_table(seed=3), make_table(seed=3)
    ids = torch.tensor([[1, 4, 5, 2, 4, 5]])
    a, b = t1.indices(ids), t2.indices(ids)
    assert torch.equal(a, b)
    assert a.shape == (1, 6, t1.n_tables)
    total = int(t1.primes.sum())
    assert int(a.min()) >= 0 and int(a.max()) < total
    for t in range(t1.n_tables):
        lo = int(t1.offsets[t])
        assert int(a[..., t].min()) >= lo and int(a[..., t].max()) < lo + int(t1.primes[t])


def test_same_ngram_same_row_and_case_insensitive():
    t = make_table()
    # positions 2 and 5 both end the 3-gram (hello, world, !) once canonicalised
    ids = torch.tensor([[1, 4, 5, 3, 4, 5]])
    idx = t.indices(ids)
    assert torch.equal(idx[0, 2], idx[0, 5])


def test_incremental_indices_match_full():
    t = make_table()
    ids = torch.tensor([[1, 4, 5, 2, 4, 5, 1]])
    full = t.indices(ids)
    for s in range(1, ids.shape[1]):
        assert torch.equal(t.indices(ids[:, : s + 1])[:, -1], full[:, s])


def test_left_padding_equals_boundary():
    t = make_table()
    a = t.indices(torch.tensor([[1, 4, 5]]))
    b = t.indices(torch.tensor([[0, 0, 1, 4, 5]]))[:, 2:]
    assert torch.equal(a, b)


def test_zero_init_leaves_model_unchanged_and_off_restores():
    torch.manual_seed(0)
    model = FakeLoopLM()
    ids = torch.tensor([[1, 4, 5, 2, 4]])
    base = model(ids)
    att = TableAttachment(model, make_table(), layer=1)
    with torch.no_grad():
        assert torch.equal(model(ids), base)
        nn.init.normal_(att.table.out.weight, std=0.5)
        changed = model(ids)
    assert not torch.allclose(changed, base)
    att.enabled = False
    with torch.no_grad():
        assert torch.equal(model(ids), base)
    att.enabled = True
    att.remove()
    with torch.no_grad():
        assert torch.equal(model(ids), base)


def test_every_loop_vs_first_loop_only():
    model = FakeLoopLM(loops=3)
    ids = torch.tensor([[1, 4, 5]])
    att = TableAttachment(model, make_table(), layer=2)
    with torch.no_grad():
        model(ids)
    assert att.calls == 3
    att.remove()
    att = TableAttachment(model, make_table(), layer=2, first_loop_only=True)
    with torch.no_grad():
        model(ids)
    assert att.calls == 1


def test_gradients_reach_table_only():
    model = FakeLoopLM()
    for p in model.parameters():
        p.requires_grad_(False)
    table = make_table()
    att = TableAttachment(model, table, layer=1)
    ids = torch.tensor([[1, 4, 5, 2, 4]])
    nn.init.normal_(table.out.weight, std=0.1)
    model(ids).sum().backward()
    assert table.emb.weight.grad is not None and table.emb.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    att.remove()


def test_loop_cache_preallocated_equals_concat():
    from looptable.generate import LoopCache
    a, b = LoopCache(), LoopCache(capacity=7)
    for n in (4, 1, 1, 1):
        for layer in (0, 1, 5):
            k = torch.randn(2, 3, n, 4)
            v = torch.randn(2, 3, n, 4)
            ka, va = a.update(k, v, layer)
            kb, vb = b.update(k, v, layer)
            assert torch.equal(ka, kb) and torch.equal(va, vb)
    assert a.get_seq_length() == b.get_seq_length() == 7


def test_seen_ngrams_exact_and_incremental():
    from looptable.table import SeenNgrams
    canon = canonical_map(FakeTok())
    seen = SeenNgrams.from_sequences(canon, [[1, 4, 5]], orders=(2, 3))
    # (hello, world, !) seen; "Hello" and " hello" share the canonical id of "hello"
    ids = torch.tensor([[3, 4, 5, 5, 4]])
    act = seen.active(ids)
    # pos0: 2-gram (start, hello) seen; pos1: (hello, world) seen; pos2: (world, !) seen;
    # pos3: (!, !) not seen; pos4: (!, world) not seen
    assert act.tolist() == [[True, True, True, False, False]]
    tri = seen.with_orders((3,))
    # 3-grams: pos0 (start, start, hello) seen, pos1 (start, hello, world) seen, pos2 (hello, world, !) seen
    assert tri.active(ids).tolist() == [[True, True, True, False, False]]
    ids2 = torch.tensor([[4, 5, 1]])
    # pos0 2-gram (start, world) not seen; pos1 (world, !) seen, 3-gram (start, world, !) not seen
    assert seen.active(ids2).tolist() == [[False, True, False]]
    assert tri.active(ids2).tolist() == [[False, False, False]]
    full = seen.active(torch.tensor([[1, 4, 5, 2, 4, 5, 1]]))
    for s in range(1, 7):
        assert seen.active(torch.tensor([[1, 4, 5, 2, 4, 5, 1]])[:, : s + 1])[0, -1] == full[0, s]


def test_mask_zeroes_unseen_positions_with_cache_style_calls():
    from looptable.table import SeenNgrams

    class Past:
        def __init__(self, n):
            self.n = n

        def get_seq_length(self):
            return self.n

    torch.manual_seed(0)
    model = FakeLoopLM()
    table = make_table()
    nn.init.normal_(table.out.weight, std=0.5)
    att = TableAttachment(model, table, layer=1)
    att.mask = SeenNgrams.from_sequences(table.canon, [[1, 4, 5]])
    ids = torch.tensor([[1, 4, 5, 5, 4]])
    with torch.no_grad():
        model(ids)
    assert att.act.tolist() == [[True, True, True, False, False]]
    # incremental: prefix then one token at a time, act must match the full-sequence mask
    with torch.no_grad():
        model.model(input_ids=ids[:, :3], past_key_values=None)
        for s in range(3, 5):
            model.model(input_ids=ids[:, s:s + 1], past_key_values=Past(s))
            assert att.act[0, -1] == torch.tensor([True, True, True, False, False])[s]
    # all positions masked -> exactly the base model
    att.mask = SeenNgrams.from_sequences(table.canon, [[5, 5, 5]], orders=(3,))
    ids3 = torch.tensor([[1, 4, 2]])
    with torch.no_grad():
        masked = model(ids3)
        att.enabled = False
        base = model(ids3)
    assert torch.equal(masked, base)
    att.remove()
