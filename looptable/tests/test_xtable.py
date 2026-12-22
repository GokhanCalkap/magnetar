"""CPU tests for looptable/xtable.py: the external table on a tiny random Qwen3-MoE (the authors' fork).

Run in the Loopie environment (scripts/loopie/test.sh); skipped in the Ouro environment (transformers 4.x).
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("needs the Loopie environment (transformers fork 5.x)", allow_module_level=True)

from looptable import loopie, xtable  # noqa: E402
from looptable.table import NgramTable  # noqa: E402

from test_loopie import tiny  # noqa: E402

V, H = 128, 64


@pytest.fixture(autouse=True)
def sdpa():
    loopie.patch_attention(True)
    yield
    loopie.patch_attention(False)


def canon():
    return torch.arange(V) % 50 + 1  # a toy canonical map with collisions


def make(model, site="layer", layer=1, rows=97, out_std=0.0, gate_bias=-4.0, store_kind="vram", tmp_path=None,
         prefetch=False):
    h = xtable.Hasher(canon(), rows=rows, heads=2, seed=3)
    torch.manual_seed(4)
    head = xtable.TableHead(H, h.n_tables, dim=8, gate_bias=gate_bias)
    if out_std:
        head.out.weight.data.normal_(0, out_std)
    r = xtable.init_rows(h.total_rows, 8, seed=1).to(torch.bfloat16)
    if store_kind == "vram":
        store = xtable.GPUStore(r, device="cpu")
    elif store_kind == "ram":
        store = xtable.RAMStore(r, device="cpu")
    else:
        p = str(tmp_path / "rows.bin")
        xtable.write_row_file(p, r)
        store = xtable.FileStore(p, dim=8, device="cpu", pread_max=4)
    return xtable.LoopieTable(model, h, head, layer=layer, site=site, store=store, prefetch=prefetch)


def test_hasher_equals_first_round_table():
    c = canon()
    h = xtable.Hasher(c, rows=211, heads=3, seed=7)
    t = NgramTable(c, hidden=H, rows=211, heads=3, seed=7, dim=8)
    ids = torch.randint(0, V, (2, 15))
    assert torch.equal(h.indices(ids), t.indices(ids))
    assert h.total_rows == t.emb.weight.shape[0]


@torch.no_grad()
@pytest.mark.parametrize("site", ["layer", "moe"])
def test_untrained_table_leaves_logits_unchanged(site):
    model = tiny()
    ids = torch.randint(0, V, (2, 12))
    base = loopie.logits(model, ids)
    att = make(model, site=site)
    out = loopie.logits(model, ids)
    assert att.calls == (1 if site == "layer" else 2)  # the MoE block runs on both passes of the layer
    assert torch.equal(base, out)


@torch.no_grad()
@pytest.mark.parametrize("site", ["layer", "moe"])
def test_disabled_table_restores_base(site):
    model = tiny()
    ids = torch.randint(0, V, (2, 12))
    base = loopie.logits(model, ids)
    att = make(model, site=site, out_std=0.5, gate_bias=0.0)
    changed = loopie.logits(model, ids)
    assert (changed - base).abs().max() > 1e-3
    att.enabled = False
    assert torch.equal(loopie.logits(model, ids), base)
    att.enabled = True
    att.remove()
    assert torch.equal(loopie.logits(model, ids), base)


@torch.no_grad()
@pytest.mark.parametrize("site", ["layer", "moe"])
@pytest.mark.parametrize("prefetch", [False, True])
def test_cached_generation_equals_recompute(site, prefetch):
    model = tiny()
    cfg = model.config
    ids = torch.randint(0, V, (1, 12))
    make(model, site=site, out_std=0.5, gate_bias=0.0, prefetch=prefetch)
    full = loopie.logits(model, ids)
    cache = loopie.LoopKV(cfg.num_hidden_layers, 1, 16, cfg.num_key_value_heads, cfg.head_dim, "cpu", torch.float32)
    with loopie.use_cache_for(cache):
        parts = [loopie.logits(model, ids[:, :5], 0)]
        for t in range(5, 12):
            parts.append(loopie.logits(model, ids[:, t:t + 1], t))
    assert torch.allclose(full, torch.cat(parts, 1), atol=1e-4)
    # a fresh forward after cached generation resets the context (no stale n-grams)
    assert torch.allclose(loopie.logits(model, ids), full, atol=1e-6)


@torch.no_grad()
@pytest.mark.parametrize("kind", ["ram", "ssd"])
def test_stores_agree(kind, tmp_path):
    model = tiny()
    ids = torch.randint(0, V, (2, 12))
    a = make(model, out_std=0.5, gate_bias=0.0)
    ref = loopie.logits(model, ids)
    a.remove()
    b = make(model, out_std=0.5, gate_bias=0.0, store_kind=kind, tmp_path=tmp_path)
    assert torch.equal(loopie.logits(model, ids), ref)
    if kind == "ssd":
        b.store.drop_cache()
        one = torch.tensor([[3, 7]])
        assert torch.equal(b.store.fetch(one), a.store.rows[one])  # pread path (2 rows <= pread_max)
        many = torch.randint(0, b.hasher.total_rows, (3, 5))
        assert torch.equal(b.store.fetch(many), a.store.rows[many])  # memory-mapped path


def test_training_updates_only_touched_rows_and_gradient_flows_with_checkpointing():
    model = tiny()
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    h = xtable.Hasher(canon(), rows=97, heads=2, seed=3)
    head = xtable.TableHead(H, h.n_tables, dim=8, gate_bias=-4.0)
    tr = xtable.TrainRows(h.total_rows, 8, seed=1)
    before = tr.rows.clone()
    st = {}

    def rows_fn(idx_cpu, idx_dev):
        uniq, inv = torch.unique(idx_cpu, return_inverse=True)
        leaf = tr.gather(uniq).requires_grad_(True)
        st["uniq"], st["leaf"] = uniq, leaf
        return leaf[inv]

    att = xtable.LoopieTable(model, h, head, layer=0, site="layer", rows_fn=rows_fn)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    ids = torch.randint(0, V, (2, 10))
    for step in range(2):
        lg = loopie.logits(model, ids)
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, V).float(), ids[:, 1:].reshape(-1))
        loss.backward()
        assert head.out.weight.grad.abs().sum() > 0
        if step == 1:  # once out != 0, the rows get a gradient too
            assert st["leaf"].grad.abs().sum() > 0
        if st["leaf"].grad is not None:
            tr.adagrad(st["uniq"], st["leaf"].grad, lr=0.1)
        opt.step()
        opt.zero_grad()
    touched = torch.zeros(h.total_rows, dtype=torch.bool)
    touched[h.indices(ids).unique()] = True
    changed = (tr.rows != before).any(1)
    assert changed.any() and not (changed & ~touched).any()
    for p in model.parameters():
        assert p.grad is None  # the model stays frozen
    att.remove()


class _Tok:
    """A toy tokenizer: one token per character (ids below the tiny model's vocabulary)."""

    def __call__(self, text, add_special_tokens=False):
        class R:
            pass

        r = R()
        r.input_ids = [ord(ch) % 100 + 1 for ch in text]
        return r


@torch.no_grad()
def test_scoring_helpers_on_cpu():
    from looptable import xrun

    model = tiny()
    tok = _Tok()
    ps = [{"domain": "text", "ids": list(range(1, 20))}, {"domain": "code", "ids": list(range(5, 12))},
          {"domain": "text", "ids": list(range(30, 36))}]
    nll = xrun.passage_nll(model, ps, batch=2, eos=0)
    # the same passages one at a time (no padding) give the same NLL: right padding cannot change earlier positions
    single = [xrun.passage_nll(model, [p], batch=1, eos=0)[0] for p in ps]
    for a, b in zip(nll, single):
        assert a[1] == b[1] and abs(a[0] - b[0]) < 1e-3
    s = xrun.summarize_nll(ps, nll)
    assert s["text"]["tokens"] == 18 + 5 and s["code"]["tokens"] == 6
    arc = [{"question": "q?", "choices": {"text": ["aa", "bbb", "c"], "label": ["A", "B", "C"]}, "answerKey": "B"}]
    mm = [{"subject": "x_y", "question": "q", "choices": ["a", "b", "c", "d"], "answer": 2}]
    items = xrun.arc_items(arc) + xrun.mmlu_items(mm)
    assert items[0]["gold"] == 1 and items[1]["gold"] == 2 and items[1]["continuations"][0] == " A"
    out = xrun.choice_loglik(model, tok, items, batch=3, eos=0)
    assert len(out) == 2 and all(0 <= o["raw"] < len(it["continuations"]) for o, it in zip(out, items))
    # scores do not depend on the batch layout beyond float noise
    out1 = xrun.choice_loglik(model, tok, items, batch=1, eos=0)
    assert [o["raw"] for o in out] == [o["raw"] for o in out1]
