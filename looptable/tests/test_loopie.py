"""CPU tests for looptable/loopie.py on a tiny random Qwen3-MoE built with the authors' transformers fork.

Run in the Loopie environment (scripts/loopie/test.sh); skipped in the Ouro environment (transformers 4.x).
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("needs the Loopie environment (transformers fork 5.x)", allow_module_level=True)

from transformers.models.qwen3_moe import modeling_qwen3_moe as mq  # noqa: E402

from looptable import loopie  # noqa: E402


def tiny(dtype=torch.float32, seed=0):
    cfg = mq.Qwen3MoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=8, num_experts_per_tok=2,
        norm_topk_prob=True, max_position_embeddings=128,
    )
    torch.manual_seed(seed)
    model = mq.Qwen3MoeForCausalLM(cfg).to(dtype).eval()
    return model


def test_fork_loops_twice_in_layer():
    import inspect

    src = inspect.getsource(mq.Qwen3MoeDecoderLayer.forward)
    assert "for i in range(2)" in src


@torch.no_grad()
def test_sdpa_attention_matches_fork():
    model = tiny()
    ids = torch.randint(0, 128, (2, 12))
    loopie.patch_attention(False)
    # The fork's attention always calls the eager function, which is causal only if the model builds a full mask,
    # i.e. only when the config asks for "eager". Under the default ("sdpa") no mask is built and attention is
    # bidirectional (test_fork_default_path_is_not_causal).
    model.config._attn_implementation = "eager"
    ref = model(input_ids=ids, use_cache=False).logits
    # The fork's own path with a standard cache (use_cache=True, the config default) cannot run under "eager": the
    # second pass of each layer appends its keys to the first pass's in the same cache slot, so the keys are twice
    # as long as the mask.
    with pytest.raises(RuntimeError):
        model(input_ids=ids, use_cache=True)
    loopie.patch_attention(True)
    try:
        out = loopie.logits(model, ids)
    finally:
        loopie.patch_attention(False)
    assert torch.allclose(ref, out, atol=1e-4), (ref - out).abs().max()


@torch.no_grad()
def test_fork_default_path_is_not_causal():
    model = tiny()
    assert model.config._attn_implementation == "sdpa"
    ids = torch.randint(0, 128, (1, 12))
    ids2 = ids.clone()
    ids2[0, -1] = (ids2[0, -1] + 1) % 128
    loopie.patch_attention(False)
    a = model(input_ids=ids, use_cache=False).logits
    b = model(input_ids=ids2, use_cache=False).logits
    assert (a[:, :-1] - b[:, :-1]).abs().max() > 1e-3  # earlier positions see the changed last token
    loopie.patch_attention(True)
    try:
        a = loopie.logits(model, ids)
        b = loopie.logits(model, ids2)
    finally:
        loopie.patch_attention(False)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)  # ours is causal


@torch.no_grad()
def test_loopkv_equals_recompute():
    model = tiny()
    cfg = model.config
    ids = torch.randint(0, 128, (1, 12))
    loopie.patch_attention(True)
    try:
        full = loopie.logits(model, ids)
        cache = loopie.LoopKV(cfg.num_hidden_layers, 1, 16, cfg.num_key_value_heads, cfg.head_dim, "cpu", torch.float32)
        with loopie.use_cache_for(cache):
            parts = [loopie.logits(model, ids[:, :7], 0)]
            for t in range(7, 12):
                parts.append(loopie.logits(model, ids[:, t : t + 1], t))
            parts.append(None)
        inc = torch.cat(parts[:-1], dim=1)
        assert cache.seq_len() == 12 and cache.len[0][1] == 12
    finally:
        loopie.patch_attention(False)
    assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()


@torch.no_grad()
def test_chunked_prefill_with_cache():
    # A second chunk of several tokens after a cached first chunk uses the explicit mask branch.
    model = tiny()
    cfg = model.config
    ids = torch.randint(0, 128, (1, 10))
    loopie.patch_attention(True)
    try:
        full = loopie.logits(model, ids)
        cache = loopie.LoopKV(cfg.num_hidden_layers, 1, 16, cfg.num_key_value_heads, cfg.head_dim, "cpu", torch.float32)
        with loopie.use_cache_for(cache):
            a = loopie.logits(model, ids[:, :4], 0)
            b = loopie.logits(model, ids[:, 4:], 4)
    finally:
        loopie.patch_attention(False)
    assert torch.allclose(full, torch.cat([a, b], 1), atol=1e-4)


def _nf4_or_skip(model):
    try:
        loopie.nf4_from_dense(model)
    except Exception as e:  # bitsandbytes without a CPU backend
        pytest.skip(f"NF4 not available on CPU: {e}")


@torch.no_grad()
@pytest.mark.parametrize("n_tokens", [3, 40])  # 3 tokens x 2 slots: hit-experts path; 40 x 2: grouped path
def test_nf4_experts_match_dense_on_dequantized_weights(n_tokens):
    model = tiny(torch.bfloat16)
    dense = model.model.layers[0].mlp.experts
    gu0, dn0 = dense.gate_up_proj.data.clone(), dense.down_proj.data.clone()
    _nf4_or_skip(model)
    nf4 = model.model.layers[0].mlp.experts
    gu, dn = nf4.dequantized()
    assert gu.shape == gu0.shape and dn.shape == dn0.shape
    rel = ((gu.float() - gu0.float()).norm() / gu0.float().norm()).item()
    assert rel < 0.15  # NF4 error on Gaussian weights is about 0.09
    dense.gate_up_proj.data.copy_(gu)
    dense.down_proj.data.copy_(dn)
    x = torch.randn(n_tokens, 64, dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(8)[:2] for _ in range(n_tokens)])
    w = torch.softmax(torch.randn(n_tokens, 2), -1).to(torch.bfloat16)
    ref = mq.Qwen3MoeExperts.forward.__wrapped__(dense, x, idx, w) if hasattr(
        mq.Qwen3MoeExperts.forward, "__wrapped__") else dense(x, idx, w)
    out = nf4(x, idx, w)
    assert torch.allclose(ref.float(), out.float(), atol=2e-2, rtol=2e-2), (ref.float() - out.float()).abs().max()
