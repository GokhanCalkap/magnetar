"""Loopie-6B-A0.6B-preview in 4 bits, for LoopTable's round on a looped MoE.

Loopie (zitian-gao/Loopie-6B-A0.6B-preview, MIT) is a Qwen3-MoE model whose decoder layers each run twice in place;
it needs the authors' transformers fork (Apache-2.0, pinned in envs/loopie/pyproject.toml). Three things here are
our own, everything else is the fork's modelling code:

1. ``NF4Experts`` replaces the fork's ``Qwen3MoeExperts``. The fork stores each layer's 128 experts as fused 3D
   tensors, which the standard bitsandbytes path does not quantize. Here each layer's ``gate_up_proj`` [E, 2I, H]
   and ``down_proj`` [E, H, I] are kept in NF4 (bitsandbytes ``quantize_4bit``, block size 64, absmax in fp32) and
   dequantized to bf16 when used: only the experts a batch hits when the batch is small (generation), the whole
   layer otherwise (scoring and training), followed by a grouped matrix multiply.
2. Attention runs through PyTorch's scaled_dot_product_attention instead of the fork's eager path (same maths,
   less memory). It supports causal attention without padding only: callers never pass an attention mask and use
   right padding where lengths differ (padding at the end cannot change earlier positions).
3. ``LoopKV`` is a KV cache for the in-layer loop. The fork's attention calls ``past_key_values.update`` twice per
   layer with the same layer index, so a standard cache would mix the keys of the two passes. ``LoopKV`` keeps one
   slot per (layer, pass); the pass is the parity of the call count, which is exact because every forward calls
   each layer's attention exactly twice. It is handed to the attention modules through ``use_cache_for`` rather
   than through the model's ``past_key_values`` argument, so the fork's mask code never sees it.

Attention, embeddings, norms, routers and the output layer stay in bf16.
"""

from __future__ import annotations

import contextlib
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = 64

_STATE: dict = {"cache": None}


def _mq():
    from transformers.models.qwen3_moe import modeling_qwen3_moe as mq

    return mq


# ---------------------------------------------------------------------------------------------------------------
# 4-bit experts
# ---------------------------------------------------------------------------------------------------------------


class NF4Experts(nn.Module):
    """A layer's experts in NF4; same call signature as the fork's ``Qwen3MoeExperts``."""

    def __init__(self, num_experts: int, hidden: int, inter: int, small_pairs: int = 64):
        super().__init__()
        self.num_experts, self.hidden, self.inter = num_experts, hidden, inter
        self.small_pairs = small_pairs  # token-expert pairs up to which only the hit experts are dequantized
        e = num_experts
        self.register_buffer("gu_q", torch.empty(e, 2 * inter * hidden // 2, dtype=torch.uint8))
        self.register_buffer("gu_absmax", torch.empty(e, 2 * inter * hidden // BLOCK, dtype=torch.float32))
        self.register_buffer("dn_q", torch.empty(e, hidden * inter // 2, dtype=torch.uint8))
        self.register_buffer("dn_absmax", torch.empty(e, hidden * inter // BLOCK, dtype=torch.float32))
        self.register_buffer("code", torch.empty(16, dtype=torch.float32))

    @torch.no_grad()
    def set_weights(self, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        """Quantize bf16 weights gate_up [E, 2I, H] and down [E, H, I] (on the module's device)."""
        import bitsandbytes.functional as bnbf

        e = self.num_experts
        for w, qn, an in ((gate_up, "gu_q", "gu_absmax"), (down, "dn_q", "dn_absmax")):
            q, st = bnbf.quantize_4bit(w.contiguous(), blocksize=BLOCK, quant_type="nf4", compress_statistics=False)
            getattr(self, qn).copy_(q.view(e, -1))
            getattr(self, an).copy_(st.absmax.view(e, -1))
            self.code.copy_(st.code)

    def _dequant(self, q: torch.Tensor, absmax: torch.Tensor, ids: torch.Tensor | None, shape2: tuple) -> torch.Tensor:
        import bitsandbytes.functional as bnbf

        if ids is not None:
            q, absmax = q[ids], absmax[ids]
        n = q.shape[0]
        st = bnbf.QuantState(
            absmax=absmax.reshape(-1),
            shape=torch.Size((n, *shape2)),
            code=self.code,
            blocksize=BLOCK,
            quant_type="nf4",
            dtype=torch.bfloat16,
        )
        return bnbf.dequantize_4bit(q.reshape(-1, 1), st)

    def dequantized(self, ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        gu = self._dequant(self.gu_q, self.gu_absmax, ids, (2 * self.inter, self.hidden))
        dn = self._dequant(self.dn_q, self.dn_absmax, ids, (self.hidden, self.inter))
        return gu, dn

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        t, h = hidden_states.shape
        k = top_k_index.shape[1]
        x = hidden_states.to(torch.bfloat16)
        if t * k <= self.small_pairs:
            hit, inv = torch.unique(top_k_index.reshape(-1), return_inverse=True)
            gu, dn = self.dequantized(hit)
            xs = x.repeat_interleave(k, dim=0).unsqueeze(-1)  # [S, H, 1], pair order (token, slot)
            g = torch.bmm(gu[inv], xs).squeeze(-1)
            gate, up = g.chunk(2, dim=-1)
            o = torch.bmm(dn[inv], (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)
            o = o.float() * top_k_weights.reshape(-1, 1).float()
            return o.view(t, k, h).sum(1).to(hidden_states.dtype)
        from transformers.integrations.moe import _grouped_linear

        gu, dn = self.dequantized(None)
        ids = top_k_index.reshape(-1)
        ids_sorted, perm = torch.sort(ids, stable=True)
        counts = torch.bincount(ids_sorted, minlength=self.num_experts)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        g = _grouped_linear(x[perm // k], gu, offs, is_transposed=False)
        gate, up = g.chunk(2, dim=-1)
        o = _grouped_linear(F.silu(gate) * up, dn, offs, is_transposed=False)
        o = o.float() * top_k_weights.reshape(-1)[perm].unsqueeze(-1).float()
        # Back to (token, slot) order and a plain sum over the k slots. (Until 2026-11-23 this was an index_add_,
        # whose float atomics on the GPU made repeated forwards differ in the last bits, which the routing then
        # amplified.) perm is a permutation, so the scatter below has no repeated index and is deterministic.
        unsorted = torch.empty_like(o)
        unsorted[perm] = o
        return unsorted.view(t, k, h).sum(1).to(hidden_states.dtype)


# ---------------------------------------------------------------------------------------------------------------
# Attention with SDPA and the loop-aware cache
# ---------------------------------------------------------------------------------------------------------------


class LoopKV:
    """Preallocated KV cache with one slot per (layer, pass) of Loopie's in-layer loop."""

    def __init__(self, n_layers: int, batch: int, max_len: int, kv_heads: int, head_dim: int, device, dtype=torch.bfloat16):
        shape = (n_layers, 2, batch, kv_heads, max_len, head_dim)
        self.k = torch.empty(shape, device=device, dtype=dtype)
        self.v = torch.empty(shape, device=device, dtype=dtype)
        self.calls = [0] * n_layers
        self.len = [[0, 0] for _ in range(n_layers)]
        self.max_len = max_len

    def update(self, k: torch.Tensor, v: torch.Tensor, layer: int):
        p = self.calls[layer] % 2
        self.calls[layer] += 1
        a = self.len[layer][p]
        b = a + k.shape[2]
        if b > self.max_len:
            raise RuntimeError(f"LoopKV full: {b} > {self.max_len}")
        self.k[layer, p, :, :, a:b] = k
        self.v[layer, p, :, :, a:b] = v
        self.len[layer][p] = b
        return self.k[layer, p, :, :, :b], self.v[layer, p, :, :, :b]

    def seq_len(self) -> int:
        return self.len[0][0]


@contextlib.contextmanager
def use_cache_for(cache: LoopKV | None):
    old = _STATE["cache"]
    _STATE["cache"] = cache
    try:
        yield
    finally:
        _STATE["cache"] = old


def _sdpa_attention_forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
    mq = _mq()
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
    cache = _STATE["cache"]
    if cache is not None:
        k, v = cache.update(k, v, self.layer_idx)
    ql, kl = q.shape[2], k.shape[2]
    if ql == 1:
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scaling, enable_gqa=True)
    elif ql == kl:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=True)
    else:
        i = torch.arange(ql, device=q.device).unsqueeze(1)
        j = torch.arange(kl, device=q.device).unsqueeze(0)
        mask = j <= (kl - ql + i)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scaling, enable_gqa=True)
    out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return self.o_proj(out), None


_ORIG = {}


def patch_attention(on: bool = True) -> None:
    """Swap the fork's attention forward for the SDPA one (on=True) or back (on=False)."""
    mq = _mq()
    if "attn" not in _ORIG:
        _ORIG["attn"] = mq.Qwen3MoeAttention.forward
    mq.Qwen3MoeAttention.forward = _sdpa_attention_forward if on else _ORIG["attn"]


# ---------------------------------------------------------------------------------------------------------------
# Building the model
# ---------------------------------------------------------------------------------------------------------------


def swap_in_nf4_experts(model) -> None:
    """Replace every MoE layer's experts by an (empty) NF4Experts on the same device as the router."""
    cfg = model.config
    for layer in model.model.layers:
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            dev = mlp.gate.weight.device
            new = NF4Experts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
            mlp.experts = new.to_empty(device=dev) if dev.type != "meta" else new.to("meta")


def nf4_from_dense(model) -> None:
    """Quantize a model whose experts are the fork's dense ``Qwen3MoeExperts`` (used by tests)."""
    cfg = model.config
    for layer in model.model.layers:
        mlp = layer.mlp
        if hasattr(mlp, "experts") and not isinstance(mlp.experts, NF4Experts):
            dev = mlp.experts.gate_up_proj.device
            gu = mlp.experts.gate_up_proj.data.to(torch.bfloat16)
            dn = mlp.experts.down_proj.data.to(torch.bfloat16)
            new = NF4Experts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size).to(dev)
            new.set_weights(gu, dn)
            mlp.experts = new


def load_loopie_nf4(path: str, device: str = "cuda", log=print):
    """Build Loopie with NF4 experts straight from the bf16 safetensors, one layer's experts at a time."""
    from safetensors import safe_open
    from transformers import AutoConfig

    mq = _mq()
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = mq.Qwen3MoeForCausalLM(cfg)
    swap_in_nf4_experts(model)
    model.to_empty(device=device)
    model.model.rotary_emb = mq.Qwen3MoeRotaryEmbedding(config=cfg, device=device)
    for p in model.parameters():  # parameters only: the NF4 absmax and code buffers must stay fp32
        p.data = p.data.to(torch.bfloat16)

    e, ii, hh = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
    index = json.load(open(os.path.join(path, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    params = dict(model.named_parameters())
    loaded = set()
    pending: dict[int, dict] = {}
    for shard in shards:
        with safe_open(os.path.join(path, shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                if ".mlp.experts." in key:
                    parts = key.split(".")  # model.layers.L.mlp.experts.X.(gate|up|down)_proj.weight
                    li, xi, kind = int(parts[2]), int(parts[5]), parts[6]
                    p = pending.setdefault(
                        li,
                        {
                            "gu": torch.empty(e, 2 * ii, hh, dtype=torch.bfloat16, device=device),
                            "dn": torch.empty(e, hh, ii, dtype=torch.bfloat16, device=device),
                            "n": 0,
                        },
                    )
                    w = f.get_tensor(key).to(device=device, dtype=torch.bfloat16)
                    if kind == "gate_proj":
                        p["gu"][xi, :ii] = w
                    elif kind == "up_proj":
                        p["gu"][xi, ii:] = w
                    elif kind == "down_proj":
                        p["dn"][xi] = w
                    else:
                        raise KeyError(key)
                    p["n"] += 1
                    if p["n"] == 3 * e:
                        model.model.layers[li].mlp.experts.set_weights(p["gu"], p["dn"])
                        del pending[li]
                else:
                    if key not in params:
                        raise KeyError(f"unexpected key {key}")
                    w = f.get_tensor(key)
                    if key in ("model.embed_tokens.weight", "lm_head.weight") and w.shape[0] > cfg.vocab_size:
                        # The checkpoint pads the vocabulary to 152,064 rows; the config (and the tokenizer) use
                        # 151,936. Keep the first vocab_size rows, as vLLM does when it cuts logits to the
                        # original vocabulary size.
                        log(f"{key}: {w.shape[0]} rows in the checkpoint, keeping the first {cfg.vocab_size}")
                        w = w[: cfg.vocab_size]
                    params[key].data.copy_(w.to(device=device, dtype=params[key].dtype))
                    loaded.add(key)
    if pending:
        raise RuntimeError(f"incomplete expert layers: {sorted(pending)}")
    missing = set(params) - loaded
    if missing:
        raise RuntimeError(f"parameters not loaded: {sorted(missing)[:10]}")
    _fix_nf4_dtypes(model)
    model.eval()
    model.requires_grad_(False)
    log(f"loaded {path} with NF4 experts in {time.time() - t0:.0f} s")
    return model


def _fix_nf4_dtypes(model) -> None:
    for m in model.modules():
        if isinstance(m, NF4Experts):
            for name in ("gu_absmax", "dn_absmax", "code"):
                b = getattr(m, name)
                if b.dtype != torch.float32:
                    raise RuntimeError(f"{name} is {b.dtype}, expected float32")


def memory_report(model) -> dict:
    nf4 = sum(b.numel() * b.element_size() for m in model.modules() if isinstance(m, NF4Experts) for b in m.buffers())
    rest = sum(p.numel() * p.element_size() for p in model.parameters())
    return {"nf4_experts_gb": nf4 / 1e9, "other_params_gb": rest / 1e9}


# ---------------------------------------------------------------------------------------------------------------
# Forward helpers
# ---------------------------------------------------------------------------------------------------------------


def logits(model, input_ids: torch.Tensor, start: int = 0) -> torch.Tensor:
    """Logits for input_ids at positions start.. (no padding; uses the active LoopKV if one is set)."""
    pos = torch.arange(start, start + input_ids.shape[1], device=input_ids.device).unsqueeze(0)
    out = model(input_ids=input_ids, position_ids=pos.expand(input_ids.shape[0], -1), use_cache=False)
    return out.logits


@torch.no_grad()
def greedy(model, prompt_ids: torch.Tensor, new_tokens: int, max_len: int | None = None, eos: int | None = None):
    """Greedy generation with LoopKV for one prompt [1, L]. Returns (ids [1, L+n], seconds for the new tokens)."""
    cfg = model.config
    L = prompt_ids.shape[1]
    cache = LoopKV(
        cfg.num_hidden_layers, 1, max_len or (L + new_tokens), cfg.num_key_value_heads, cfg.head_dim,
        prompt_ids.device,
    )
    ids = prompt_ids
    with use_cache_for(cache):
        lg = logits(model, prompt_ids, 0)[:, -1]
        torch.cuda.synchronize() if prompt_ids.is_cuda else None
        t0 = time.time()
        for _ in range(new_tokens):
            nxt = lg.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if eos is not None and int(nxt) == eos:
                break
            lg = logits(model, nxt, ids.shape[1] - 1)[:, -1]
        torch.cuda.synchronize() if prompt_ids.is_cuda else None
    return ids, time.time() - t0
