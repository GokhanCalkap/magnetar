"""The real phase-1 model in PyTorch with its GGUF weights kept quantised (unit 1d).

Our GGUF is 17.6 GB; the GPU has about 11.4 GB. So the big tensors stay in their GGUF encoding and are
dequantised on the GPU only while they are used:
  - expert tensors (NVFP4 or Q8_0, 128 experts per layer): `QuantExperts`, one expert at a time, through
    `_QMatmul`, an autograd function that dequantises the weight again in backward (input gradients only; the base
    weights never get gradients). Loop-core experts (layers 6-17, 6.4 GB) are kept on the GPU; the others live in
    pinned CPU memory and are copied in per layer (`Store`, a small byte-budgeted GPU cache).
  - token embedding (Q8_0): `QuantEmbedding` dequantises only the rows of the tokens in the batch.
  - output projection (Q8_0): `quant_logits` in vocabulary chunks, also through `_QMatmul`.
  - everything else (attention, norms, gates; about 0.8 GB as Q8_0/F32) is dequantised once into dense frozen
    parameters (bf16 on the GPU, or fp32 for the CPU checks).
Values are the GGUF's exactly (same dequantisation as table/gguf_torch.py, which matches gguf-py bit for bit); the
per-expert NVFP4 `.scale` is applied to each expert's matmul output as llama.cpp does.

Layout note: a GGUF tensor with ne = [n0, n1, n2] is row-major [n2, n1, n0] with n0 the fastest; quantisation blocks
run along n0 (the input dimension of a weight), so expert e's weight is the contiguous byte slab raw[e] of shape
[rows, row_bytes].
"""
from __future__ import annotations

import gguf
import numpy as np
import torch
from torch import nn

from . import gguf_torch as gt

QT = gguf.GGMLQuantizationType
ROW_BYTES = {QT.Q8_0: (32, 34), QT.NVFP4: (64, 36)}       # (values per block, bytes per block)


_LUTS = {}


def _luts(device, dtype):
    """per (device, dtype): UE4M3 scale table [256] and a byte -> (low nibble value, high nibble value) table [256, 2]"""
    key = (str(device), dtype)
    if key not in _LUTS:
        kv = gt._NVFP4_KVALUES
        b = torch.arange(256)
        pair = torch.stack([kv[b & 0x0F], kv[b >> 4]], dim=-1)
        _LUTS[key] = (gt._UE4M3_LUT.to(device=device, dtype=dtype), pair.to(device=device, dtype=dtype))
    return _LUTS[key]


def dequant_nvfp4_fast(raw: torch.Tensor, dtype) -> torch.Tensor:
    """Same values as gguf_torch.dequant_nvfp4 (exact also in bf16: a 3-bit-mantissa scale times an E2M1 value),
    with cached tables and one gather per byte."""
    lead = raw.shape[:-1]
    b = raw.reshape(-1, 36)
    scale, pair = _luts(raw.device, dtype)
    d = scale[b[:, :4].int()].unsqueeze(-1)                                   # [n, 4, 1]
    vals = pair[b[:, 4:].reshape(-1, 4, 8).int()]                             # [n, 4, 8, 2]
    vals = vals.permute(0, 1, 3, 2).reshape(-1, 4, 16)                        # low nibbles, then high
    return (d * vals).reshape(*lead, -1)


def dequant_q8_0_fast(raw: torch.Tensor, dtype) -> torch.Tensor:
    lead = raw.shape[:-1]
    b = raw.reshape(-1, 34)
    d = b[:, :2].contiguous().view(torch.float16).float()
    q = b[:, 2:].contiguous().view(torch.int8).float()
    return (d * q).to(dtype).reshape(*lead, -1)                               # fp32 product, then one rounding


def dequant_rows(raw: torch.Tensor, qtype, dtype) -> torch.Tensor:
    """raw uint8 [rows, row_bytes] -> [rows, n] in dtype (on raw's device)."""
    if qtype == QT.Q8_0:
        return dequant_q8_0_fast(raw, dtype)
    if qtype == QT.NVFP4:
        return dequant_nvfp4_fast(raw, dtype)
    if qtype == QT.F32:
        return raw.contiguous().view(torch.float32).to(dtype)
    if qtype == QT.F16:
        return raw.contiguous().view(torch.float16).to(dtype)
    if qtype == QT.BF16:
        return gt.dequant_bf16(raw).to(dtype)
    raise NotImplementedError(qtype)


class Packed:
    """A quantised 2-D (or stacked 3-D) weight: raw bytes [*lead, rows, row_bytes], its type, its logical shape."""

    def __init__(self, t, pin: bool):
        self.qtype = t.tensor_type
        shape = tuple(int(x) for x in reversed(t.shape))                 # (..., rows, cols)
        self.shape = shape
        nb = np.ascontiguousarray(t.data).view(np.uint8)
        row_bytes = nb.size // int(np.prod(shape[:-1]))
        self.raw_cpu = torch.from_numpy(nb.reshape(*shape[:-1], row_bytes).copy())
        if pin and torch.cuda.is_available():
            self.raw_cpu = self.raw_cpu.pin_memory()
        self.nbytes = self.raw_cpu.numel()


class Store:
    """Keeps some Packed tensors on the GPU for good and copies the others in on demand, with a byte budget."""

    def __init__(self, device, budget_bytes: int):
        self.device, self.budget = torch.device(device), budget_bytes
        self.resident = {}                                  # id(packed) -> tensor on device
        self.cache = {}                                     # id(packed) -> tensor on device (streamed, LRU)
        self.order = []
        self.used = 0
        self.copied_bytes = 0

    def make_resident(self, p: Packed):
        self.resident[id(p)] = p.raw_cpu.to(self.device)
        if self.device.type != "cpu":
            p.raw_cpu = None                                # the GPU copy is the only one (saves host RAM)

    def get(self, p: Packed) -> torch.Tensor:
        k = id(p)
        if k in self.resident:
            return self.resident[k]
        if self.device.type == "cpu":
            return p.raw_cpu
        if k in self.cache:
            self.order.remove(k); self.order.append(k)
            return self.cache[k]
        while self.order and self.used + p.nbytes > self.budget:
            old = self.order.pop(0)
            self.used -= self.cache.pop(old).numel()
        t = p.raw_cpu.to(self.device, non_blocking=True)
        self.cache[k] = t; self.order.append(k); self.used += p.nbytes
        self.copied_bytes += p.nbytes
        return t


class _QMatmul(torch.autograd.Function):
    """y = x @ W^T for a quantised W given by a closure; no weight gradient; W dequantised again in backward."""

    @staticmethod
    def forward(ctx, x, wfn):
        ctx.wfn = wfn
        w = wfn()
        return x @ w.t().to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        w = ctx.wfn()
        return gy @ w.to(gy.dtype), None


class QuantExperts(nn.Module):
    """Drop-in for transformers' Inkling2LoopExperts (same forward signature and arithmetic order)."""

    def __init__(self, ref: nn.Module, gate_up: Packed, down: Packed, gu_scale, dn_scale, store: Store, dtype):
        super().__init__()
        self.num_experts = ref.num_experts
        self.act_fn = ref.act_fn
        self.gate_up, self.down, self.store, self.cdtype = gate_up, down, store, dtype
        self.gu_scale = gu_scale                            # [E] float32 on device or None
        self.dn_scale = dn_scale

    def _w(self, p: Packed, e: int):
        return lambda: dequant_rows(self.store.get(p)[e], p.qtype, self.cdtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        x_all = hidden_states.to(self.cdtype)
        for e in hit.flatten().tolist():
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = x_all[tok]
            gu = _QMatmul.apply(x, self._w(self.gate_up, e))
            if self.gu_scale is not None:
                gu = gu * self.gu_scale[e]
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate, up)
            y = _QMatmul.apply(h, self._w(self.down, e))
            if self.dn_scale is not None:
                y = y * self.dn_scale[e]
            y = y * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, y.to(torch.float32))
        return final.to(hidden_states.dtype)


class QuantEmbedding(nn.Module):
    """Normed token embedding with a Q8_0 table: only the rows of the given tokens are dequantised."""

    def __init__(self, ref: nn.Module, packed: Packed, store: Store, dtype):
        super().__init__()
        self.embed_norm = ref.embed_norm
        self.packed, self.store, self.cdtype = packed, store, dtype

    def forward(self, input_ids):
        if self.packed.raw_cpu is not None:                 # kept in host RAM: gather the rows there, copy them in
            rows = self.packed.raw_cpu[input_ids.reshape(-1).cpu()].to(self.embed_norm.weight.device)
        else:
            raw = self.store.get(self.packed)
            rows = raw[input_ids.reshape(-1).to(raw.device)]
        x = dequant_rows(rows, self.packed.qtype, self.cdtype).reshape(*input_ids.shape, -1)
        return self.embed_norm(x)


def quant_logits(h: torch.Tensor, packed: Packed, store: Store, n_vocab: int, chunk: int = 16384):
    """h [N, H] -> logits [N, n_vocab] (fp32), the output projection dequantised in vocabulary chunks."""
    raw = store.get(packed)
    outs = []
    for a in range(0, n_vocab, chunk):
        b = min(n_vocab, a + chunk)
        fn = (lambda a=a, b=b: dequant_rows(raw[a:b], packed.qtype, h.dtype))
        outs.append(_QMatmul.apply(h, fn).float())
    return torch.cat(outs, dim=-1)


def chunked_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None,
                            sinks=None, chunk=512, **kwargs):
    """transformers' Inkling eager attention (same arithmetic) computed in query chunks, so long prompts fit."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    outs = []
    for a in range(0, query.shape[2], chunk):
        b = min(query.shape[2], a + chunk)
        w = torch.matmul(query[:, :, a:b], k.transpose(2, 3)) * scaling
        if position_bias is not None:
            w = w + position_bias[:, :, a:b]
        if attention_mask is not None:
            w = w + attention_mask[:, :, a:b]
        if sinks is not None:
            w = torch.nn.functional.softmax(torch.cat([w, sinks[:, :, a:b]], dim=-1).float(), dim=-1)[..., :-1]
            w = w.to(query.dtype)
        else:
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        outs.append(torch.matmul(w, v))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


def use_chunked_attention():
    import transformers.models.inkling2_loop.modeling_inkling2_loop as mod
    mod.eager_attention_forward = chunked_eager_attention


class QModel:
    """Holds the transformers model (dense small weights) plus the quantised big ones."""

    def __init__(self, path: str, device="cuda", dtype=torch.bfloat16, resident=range(6, 16),
                 stream_budget_gb: float = 1.1, attn="eager"):
        from transformers import Inkling2LoopForCausalLM
        use_chunked_attention()
        self.device, self.dtype = torch.device(device), dtype
        r = gguf.GGUFReader(path)
        cfg = gt.config_from_gguf(r)
        cfg._attn_implementation = attn
        self.cfg = cfg
        tensors = {t.name: t for t in r.tensors}
        # built with the compute dtype as default, so the parameters the reference declares as fp32 (router,
        # loop gates, queries) stay fp32 and every other one takes the compute dtype
        old = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device("meta"):
                m = Inkling2LoopForCausalLM(cfg)
        finally:
            torch.set_default_dtype(old)
        want = {k: v.dtype for k, v in m.state_dict().items()}
        names = [n for n in want if ".mlp.experts." not in n and n not in ("model.embed_tokens.weight",
                                                                           "lm_head.weight")]
        sd, used, _ = gt.load_state_dict(r, names, cfg)
        sd = {k: v.to(device=self.device, dtype=want[k]) for k, v in sd.items()}
        m.load_state_dict(sd, strict=False, assign=True)
        self.store = Store(self.device, int(stream_budget_gb * 2**30))
        pin = self.device.type == "cuda"
        tm = m.model
        for il, layer in enumerate(tm.layers):
            keep = il in resident
            # pinned host memory is limited on Windows (about 10 GB worked): pin only the streamed loop-core layers,
            # which are read 9 times per training step (3 passes x forward, recompute, backward)
            pin_this = pin and not keep and cfg.loop_layer_index_start <= il < cfg.loop_layer_index_end
            p_gu = Packed(tensors[f"blk.{il}.ffn_gate_up_exps.weight"], pin_this)
            p_dn = Packed(tensors[f"blk.{il}.ffn_down_exps.weight"], pin_this)
            if keep:
                self.store.make_resident(p_gu); self.store.make_resident(p_dn)
            sc = lambda n: (torch.from_numpy(np.ascontiguousarray(tensors[n].data).astype(np.float32)).reshape(-1)
                            .to(self.device) if n in tensors else None)
            layer.mlp.experts = QuantExperts(layer.mlp.experts, p_gu, p_dn, sc(f"blk.{il}.ffn_gate_up_exps.scale"),
                                             sc(f"blk.{il}.ffn_down_exps.scale"), self.store, dtype)
        self.p_embd = Packed(tensors["token_embd.weight"], False)
        self.p_out = Packed(tensors["output.weight"], False)
        self.store.make_resident(self.p_out)               # the token embedding stays in host RAM (row gathers)
        tm.embed_tokens = QuantEmbedding(tm.embed_tokens, self.p_embd, self.store, dtype)
        self.n_vocab = cfg.unpadded_vocab_size
        m.lm_head = nn.Identity()                           # logits through quant_logits
        for p in m.parameters():
            p.requires_grad_(False)
        self.model = m.eval()
        self.softcap = m.logit_softcap

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """final normed hidden states [B, S, H] (the input of the output projection)."""
        out = self.model.model(input_ids=input_ids.to(self.device), use_cache=False)
        return out.last_hidden_state

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """h [N, H] -> softcapped logits [N, n_vocab] fp32, as Inkling2LoopForCausalLM computes them."""
        lg = quant_logits(h.to(self.dtype), self.p_out, self.store, self.n_vocab)
        return self.softcap(lg)
