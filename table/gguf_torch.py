"""Read an Inkling 2 loop GGUF (llama.cpp) into transformers' `Inkling2LoopForCausalLM`, dequantising in PyTorch.

The table is trained through the exact weights that ship, so the
PyTorch model must hold the values of our GGUF, not of the original checkpoint. This module:
  - dequantises F32, F16, BF16, Q8_0 and NVFP4 tensors in PyTorch (any device), bit-equal to gguf-py's numpy
    reference (`gguf.quants`, llama.cpp b12815);
  - maps llama.cpp tensor names and layouts back to transformers' names (the inverse of llama.cpp b12815's
    converter, `conversion/inkling2.py`, MIT);
  - builds the transformers text config from the GGUF metadata.

NVFP4 expert tensors carry a per-expert `.scale` tensor that llama.cpp multiplies into each expert's matmul output.
`load_state_dict(..., fold_expert_scale=True)` multiplies it into the expert weights instead (same function, one
rounding step different).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import gguf
import numpy as np
import torch

QT = gguf.GGMLQuantizationType

# --------------------------------------------------------------------------------------------------------------------
# dequantisation (PyTorch)

_NVFP4_KVALUES = torch.tensor(gguf.quants.NVFP4.kvalues, dtype=torch.float32)          # doubled E2M1 values
_UE4M3_LUT = torch.from_numpy(gguf.quants.NVFP4.ue4m3_to_fp32(np.arange(256, dtype=np.uint8)).astype(np.float32))


def dequant_q8_0(raw: torch.Tensor) -> torch.Tensor:
    """raw: uint8 [..., n_blocks * 34]; returns float32 [..., n_blocks * 32]."""
    lead = raw.shape[:-1]
    b = raw.reshape(-1, 34)
    d = b[:, :2].contiguous().view(torch.float16).to(torch.float32)          # [n, 1]
    q = b[:, 2:].contiguous().view(torch.int8).to(torch.float32)              # [n, 32]
    return (d * q).reshape(*lead, -1)


def dequant_nvfp4(raw: torch.Tensor) -> torch.Tensor:
    """raw: uint8 [..., n_super * 36] (4 UE4M3 sub-block scales + 32 bytes of 4-bit codes per 64 values)."""
    lead = raw.shape[:-1]
    b = raw.reshape(-1, 36)
    d = _UE4M3_LUT.to(raw.device)[b[:, :4].long()].reshape(-1, 4, 1)          # [n, 4, 1]
    qs = b[:, 4:].reshape(-1, 4, 8)
    codes = torch.cat([qs & 0x0F, qs >> 4], dim=-1).long()                   # [n, 4, 16]: low nibbles, then high
    vals = _NVFP4_KVALUES.to(raw.device)[codes]
    return (d * vals).reshape(*lead, -1)


def dequant_bf16(raw: torch.Tensor) -> torch.Tensor:
    return raw.contiguous().view(torch.int16).to(torch.int32).bitwise_left_shift(16).view(torch.float32)


def tensor_to_torch(t, device="cpu") -> torch.Tensor:
    """A gguf.ReaderTensor as float32 in PyTorch, logical shape = reversed(ne) (row-major, ne0 last)."""
    shape = tuple(int(x) for x in reversed(t.shape))
    raw = torch.from_numpy(np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)).to(device)
    tt = t.tensor_type
    if tt == QT.F32:
        out = raw.view(torch.float32)
    elif tt == QT.F16:
        out = raw.view(torch.float16).to(torch.float32)
    elif tt == QT.BF16:
        out = dequant_bf16(raw)
    elif tt == QT.Q8_0:
        out = dequant_q8_0(raw)
    elif tt == QT.NVFP4:
        out = dequant_nvfp4(raw)
    else:
        raise NotImplementedError(f"{t.name}: type {tt.name}")
    return out.reshape(shape)


# --------------------------------------------------------------------------------------------------------------------
# names and layouts

@dataclass
class Rule:
    pattern: str            # transformers name (regex, groups: layer index)
    gguf: str               # GGUF name template, {0} = layer index
    kind: str = "same"      # how the GGUF tensor becomes the transformers tensor


_P = r"model\.layers\.(\d+)\."
RULES = [
    Rule(r"model\.embed_tokens\.weight", "token_embd.weight"),
    Rule(r"model\.embed_tokens\.embed_norm\.weight", "token_embd_norm.weight"),
    Rule(r"model\.norm\.weight", "output_norm.weight"),
    Rule(r"model\.final_input\.query", "output_res_query.weight"),
    Rule(r"lm_head\.weight", "output.weight", "unpad_vocab"),
    Rule(_P + r"attention_input\.query", "blk.{0}.attn_res_query.weight"),
    Rule(_P + r"mlp_input\.query", "blk.{0}.ffn_res_query.weight"),
    Rule(_P + r"self_attn\.q_proj\.linear\.weight", "blk.{0}.attn_q.weight"),
    Rule(_P + r"self_attn\.q_proj\.norm\.scale", "blk.{0}.attn_q_clip.weight"),
    Rule(_P + r"self_attn\.k_proj\.linear\.weight", "blk.{0}.attn_k.weight"),
    Rule(_P + r"self_attn\.v_proj\.linear\.weight", "blk.{0}.attn_v.weight"),
    Rule(_P + r"self_attn\.([kv])_proj\.sconv\.conv1d\.weight", "blk.{0}.attn_{1}_conv.weight", "conv1d"),
    Rule(_P + r"self_attn\.([kv])_proj\.sconv\.static_weight", "blk.{0}.attn_{1}_conv.weight", "static_conv"),
    Rule(_P + r"self_attn\.([kv])_proj\.sconv\.weight_proj\.weight", "blk.{0}.attn_{1}_conv_proj.weight"),
    Rule(_P + r"self_attn\.o_proj\.gate_proj\.weight", "blk.{0}.attn_gate.weight"),
    Rule(_P + r"self_attn\.o_proj\.linear\.weight", "blk.{0}.attn_output.weight"),
    Rule(_P + r"self_attn\.sink_proj\.weight", "blk.{0}.attn_sink_proj.weight"),
    Rule(_P + r"self_attn\.relative_position_bias\.proj", "blk.{0}.attn_rel_bias.weight", "transpose"),
    Rule(_P + r"self_attn\.relative_position_bias\.linear\.weight", "blk.{0}.attn_rel.weight"),
    Rule(_P + r"self_attn\.relative_position_bias\.norm\.scale", "blk.{0}.attn_rel_clip.weight"),
    Rule(_P + r"mlp\.experts\.gate_up_proj", "blk.{0}.ffn_gate_up_exps.weight", "experts"),
    Rule(_P + r"mlp\.experts\.down_proj", "blk.{0}.ffn_down_exps.weight", "experts"),
    Rule(_P + r"mlp\.gate\.weight", "blk.{0}.ffn_gate_inp.weight"),
    Rule(_P + r"mlp\.gate\.e_score_correction_bias", "blk.{0}.exp_probs_b.bias"),
    Rule(_P + r"input_layernorm\.weight", "blk.{0}.attn_norm.weight"),
    Rule(_P + r"([qkv])_input_layernorm\.weight", "blk.{0}.attn_{1}_inp_norm.weight"),
    Rule(_P + r"post_attention_layernorm\.weight", "blk.{0}.ffn_norm.weight"),
    Rule(_P + r"post_attention_convolution\.conv1d\.weight", "blk.{0}.attn_post_conv.weight", "conv1d"),
    Rule(_P + r"post_mlp_convolution\.conv1d\.weight", "blk.{0}.ffn_post_conv.weight", "conv1d"),
    Rule(_P + r"([qkv])_message_gate\.down_proj\.weight", "blk.{0}.loop_{1}_ctrl_down.weight"),
    Rule(_P + r"([qkv])_message_gate\.forget_gate_proj\.weight", "blk.{0}.loop_{1}_ctrl_forget.weight"),
    Rule(_P + r"([qkv])_message_gate\.message_gate_proj\.weight", "blk.{0}.loop_{1}_ctrl_gain.weight"),
    Rule(_P + r"mlp_message_gate\.down_proj\.weight", "blk.{0}.loop_ffn_ctrl_down.weight"),
    Rule(_P + r"mlp_message_gate\.forget_gate_proj\.weight", "blk.{0}.loop_ffn_ctrl_forget.weight"),
    Rule(_P + r"mlp_message_gate\.message_gate_proj\.weight", "blk.{0}.loop_ffn_ctrl_gain.weight"),
    Rule(r"model\.message_input\.query", "blk.{start}+i.loop_msg_query.weight", "msg_query"),
]


def gguf_name(hf_name: str) -> tuple[Rule, tuple[str, ...]] | None:
    for r in RULES:
        m = re.fullmatch(r.pattern, hf_name)
        if m:
            return r, m.groups()
    return None


# --------------------------------------------------------------------------------------------------------------------
# config

def _field(reader, key, default=None):
    f = reader.fields.get(key)
    if f is None:
        return default
    v = f.contents()
    return v


def config_from_gguf(reader):
    """transformers Inkling2LoopTextConfig built from the GGUF metadata (text model only)."""
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

    a = _field(reader, "general.architecture")
    if a != "inkling2_loop":
        raise ValueError(f"architecture {a!r}, expected inkling2_loop")
    k = lambda s, d=None: _field(reader, f"{a}.{s}", d)
    n_layer = k("block_count")
    swa = list(k("attention.sliding_window_pattern"))
    heads, kv = list(k("attention.head_count")), list(k("attention.head_count_kv"))
    full = [i for i in range(n_layer) if not swa[i]]
    loc = [i for i in range(n_layer) if swa[i]]
    cfg = Inkling2LoopTextConfig(
        vocab_size=k("vocab_size"),
        unpadded_vocab_size=k("vocab_size_unpadded"),
        hidden_size=k("embedding_length"),
        num_hidden_layers=n_layer,
        num_attention_heads=heads[full[0]],
        num_key_value_heads=kv[full[0]],
        head_dim=k("attention.key_length"),
        swa_num_attention_heads=heads[loc[0]],
        swa_num_key_value_heads=kv[loc[0]],
        swa_head_dim=k("attention.key_length_swa"),
        sliding_window_size=k("attention.sliding_window"),
        d_rel=k("attention.relative_length"),
        rel_extent=k("attention.relative_extent"),
        log_scaling_n_floor=k("attention.log_scale_floor"),
        log_scaling_alpha=k("attention.log_scale_alpha"),
        layer_types=["hybrid_sliding" if s else "hybrid" for s in swa],
        rms_norm_eps=k("attention.layer_norm_rms_epsilon"),
        conv_kernel_size=k("shortconv.l_cache"),
        moe_intermediate_size=k("expert_feed_forward_length"),
        n_routed_experts=k("expert_count"),
        num_experts_per_tok=k("expert_used_count"),
        route_scale=k("expert_weights_scale"),
        qk_l2_clip_threshold=k("attention.qk_clip"),
        rel_l2_clip_threshold=k("attention.relative_clip"),
        n_layers_per_attn_res_block=k("attn_res.block_size"),
        mlp_gate_softcap=k("activation.situ_beta"),
        mlp_up_softcap=k("activation.situ_linear_beta"),
        final_logit_softcapping=k("final_logit_softcapping"),
        loop_config={"core_start": k("loop.start"), "core_end": k("loop.end"), "num_passes": k("loop.count"),
                     "gate_rank": k("loop.gate_rank"), "is_varloop": bool(k("loop.varying", False))},
    )
    if any(h != heads[full[0]] for i, h in enumerate(heads) if not swa[i]) or \
       any(h != heads[loc[0]] for i, h in enumerate(heads) if swa[i]):
        raise ValueError("per-layer head counts beyond one value per attention kind are not supported")
    return cfg


# --------------------------------------------------------------------------------------------------------------------
# state dict

def load_state_dict(path_or_reader, hf_names, cfg=None, device="cpu", fold_expert_scale=True):
    """Return {transformers name: float32 tensor} for every name in `hf_names` (vision and MTP names excluded by the
    caller), plus the set of GGUF tensors that were used. Raises if a name has no rule or no GGUF tensor."""
    reader = path_or_reader if isinstance(path_or_reader, gguf.GGUFReader) else gguf.GGUFReader(path_or_reader)
    cfg = cfg or config_from_gguf(reader)
    tensors = {t.name: t for t in reader.tensors}
    used = set()

    def get(name):
        used.add(name)
        return tensor_to_torch(tensors[name], device)

    out = {}
    for hf in hf_names:
        hit = gguf_name(hf)
        if hit is None:
            raise KeyError(f"no rule for {hf}")
        rule, groups = hit
        if rule.kind == "msg_query":
            start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
            out[hf] = torch.stack([get(f"blk.{il}.loop_msg_query.weight") for il in range(start, end)])
            continue
        g = rule.gguf.format(*groups)
        x = get(g)
        if rule.kind == "unpad_vocab":
            x = x[: cfg.unpadded_vocab_size]
        elif rule.kind == "transpose":
            x = x.T.contiguous()
        elif rule.kind == "conv1d":
            x = x.unsqueeze(1)
        elif rule.kind == "static_conv":
            x = x.T.flip(0).contiguous()                       # converter: static_w.flip(0).T
        elif rule.kind == "experts":
            sname = g[: -len(".weight")] + ".scale"
            if sname in tensors:
                if not fold_expert_scale:
                    raise ValueError(f"{g}: per-expert scale present; fold_expert_scale=False is not supported")
                x = x * get(sname).reshape(-1, 1, 1)
        out[hf] = x
    return out, used, cfg
