"""Write a trained Engram-Loop table into a copy of our GGUF for the patched llama.cpp (branch engramloop of
src/models/inkling2-loop.cpp; patch kept in patches/llama.cpp-engramloop.diff).

The copy keeps every tensor and key of the base GGUF byte for byte (the copy loop follows gguf-py's
scripts/gguf_new_metadata.py, MIT) and adds:
  keys    inkling2_loop.ple.layers [5], .ple.ngram_size, .ple.heads_per_ngram, .embedding_length_per_layer_input,
          .ple.layer_multipliers, .ple.head_offsets, .ple.head_vocab_sizes, .engram.pad_token_id, .engram.token_map
          (the names of DeepSeek-V4.1's Engram metadata, read by the patch for one module at the loop entry)
  tensors per_layer_token_embd.weight  {64, n_rows} bf16   the rows (rounded to bf16 as in training)
          blk.5.engram_kv.weight       {768, 2*H}  f32     key projection, then value projection times the
                                                           kernel-1 convolution scale (folded)
          blk.5.engram_gate.weight     {H}         f32     qnorm.weight * knorm.weight (folded)
          blk.5.engram_kv_b.weight     {1}         f32     gate bias

usage: export_gguf.py TABLE_DIR BASE.gguf OUT.gguf [--zero-untouched]
  (TABLE_DIR = a checkpoint written by table.module.Table.save)
  --zero-untouched  rows never updated in training (rows_acc.npy == 0, still at their random start) are written as
                    zeros, so a lookup that lands on them adds nothing (review of 2026-12-03, "silent export")
"""
import json
import os
import sys

import gguf
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from table.hasher import Hasher  # noqa: E402


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 bit patterns (round to nearest even), as torch's .to(torch.bfloat16)"""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16)
    return t.view(torch.int16).numpy().view(np.uint16)


def main():
    zero_untouched = "--zero-untouched" in sys.argv
    table_dir, base, out = [x for x in sys.argv[1:] if not x.startswith("--")][:3]
    meta = json.load(open(os.path.join(table_dir, "meta.json")))
    if meta.get("conv_kernel", 1) != 1:
        raise SystemExit("only kernel-1 tables can be exported (llama.cpp keeps no convolution state for the table)")
    h = Hasher.load(os.path.join(table_dir, "hasher.json"))
    if h.kp_heads:
        raise SystemExit("K-path heads are not in the llama.cpp patch yet (patches/llama.cpp-engramloop.diff)")
    rows = np.load(os.path.join(table_dir, "rows.npy"), mmap_mode="r")
    head = torch.load(os.path.join(table_dir, "head.pt"), map_location="cpu")
    layer = int(meta["layer"])

    r = gguf.GGUFReader(base)
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(out, arch=arch, endianess=r.endianess)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    K = gguf.GGUFValueType
    pre = f"{arch}."
    w.add_key_value(pre + "ple.layers", [layer], K.ARRAY, sub_type=K.UINT32)
    w.add_key_value(pre + "ple.ngram_size", h.max_ngram, K.UINT32)
    w.add_key_value(pre + "ple.heads_per_ngram", h.n_heads, K.UINT32)
    w.add_key_value(pre + "embedding_length_per_layer_input", int(meta["dim"]), K.UINT32)
    w.add_key_value(pre + "ple.layer_multipliers", [int(x) for x in h.multipliers], K.ARRAY, sub_type=K.UINT64)
    w.add_key_value(pre + "ple.head_offsets", [int(x) for x in h.offsets], K.ARRAY, sub_type=K.UINT64)
    w.add_key_value(pre + "ple.head_vocab_sizes", [int(x) for x in h.primes], K.ARRAY, sub_type=K.UINT64)
    w.add_key_value(pre + "engram.pad_token_id", int(h.pad_token_id), K.UINT32)
    w.add_key_value(pre + "engram.token_map", [int(x) for x in h.token_map], K.ARRAY, sub_type=K.INT32)
    w.add_key_value("magnetar.table.source", os.path.basename(os.path.normpath(table_dir)), K.STRING)
    w.add_key_value("magnetar.table.zero_untouched", bool(zero_untouched), K.BOOL)

    kw = head["key.weight"].float().numpy()                     # [H, cat]
    vw = head["value.weight"].float().numpy() * head["conv"].float().numpy()[:, -1:]   # kernel 1: per-channel scale
    kv = np.ascontiguousarray(np.concatenate([kw, vw], axis=0), dtype=np.float32)       # [2H, cat] -> ne {cat, 2H}
    gate = (head["qnorm.weight"].float() * head["knorm.weight"].float()).numpy().astype(np.float32)
    bias = np.array([float(head["gate_bias"])], dtype=np.float32)
    rows_f = np.array(rows, dtype=np.float32)
    if zero_untouched:
        acc = np.load(os.path.join(table_dir, "rows_acc.npy"))
        rows_f[acc == 0] = 0.0
        print(f"zeroed {int((acc == 0).sum())} of {len(acc)} rows (never updated)")
    rows_bf16 = to_bf16_bits(rows_f)                            # [n_rows, 64]

    extra = [("per_layer_token_embd.weight", rows_bf16, gguf.GGMLQuantizationType.BF16),
             (f"blk.{layer}.engram_kv.weight", kv, gguf.GGMLQuantizationType.F32),
             (f"blk.{layer}.engram_gate.weight", gate, gguf.GGMLQuantizationType.F32),
             (f"blk.{layer}.engram_kv_b.weight", bias, gguf.GGMLQuantizationType.F32)]
    for t in r.tensors:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, arr, qt in extra:
        w.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        w.write_tensor_data(t.data, tensor_endianess=r.endianess)
    for name, arr, qt in extra:
        w.write_tensor_data(arr)
    w.close()
    print(f"wrote {out}: base tensors {len(r.tensors)} + 4 table tensors, rows {rows.shape}")


if __name__ == "__main__":
    main()
