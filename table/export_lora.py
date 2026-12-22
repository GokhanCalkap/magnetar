"""Write a LoRA trained by scripts/table/train_s.py (arm lora) as a llama.cpp LoRA adapter GGUF (load with --lora).

Names follow table/gguf_torch.py RULES (transformers -> GGUF): self_attn.{q,k,v}_proj.linear -> blk.N.attn_{q,k,v},
self_attn.o_proj.linear -> blk.N.attn_output. llama.cpp's convention (src/llama-adapter.cpp): lora_a has ne
{n_in, r} (torch [r, n_in]), lora_b has ne {r, n_out} (torch [n_out, r]); the scale is adapter.lora.alpha / r, the same
alpha / r as table.module.LoRALinear. Loop layers share their weights over the three passes in both engines, so the
adapter applies to every pass, as in training.

usage: export_lora.py CKPT_DIR OUT.gguf   (CKPT_DIR holds lora_only.pt and lora_only.json, or a table_lora
checkpoint: lora.pt and meta.json)
"""
import json
import os
import re
import sys

import gguf
import numpy as np
import torch

MAP = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}


def main():
    ck, out = sys.argv[1:3]
    if os.path.exists(os.path.join(ck, "lora_only.pt")):                # arm lora
        sd = torch.load(os.path.join(ck, "lora_only.pt"), map_location="cpu")
        cfg = json.load(open(os.path.join(ck, "lora_only.json")))
    else:                                                               # arm table_lora: the reader beside the table
        sd = torch.load(os.path.join(ck, "lora.pt"), map_location="cpu")
        cfg = json.load(open(os.path.join(ck, "meta.json")))["lora"]
    w = gguf.GGUFWriter(out, arch="inkling2_loop")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(cfg["alpha"]))
    n = 0
    for k, v in sorted(sd.items()):
        m = re.fullmatch(r"model\.layers\.(\d+)\.self_attn\.([qkvo]_proj)\.linear\.lora_([AB])\.weight", k)
        if not m:
            raise SystemExit(f"unexpected LoRA tensor {k}")
        il, proj, ab = m.groups()
        name = f"blk.{il}.{MAP[proj]}.weight.lora_{ab.lower()}"
        w.add_tensor(name, np.ascontiguousarray(v.float().numpy()))      # A [r, n_in], B [n_out, r]
        n += 1
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"wrote {out}: {n} tensors, alpha {cfg['alpha']}, rank {cfg['r']}, layers {cfg['layers'][0]}-{cfg['layers'][-1]}")


if __name__ == "__main__":
    main()
