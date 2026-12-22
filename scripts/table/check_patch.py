"""Check of the llama.cpp Engram-Loop patch against PyTorch (CPU, tiny model with the real formats).

  check_patch.py OUT_TC TABLE_DIR INPUT [--model models/tiny2/tiny-real.gguf] [--out FILE]
OUT_TC: teachercap output (built against the patched llama.cpp, tools/teachercap) of INPUT on the GGUF that
export_gguf.py wrote from TABLE_DIR. PyTorch: table.qmodel.QModel (fp32, eager) with table.module.Table.load(TABLE_DIR)
reads the same prefix + text sequences; target log-probs and top-32 are compared as in scripts/teacher/check.py.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "teacher"))
import check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_tc"); ap.add_argument("table_dir"); ap.add_argument("input")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "tiny2", "tiny-real.gguf"))
    ap.add_argument("--out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lora-ckpt", help="a train_s.py lora checkpoint dir (lora_only.pt, lora_only.json)")
    a = ap.parse_args()
    from table.module import Table
    from table.qmodel import QModel
    q = QModel(a.model, device=a.device, dtype=torch.float32 if a.device == "cpu" else torch.bfloat16, attn="eager")
    if a.lora_ckpt:
        from table.module import add_reader_lora
        cfg = json.load(open(os.path.join(a.lora_ckpt, "lora_only.json")))
        add_reader_lora(q.model, **cfg)
        sd = torch.load(os.path.join(a.lora_ckpt, "lora_only.pt"), map_location=a.device)
        missing = q.model.load_state_dict(sd, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
    tab = None
    if a.table_dir != "none":
        tab = Table.load(q.model, a.table_dir, device=a.device)
        tab.head.eval()
    idx, raw = check.load(a.out_tc)
    where = {t: (off, n) for g, t, off, n, _ in idx}
    A, B, gates = [], [], []
    for g in check.read_input(a.input):
        for tid, toks in g["texts"]:
            ids = torch.tensor([g["prefix"] + toks])
            with torch.no_grad():
                h = q.hidden(ids)[0]
                P = len(g["prefix"])
                hs = h[P - 1:P - 1 + len(toks)]
                # in chunks: full-vocabulary logits of a long text do not fit a 12 GB card at once
                lp = torch.cat([q.logits(hs[c:c + 256]).float().cpu().double().log_softmax(-1)
                                for c in range(0, len(hs), 256)])
            t = torch.tensor(toks)
            tg = lp.gather(1, t[:, None])[:, 0].float().numpy()
            top = lp.topk(32, dim=-1)
            off, n = where[tid]
            A.append(raw[off:off + n])
            B.append(np.concatenate([tg[:, None], top.indices.int().numpy().view(np.float32),
                                     top.values.float().numpy()], axis=1))
    res = check.compare_arrays(*check.split(np.concatenate(A), 32), *check.split(np.concatenate(B), 32))
    res["check"] = "llama.cpp Engram-Loop patch vs PyTorch table (tiny, CPU)"
    res["gate_bias"] = float(tab.head.gate_bias) if tab else None
    res["table_dir"] = a.table_dir
    res["lora_ckpt"] = a.lora_ckpt
    res["pass"] = res["target_lp_mean_abs_diff"] < 1e-3 and res["top1_agree"] >= 0.99
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
