"""S1 (part): how much do Loopie's logits move between two cache-free forwards that differ only in sequence length?

The same position is scored once inside a prefix and once inside the whole sequence (no cache either time). Any
difference is bf16 noise from different kernel shapes, amplified by top-8 routing over 36 passes; it is the yardstick
for the cached-versus-recomputed differences of cache_check.py. Also counts how often the top-8 expert set of a token
changes between the two forwards. Output: $LOOPTABLE_DATA/runs/loopie_build/noise_check.json
"""

import json
import os

import torch

from looptable import loopie

DATA = os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data"))
MODEL = os.environ.get("LOOPIE_MODEL", f"{DATA}/models/Loopie-6B-A0.6B-preview")
OUT = f"{DATA}/runs/loopie_build"


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = loopie.load_loopie_nf4(MODEL)
    loopie.patch_attention(True)
    passages = json.load(open(f"{DATA}/data/guard_s0.json"))["wikitext_passages"][:5]
    routes = {}

    def rec(name):
        def f(mod, args):
            routes.setdefault(name, []).append(args[1].detach().clone())
        return f

    for li, layer in enumerate(model.model.layers):
        layer.mlp.experts.register_forward_pre_hook(rec(li))
    res = []
    with torch.no_grad():
        for p in passages:
            ids = tok(p, return_tensors="pt").input_ids[:, :512].cuda()
            routes.clear()
            full = loopie.logits(model, ids).float()[0]
            r_full = {k: v for k, v in routes.items()}
            routes.clear()
            cut = 256
            pref = loopie.logits(model, ids[:, :cut]).float()[0]
            r_pref = {k: v for k, v in routes.items()}
            d = (full[:cut] - pref).abs().max(-1).values
            flips = 0
            total = 0
            for li in r_full:
                for pas in range(2):
                    a = r_full[li][pas][:cut].sort(-1).values
                    b = r_pref[li][pas].sort(-1).values
                    flips += (a != b).any(-1).sum().item()
                    total += cut
            r = {"median_abs_logit_diff": float(d.median()), "max_abs_logit_diff": float(d.max()),
                 "argmax_agreement": float((full[:cut].argmax(-1) == pref.argmax(-1)).float().mean()),
                 "token_layer_pass_routing_changed_frac": flips / total}
            print(r, flush=True)
            res.append(r)
    json.dump(res, open(f"{OUT}/noise_check.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
