"""S1 (part): build Loopie-6B-A0.6B with NF4 experts on the GPU and check it.

Checks: load time and memory; per-layer NF4 experts against the bf16 experts on real inputs; perplexity on a few
WikiText passages (a sanity number only, no choice depends on it); greedy generation with LoopKV, its speed, and
whether it equals recomputation without a cache; scoring and training-step speed and peak memory.
Output: $LOOPTABLE_DATA/runs/loopie_build/build_check.json
"""

import json
import math
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from looptable import loopie

DATA = os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data"))
MODEL = os.environ.get("LOOPIE_MODEL", f"{DATA}/models/Loopie-6B-A0.6B-preview")
OUT = f"{DATA}/runs/loopie_build"
os.makedirs(OUT, exist_ok=True)
res: dict = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gpu_temp():
    try:
        return int(float(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]).decode().split()[0]))
    except Exception:
        return None


def other_gpu_users_gb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).decode()
    return sum(float(line.split(",")[1]) for line in out.strip().splitlines() if line.strip()) / 1024


def save():
    json.dump(res, open(f"{OUT}/build_check.json", "w"), indent=1)


def main():
    other = other_gpu_users_gb()
    log(f"other GPU processes hold {other:.2f} GB")
    if other > 2:
        log("stop: another process holds more than 2 GB of GPU memory")
        sys.exit(2)
    torch.manual_seed(0)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    t0 = time.time()
    model = loopie.load_loopie_nf4(MODEL, log=log)
    loopie.patch_attention(True)
    res["load_s"] = round(time.time() - t0, 1)
    res["memory"] = loopie.memory_report(model)
    res["cuda_allocated_gb_after_load"] = torch.cuda.memory_allocated() / 1e9
    log("memory", res["memory"], f"allocated {res['cuda_allocated_gb_after_load']:.2f} GB")
    save()

    passages = json.load(open(f"{DATA}/data/guard_s0.json"))["wikitext_passages"][:20]

    # ---- per-layer check: NF4 experts against bf16 experts on real inputs --------------------------------------
    from safetensors import safe_open
    from transformers.models.qwen3_moe import modeling_qwen3_moe as mq

    captured = {}

    def hook(li):
        def f(mod, args, kwargs=None):
            if li not in captured:
                captured[li] = [a.detach().clone() for a in args]
        return f

    check_layers = [0, 9, 17]
    hs = [model.model.layers[li].mlp.experts.register_forward_pre_hook(hook(li)) for li in check_layers]
    ids = tok(passages[0], return_tensors="pt").input_ids[:, :512].cuda()
    with torch.no_grad():
        loopie.logits(model, ids)
    for h in hs:
        h.remove()
    index = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    cfg = model.config
    e, ii = cfg.num_experts, cfg.moe_intermediate_size
    layer_err = {}
    for li in check_layers:
        dense = mq.Qwen3MoeExperts(cfg).to("cuda", torch.bfloat16)
        files = {}
        for xi in range(e):
            for kind in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.layers.{li}.mlp.experts.{xi}.{kind}.weight"
                fn = index[key]
                if fn not in files:
                    files[fn] = safe_open(f"{MODEL}/{fn}", framework="pt", device="cpu")
                w = files[fn].get_tensor(key).to("cuda", torch.bfloat16)
                if kind == "gate_proj":
                    dense.gate_up_proj.data[xi, :ii] = w
                elif kind == "up_proj":
                    dense.gate_up_proj.data[xi, ii:] = w
                else:
                    dense.down_proj.data[xi] = w
        x, idx, wts = captured[li]
        with torch.no_grad():
            ref = mq.Qwen3MoeExperts.forward.__wrapped__(dense, x, idx, wts)
            nf4 = model.model.layers[li].mlp.experts
            out_g = nf4(x, idx, wts)  # grouped path (512 tokens)
            out_s = torch.cat([nf4(x[i:i + 4], idx[i:i + 4], wts[i:i + 4]) for i in range(0, 64, 4)])  # small path
        rel = ((out_g.float() - ref.float()).norm() / ref.float().norm()).item()
        rel_s = ((out_s.float() - out_g[:64].float()).norm() / out_g[:64].float().norm()).item()
        wrel = ((nf4.dequantized()[0].float() - dense.gate_up_proj.float()).norm() / dense.gate_up_proj.float().norm()).item()
        layer_err[li] = {"output_rel_err_vs_bf16": rel, "small_vs_grouped_rel": rel_s, "gate_up_weight_rel_err": wrel}
        log(f"layer {li}: output rel err vs bf16 {rel:.4f}, small vs grouped {rel_s:.2e}, weight rel err {wrel:.4f}")
        del dense, files
        torch.cuda.empty_cache()
    res["layer_check"] = layer_err
    save()

    # ---- perplexity sanity number ---------------------------------------------------------------------------------
    nll, n = 0.0, 0
    with torch.no_grad():
        for p in passages:
            ids = tok(p, return_tensors="pt").input_ids[:, :1024].cuda()
            lg = loopie.logits(model, ids).float()
            nll += F.cross_entropy(lg[0, :-1], ids[0, 1:], reduction="sum").item()
            n += ids.shape[1] - 1
    res["wikitext20_ppl_sanity"] = math.exp(nll / n)
    res["wikitext20_tokens"] = n
    log(f"WikiText sanity perplexity over {n} tokens: {res['wikitext20_ppl_sanity']:.2f}")
    save()

    # ---- generation with LoopKV; equals recomputation? -------------------------------------------------------------
    gen = {}
    for name, enable_thinking in (("no_think", False), ("think", True)):
        msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, then explain it in two sentences."}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
        pids = tok(text, return_tensors="pt").input_ids.cuda()
        out, secs = loopie.greedy(model, pids, 128)
        new = out.shape[1] - pids.shape[1]
        with torch.no_grad():
            full = loopie.logits(model, out).float()
        pred = full[0, pids.shape[1] - 1: out.shape[1] - 1].argmax(-1)
        agree = (pred == out[0, pids.shape[1]:]).float().mean().item()
        first_mismatch = next((i for i, (a, b) in enumerate(zip(pred.tolist(), out[0, pids.shape[1]:].tolist())) if a != b), None)
        gen[name] = {
            "prompt_tokens": pids.shape[1], "new_tokens": new, "tok_per_s": new / secs, "gpu_temp_c": gpu_temp(),
            "cache_vs_recompute_argmax_agreement": agree, "first_mismatch": first_mismatch,
            "text": tok.decode(out[0, pids.shape[1]:]),
        }
        log(f"generation {name}: {new / secs:.1f} tok/s, agreement {agree:.3f}, first mismatch {first_mismatch}")
        log(gen[name]["text"][:600])
    res["generation"] = gen
    save()

    # ---- scoring speed ----------------------------------------------------------------------------------------------
    speed = {}
    for bsz, L in ((1, 1024), (4, 1024), (8, 1024)):
        try:
            torch.cuda.reset_peak_memory_stats()
            x = torch.randint(0, 150000, (bsz, L), device="cuda")
            with torch.no_grad():
                loopie.logits(model, x)
                torch.cuda.synchronize()
                t = time.time()
                for _ in range(3):
                    loopie.logits(model, x)
                torch.cuda.synchronize()
            dt = (time.time() - t) / 3
            speed[f"score_b{bsz}_L{L}"] = {"tok_per_s": bsz * L / dt, "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "gpu_temp_c": gpu_temp()}
            log(f"scoring b{bsz} L{L}: {bsz * L / dt:.0f} tok/s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        except torch.OutOfMemoryError:
            speed[f"score_b{bsz}_L{L}"] = "OOM"
            log(f"scoring b{bsz} L{L}: OOM")
        torch.cuda.empty_cache()
    res["scoring"] = speed
    save()

    # ---- training-step speed: a trainable vector added after layer 4, gradient through the frozen 4-bit model -----
    delta = torch.zeros(cfg.hidden_size, device="cuda", dtype=torch.float32, requires_grad=True)
    hook_h = model.model.layers[4].register_forward_hook(lambda m, a, o: o + delta.to(o.dtype))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    train = {}
    for bsz, L in ((1, 1024), (2, 1024), (4, 1024)):
        try:
            torch.cuda.reset_peak_memory_stats()
            x = torch.randint(0, 150000, (bsz, L), device="cuda")
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                t = time.time()
                lg = loopie.logits(model, x)
                loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1))
                loss.backward()
                torch.cuda.synchronize()
                times.append(time.time() - t)
                del lg, loss
            dt = sum(times[1:]) / 2
            train[f"train_b{bsz}_L{L}"] = {"tok_per_s": bsz * L / dt, "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                                           "grad_norm": delta.grad.norm().item(), "gpu_temp_c": gpu_temp()}
            log(f"training b{bsz} L{L}: {bsz * L / dt:.0f} tok/s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        except (torch.OutOfMemoryError, RuntimeError) as err:  # the driver can raise a plain RuntimeError
            if "out of memory" not in str(err):
                raise
            train[f"train_b{bsz}_L{L}"] = "OOM"
            log(f"training b{bsz} L{L}: OOM")
            lg = loss = None
        delta.grad = None
        torch.cuda.empty_cache()
    hook_h.remove()
    res["training"] = train
    res["gpu_temp_end_c"] = gpu_temp()
    save()
    log("done")


if __name__ == "__main__":
    main()
