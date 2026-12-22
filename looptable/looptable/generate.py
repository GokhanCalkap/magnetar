"""Greedy generation and log-likelihood scoring for Ouro with a fixed loop count.

Ouro's own `UniversalTransformerCache` (remote code) does not construct under transformers 4.55: it assigns
`self.key_cache`, which the `Cache` base class there defines as a read-only property. Ouro's forward keeps any
cache object that is not a `transformers.Cache` instance as it is, so `LoopCache` below is a small stand-alone cache
with the methods the forward pass and the mask builder use. Each (loop, layer) pair has its own slot, indexed
`loop * num_layers + layer` by Ouro's attention code.

Batches are left-padded. Ouro computes positions from the cache length, not from the padding, so a padded row is
shifted by its padding length; rotary embeddings depend only on relative positions and padded keys are masked, so
the result matches the unpadded one up to numerical noise (checked in `scripts/load_test.py`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class LoopCache:
    is_compileable = False
    is_sliding = [False]

    def __init__(self, capacity: int | None = None):
        """capacity: total sequence length to preallocate per slot (avoids re-allocating on every token, which
        fragments GPU memory); None grows by concatenation."""
        self.capacity = capacity
        self.keys: list[torch.Tensor | None] = []
        self.values: list[torch.Tensor | None] = []
        self.lengths: list[int] = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        while len(self.keys) <= layer_idx:
            self.keys.append(None)
            self.values.append(None)
            self.lengths.append(0)
        n = key_states.shape[2]
        if self.capacity is None:
            if self.keys[layer_idx] is None:
                self.keys[layer_idx], self.values[layer_idx] = key_states, value_states
            else:
                self.keys[layer_idx] = torch.cat([self.keys[layer_idx], key_states], dim=2)
                self.values[layer_idx] = torch.cat([self.values[layer_idx], value_states], dim=2)
            self.lengths[layer_idx] += n
            return self.keys[layer_idx], self.values[layer_idx]
        if self.keys[layer_idx] is None:
            B, H, _, D = key_states.shape
            self.keys[layer_idx] = key_states.new_empty((B, H, self.capacity, D))
            self.values[layer_idx] = value_states.new_empty((B, H, self.capacity, D))
        s = self.lengths[layer_idx]
        if s + n > self.capacity:
            raise IndexError("LoopCache capacity exceeded")
        self.keys[layer_idx][:, :, s:s + n] = key_states
        self.values[layer_idx][:, :, s:s + n] = value_states
        self.lengths[layer_idx] = s + n
        return self.keys[layer_idx][:, :, :s + n], self.values[layer_idx][:, :, :s + n]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        if not self.lengths:
            return 0
        return self.lengths[0]

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return cache_position.shape[0] + self.get_seq_length(), 0

    def __len__(self):
        return len(self.keys)


def _encode_left(tok, texts, device):
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return enc.input_ids.to(device), enc.attention_mask.to(device)


def _budget_batches(lengths, max_new_tokens, loops, batch_size, token_budget):
    """Group items (sorted by length) so that rows * (longest + new tokens) * loops stays under the budget.

    The KV cache holds one entry per token per (loop, layer), about 0.2 MB per token per loop for Ouro-1.4B, so
    the budget bounds cache memory (16,000 loop-tokens is about 3.1 GB).
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        longest = max([lengths[j] for j in cur] + [lengths[i]])
        if cur and (len(cur) + 1 > batch_size or (len(cur) + 1) * (longest + max_new_tokens) * loops > token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def greedy_generate(model, tok, prompts, max_new_tokens=16, batch_size=64, stop_newline=True, device="cuda",
                    token_budget=16000):
    """Greedy continuation of each prompt; returns decoded strings (cut at the first newline if stop_newline)."""
    newline_ids = {i for t, i in tok.get_vocab().items() if "\n" in tok.convert_tokens_to_string([t])}
    lengths = [len(x) for x in tok(prompts, add_special_tokens=False).input_ids]
    from looptable.ouro import get_loops
    loops = get_loops(model)
    results: list[str] = [""] * len(prompts)
    for idx in _budget_batches(lengths, max_new_tokens, loops, batch_size, token_budget):
        ids, mask = _encode_left(tok, [prompts[i] for i in idx], device)
        cache = LoopCache(capacity=ids.shape[1] + max_new_tokens)
        out = model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
        gen = []
        done = torch.zeros(len(idx), dtype=torch.bool, device=device)
        for step in range(max_new_tokens):
            nxt = out.logits[:, -1].float().argmax(-1)
            gen.append(nxt)
            if stop_newline:
                done |= torch.tensor([int(t) in newline_ids for t in nxt.tolist()], device=device)
            done |= nxt == tok.eos_token_id
            if bool(done.all()) or step == max_new_tokens - 1:
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = model(input_ids=nxt[:, None], attention_mask=mask, past_key_values=cache, use_cache=True)
        gen_ids = torch.stack(gen, dim=1).tolist()
        for row, i in enumerate(idx):
            text = tok.decode(gen_ids[row], skip_special_tokens=True)
            if stop_newline:
                text = text.lstrip(" ").split("\n")[0]
            results[i] = text
    return results


@torch.no_grad()
def continuation_logprobs(model, tok, contexts, continuations, batch_size=16, device="cuda"):
    """Sum of log-probabilities of each continuation given its context (right-padded, no cache)."""
    tok.padding_side = "right"
    scores = []
    for s in range(0, len(contexts), batch_size):
        ctx = contexts[s:s + batch_size]
        cont = continuations[s:s + batch_size]
        seqs, spans = [], []
        for c, x in zip(ctx, cont, strict=True):
            a = tok(c, add_special_tokens=False).input_ids
            b = tok(x, add_special_tokens=False).input_ids
            seqs.append(a + b)
            spans.append((len(a), len(a) + len(b)))
        L = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, q in enumerate(seqs):
            ids[r, :len(q)] = torch.tensor(q)
            mask[r, :len(q)] = 1
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = ids[:, 1:]
        tok_lp = logp.gather(-1, tgt[..., None]).squeeze(-1)
        for r, (a, b) in enumerate(spans):
            scores.append(float(tok_lp[r, a - 1:b - 1].sum()))
    return scores
