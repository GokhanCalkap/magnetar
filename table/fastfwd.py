"""A memory-lean training forward for Inkling 2 loop with the table at the loop entry (unit 1d).

Same arithmetic as transformers' Inkling2LoopTextModel.forward (v5.24.1, no cache), restructured for training:
  - layers before the table (0 .. core_start-1) run without autograd: nothing there is trained;
  - the table's contribution is added to their output (the prelude), with autograd;
  - every later layer visit (three passes of the loop core, then the coda) and the final mix run under
    torch.utils.checkpoint, with the block states passed as the list of their parts. The reference concatenates the
    block states into a new tensor before every layer, and per-layer checkpointing then saves one such concatenation
    per visit (about 48 x up to 10 hidden states per token); here each part is saved once, shared by all visits.
    The loop's messages are computed inside the checkpoint of the layer that uses them.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def _stack(blocks, like):
    if not blocks:
        return like.new_zeros(*like.shape[:-1], 0, like.shape[-1])
    return torch.stack(blocks, dim=-2)


def forward_hidden(tm, input_ids: torch.Tensor, table_fn=None, ckpt: bool = True, entry_fn=None,
                   prelude_only: bool = False):
    """tm: Inkling2LoopTextModel. table_fn(h) -> h + table delta (or None). Returns the final normed hidden states.
    entry_fn(hidden, blocks) -> (hidden, blocks): replaces the loop-entry state and the prelude's block states (Test O
    and the reader oracle). prelude_only: return (hidden, blocks) at the loop entry
    (after table_fn) without running the loop."""
    import transformers.models.inkling2_loop.modeling_inkling2_loop as mod
    cfg = tm.config
    start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    dev = tm.norm.weight.device
    input_ids = input_ids.to(dev)
    run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if ckpt and torch.is_grad_enabled() else \
        (lambda f, *a: f(*a))

    with torch.no_grad():
        emb = tm.embed_tokens(input_ids)
    S = emb.shape[1]
    position_ids = torch.arange(S, device=dev).unsqueeze(0)
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": position_ids}
    masks = {"full_attention": mod.create_causal_mask(**mk),
             "sliding_attention": mod.create_sliding_window_causal_mask(**mk),
             "linear_attention": mod.create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": mod.get_relative_distance(emb, None, is_sliding=False),
           "sliding_attention": mod.get_relative_distance(emb, None, is_sliding=True)}

    def kw(layer):
        return dict(attention_mask=masks[layer.attention_type], relative_distance=rel[layer.attention_type],
                    conv_mask=masks["linear_attention"], cache=None, position_ids=position_ids)

    hidden, blocks = emb, []
    with torch.no_grad():
        for layer in tm.layers[:start]:
            new = layer(hidden, _stack(blocks, hidden), **kw(layer))
            if layer.is_block_boundary:
                blocks.append(hidden)
            hidden = new
    if table_fn is not None:
        hidden = table_fn(hidden)
    if prelude_only:
        return hidden, list(blocks)
    if entry_fn is not None:
        hidden, blocks = entry_fn(hidden, list(blocks))
    pre_hidden, pre_blocks = hidden, list(blocks)
    n_pre = len(pre_blocks)

    def plain(layer):
        def f(h, *bl):
            return layer(h, _stack(list(bl), h), **kw(layer))
        return f

    def looped(layer, j, n_prev):
        def f(h, *rest):
            bl, prev_bl, prev_h = list(rest[:-1 - n_prev]), list(rest[-1 - n_prev:-1]), rest[-1]
            msgs = tm.message_input(_stack(prev_bl, prev_h), prev_h, j)
            return layer(h, _stack(bl, h), msgs, **kw(layer))
        return f

    # first pass of the loop core
    for layer in tm.layers[start:end]:
        new = run(plain(layer), hidden, *blocks)
        if layer.is_block_boundary:
            blocks.append(hidden)
        hidden = new
    # later passes restart from the prelude and read the previous pass's blocks (after its first core block)
    for _ in range(1, cfg.loop_num_passes):
        prev_blocks, prev_hidden = blocks[n_pre + 1:], hidden
        hidden, blocks = pre_hidden, list(pre_blocks)
        for j, layer in enumerate(tm.layers[start:end]):
            new = run(looped(layer, j, len(prev_blocks)), hidden, *blocks, *prev_blocks, prev_hidden)
            if layer.is_block_boundary:
                blocks.append(hidden)
            hidden = new
    # coda
    for layer in tm.layers[end:]:
        new = run(plain(layer), hidden, *blocks)
        if layer.is_block_boundary:
            blocks.append(hidden)
        hidden = new

    def final(h, *bl):
        out = tm.final_input(_stack(list(bl), h), h)[0]
        return tm.norm(out).to(emb.dtype)
    return run(final, hidden, *blocks)
