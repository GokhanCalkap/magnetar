"""Loading Ouro and running it with a fixed number of loops.

Ouro's remote code (ByteDance/Ouro-1.4B, Apache-2.0) runs the whole layer stack `total_ut_steps` times. Its
`OuroModel` reads the loop count once at construction into `self.total_ut_steps`; the cache size is read from
`config.total_ut_steps` on every call. `set_loops` changes both, so one loaded model serves every loop count.

The released config has `early_exit_threshold = 1.0`. With that setting every loop always runs, but the logits are
taken from the first loop whose cumulative exit probability reaches 1.0; in bf16 the exit gate can saturate and pick
an earlier loop for some tokens. To make the loop count exactly fixed we switch the exit logic off
(`early_exit_threshold = None`, `early_exit_step = None`): the logits then always come from the last loop.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

DATA_DIR = Path(os.environ.get("LOOPTABLE_DATA", os.path.expanduser("~/looptable-data")))
DEFAULT_MODEL = DATA_DIR / "models" / "Ouro-1.4B"


def load_ouro(path: str | Path = DEFAULT_MODEL, dtype=torch.bfloat16, device="cuda", attn="sdpa"):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    path = str(path)
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    config.early_exit_threshold = None
    config.early_exit_step = None
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, config=config, trust_remote_code=True, torch_dtype=dtype, attn_implementation=attn
    )
    model.early_exit_threshold = None
    model.early_exit_step = None
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def core(model):
    """The inner OuroModel (the module that runs the loops), also through a peft wrapper."""
    for m in model.modules():
        if type(m).__name__ == "OuroModel":
            return m
    raise ValueError("no OuroModel inside this model")


def set_loops(model, loops: int) -> None:
    """Fix the number of loops (recurrent steps) for every following forward pass."""
    if loops < 1:
        raise ValueError("loops must be >= 1")
    inner = core(model)
    inner.config.total_ut_steps = loops
    inner.total_ut_steps = loops


def get_loops(model) -> int:
    return int(core(model).total_ut_steps)


def decoder_layers(model):
    return model.model.layers
