"""The token map of the table's hash (table/hasher.py), built from the base model's tokenizer files.

BASE_HF_DIR is a folder with the tokenizer and chat template of the base model (default models/base-hf).
"""
import os

from table.hasher import make_token_map

HF_DIR = os.environ.get("BASE_HF_DIR", os.path.join("models", "base-hf"))


def token_map():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    tm, _ = make_token_map(tok)
    return tm, tok.pad_token_id
