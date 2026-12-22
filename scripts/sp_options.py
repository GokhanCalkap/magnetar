"""Serving-profile options for the raw /completion harnesses .

llama-server's /completion takes the reasoning-budget fields directly (tools/server/server-schema.cpp); the chat
endpoint fills them from the chat template. For Inkling 2 the thinking opens with <|content_thinking|> and closes
with <|end_message|>; when the budget runs out the server forces MESSAGE + <|end_message|>.
"""
BUDGET_MESSAGE = "\n\nI have thought about this enough. Now I will write the answer."


def add_args(ap):
    ap.add_argument("--min-p", type=float, default=0.0, help="min_p sampling (default 0: as before)")
    ap.add_argument("--budget", type=int, default=-1, help="reasoning budget in tokens (-1: off, as before)")
    ap.add_argument("--budget-message", default=BUDGET_MESSAGE)


def fields(a):
    f = {"min_p": a.min_p}
    if a.budget >= 0:
        f.update(reasoning_budget_tokens=a.budget, reasoning_budget_start_tag="<|content_thinking|>",
                 reasoning_budget_end_tags=["<|end_message|>"], reasoning_budget_message=a.budget_message)
    return f
