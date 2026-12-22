"""Download the guard data once (download only) and save the sampled items to the data directory.

WikiText-103 test (Salesforce/wikitext, CC BY-SA 3.0) and ARC-Easy test (allenai/ai2_arc, CC BY-SA 4.0) are used
for evaluation only and are not redistributed in this repository.
"""

import json

from looptable.experiment import load_guard_data
from looptable.ouro import DATA_DIR

passages, arc = load_guard_data(n_wiki=200, n_arc=500, seed=0)
out = DATA_DIR / "data" / "guard_s0.json"
with open(out, "w") as f:
    json.dump({"wikitext_passages": passages, "arc_easy": arc}, f)
print("saved", out, len(passages), len(arc))
print(passages[0][:200])
print(arc[0])
