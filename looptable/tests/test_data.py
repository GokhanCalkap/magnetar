from looptable.data import (
    ATTRS,
    FEWSHOT_PEOPLE,
    QUESTION_TEMPLATES,
    build_dataset,
    build_prompt,
    cloze_items,
    exact_match,
    normalize,
)


def test_deterministic():
    assert build_dataset(50, 10, seed=1) == build_dataset(50, 10, seed=1)
    assert build_dataset(50, 10, seed=1) != build_dataset(50, 10, seed=2)


def test_counts_and_split():
    ds = build_dataset(100, 20, seed=0)
    assert len(ds["people"]) == 100
    assert len({p["name"] for p in ds["people"]}) == 100
    assert sum(p["split"] == "dev" for p in ds["people"]) == 20
    assert len(ds["questions"]) == 100 * 6
    bios = [d for d in ds["docs"] if d["kind"] == "bio"]
    assert len(bios) == 400


def test_every_bio_holds_all_facts():
    ds = build_dataset(30, 10, seed=0)
    people = {p["pid"]: p for p in ds["people"]}
    for d in ds["docs"]:
        if d["kind"] != "bio":
            continue
        p = people[d["pid"]]
        for a in ATTRS:
            assert p[a] in d["text"], (a, d["text"])


def test_question_templates_disjoint_from_training_text():
    ds = build_dataset(50, 10, seed=0)
    text = " ".join(d["text"] for d in ds["docs"])
    for templates in QUESTION_TEMPLATES.values():
        for t in templates:
            stem = t.split("{n}")[0].strip()
            if len(stem) > 12:
                assert stem not in text, stem


def test_dev_and_heldout_templates_are_separate():
    ds = build_dataset(200, 20, seed=0)
    for q in ds["questions"]:
        if q["split"] == "dev":
            assert q["template"] == 0
        else:
            assert q["template"] >= 1


def test_two_hop_gold_is_employer_hq():
    ds = build_dataset(40, 10, seed=0)
    co = {c["name"]: c for c in ds["companies"]}
    people = {p["pid"]: p for p in ds["people"]}
    for q in ds["questions"]:
        if q["attr"] == "two_hop":
            assert q["gold"] == co[people[q["pid"]]["employer"]]["hq"]
            assert len(q["support"]) == 2


def test_fewshot_people_not_in_training_text():
    ds = build_dataset(300, 50, seed=0)
    text = " ".join(d["text"] for d in ds["docs"])
    for fp in FEWSHOT_PEOPLE:
        assert fp["name"] not in text
        assert fp["employer"] not in text


def test_normalize_dates_and_case():
    assert normalize("March 3, 1985") == normalize("3 March 1985") == "1985-03-03"
    assert normalize(" march 3rd, 1985.") == "1985-03-03"
    assert exact_match("Lyon.", "Lyon")
    assert exact_match("the University of Northbridge", "University of Northbridge")
    assert not exact_match("Lyon, France", "Lyon")


def test_prompts():
    p = build_prompt("Where was X born?")
    assert p.endswith("Question: Where was X born?\nAnswer:")
    assert "Context:" not in p
    p1 = build_prompt("Where was X born?", ["X was born in Lyon."])
    assert p1.count("Context:") == 4
    assert "Context: X was born in Lyon.\nQuestion: Where was X born?\nAnswer:" in p1


def test_cloze_items():
    ds = build_dataset(10, 5, seed=0)
    items = cloze_items(ds, pids={0, 1})
    assert len(items) == 10
    assert all(it["gold"] not in it["prefix"] for it in items)
