"""Synthetic facts the model cannot know: fictional people and companies, their biographies, and questions.

Inspired by the bioS data of "Physics of Language Models, Part 3.1" (Allen-Zhu and Li, arXiv 2309.14316): every
person's biography is written several times with different templates and sentence orders ("knowledge
augmentation"), and every sentence names the person in full. No code was copied from PhysicsLM4; this generator is
written from scratch, seeded and deterministic.

Layout:
- people: first + middle + last name (unique), birth date, birth city, university, field, employer;
- companies: name, headquarters city, founding year; a person's employer city is stored only on the company, so
  the two-hop question (where is the headquarters of the company X works for?) needs two facts;
- training text: 4 biographies per person, 3 descriptions per company; templates disjoint from question templates;
- questions: 5 single-hop per person (one per attribute) and 1 two-hop per person;
- split: people 20 / 80 into dev / held-out; question templates split per attribute into dev / held-out.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass

FIRST = """Elsa Marek Odile Tobin Ines Caspar Lena Bram Mirela Oswin Talia Ruben Greta Silas Noor Anselm Liesel
Dorian Ysolde Hugo Maren Quentin Saskia Lucan Ottilie Emrys Petra Joren Ilse Fabian Romy Cassius Wren Leopold
Signe Matthias Elodie Torben Zora Valentin Annika Gideon Fenna Corin Livia Aurel Hester Kasimir Brigid Lorcan Esme
Ivo Thea Severin Imke Dario Rosalind Konrad Liv Ambrose Neve Teodor Isolde Albin Marit Florian Juna Benedikt Elske
Raphael Inka Lysander Tamsin Emil Gesa Cyprian Henrike Oren Ada Mattis Wiebke Laurin Solveig""".split()
MIDDLE = """Morrow Ashby Calloway Penrose Hale Lindqvist Marlowe Ferris Thorne Whitlock Ellery Garrick Holloway
Vesper Kestrel Albright Dunmore Fairweather Greaves Hartigan Ingram Jessop Keswick Lockhart Merriman Northcott
Oakley Prescott Quarles Ravenscroft Sutcliffe Tremaine Underhill Vantongeren Waverley Yardley Ashworth Blakemore
Carrow Danforth Everly Fenwick Gilchrist Harrow Islington Jardine Kingsley Lomax Mayhew Nettleton""".split()
LAST = """Vance Okafor Lindberg Castellan Moravec Szabo Delacroix Brennan Halvorsen Nakamura Petrov Quintero Ruskin
Sorensen Tavares Uhlig Varga Wexler Yilmaz Zeller Abernathy Bellamy Cordova Drummond Esposito Falkner Grimaldi
Haverford Iwasaki Jankowski Kowalczyk Laszlo Marchetti Novak Oyelaran Pellegrino Quist Rasmussen Santangelo
Thornbury Ulrich Valdivia Weatherby Xanthos Yarrow Zielinski Achterberg Bohannon Ciprian Dragomir Eckhart
Fontaine Gallagher Hirvonen Ibarra Jovanovic Kerrigan Lindqvist Mendoza Nyberg Ostrowski Prendergast Ravelli
Strand Tiernan Umberger Vasquez Wainwright""".split()
CITIES = """Lyon Porto Graz Utrecht Tampere Aarhus Bilbao Gdansk Brno Ghent Bergen Turku Malmo Leipzig Toulouse
Bologna Seville Krakow Linz Basel Rotterdam Uppsala Cork Galway Dresden Nantes Valencia Genoa Riga Tartu Kaunas
Ljubljana Zagreb Plovdiv Cluj Debrecen Kosice Innsbruck Salzburg Bruges Antwerp Lille Bordeaux Granada Coimbra
Trieste Verona Odense Stavanger Oulu""".split()
UNI_STEMS = """Northbridge Eastmoor Coldwater Highfield Ravensmoor Stonehaven Ashgrove Brightwater Elmstead
Fallowmere Glenhaven Hollins Ironvale Juniper Kingsreach Larkspur Millbrook Newhaven Oakhurst Pinecrest
Queensbury Redcliffe Silverton Thornfield Umberleigh Valemont Westbury Yewbridge Alderbrook Briarwood
Copperfield Dunhallow Embervale Foxmoor Greywater Hartwell Ivywood Kestrelford Lindenhall Marrowdale""".split()
FIELDS = ["marine biology", "civil engineering", "medieval history", "organic chemistry", "economics",
          "linguistics", "astrophysics", "architecture", "philosophy", "statistics", "geology",
          "comparative literature", "mechanical engineering", "neuroscience", "anthropology", "musicology",
          "materials science", "political science", "applied mathematics", "art history", "biochemistry",
          "urban planning", "computer science", "oceanography", "classics", "psychology", "agronomy",
          "industrial design", "epidemiology", "sociology"]
CO_STEMS = """Varnex Quillon Brightlake Corvane Duskfield Emberline Fennick Galdor Halcyra Istrion Jorvane Kelvara
Lumora Mistral Novaro Orvexa Pellion Quorvex Ravella Sondral Tavrin Ulvane Veldra Wyncrest Xandor Yarrowby Zenthos
Aldren Borelli Cindral Dravex Elstow Fyrdale Gorvane Hessling Ivorne Jessamy Kordell Lavrenti Morvane Nerath
Ostrava Pyrric Quellan Rhodane Saltire Tolvane Umbris Vexley Wolden""".split()
CO_SUFFIX = ["Systems", "Labs", "Industries", "Analytics", "Robotics", "Foods", "Logistics", "Materials",
             "Biotech", "Instruments", "Software", "Energy", "Optics", "Textiles", "Media", "Dynamics"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

ATTRS = ["birth_date", "birth_city", "university", "field", "employer"]

# Training-text sentence templates: several per attribute, used to build biographies. {n} is the full name.
BIO_SENTENCES = {
    "birth_date": ["{n} was born on {birth_date}.", "{n} came into the world on {birth_date}.",
                   "{n}'s birthday is {birth_date}.", "The birth date of {n} is {birth_date}."],
    "birth_city": ["{n} was born in {birth_city}.", "{n} grew up in {birth_city}, the city of birth.",
                   "{n} spent early childhood in {birth_city}, where {n} was born.",
                   "{n}'s hometown is {birth_city}."],
    "university": ["{n} studied at {university}.", "{n} graduated from {university}.",
                   "{n} received a degree from {university}.", "{n} attended {university}."],
    "field": ["{n} specialised in {field}.", "{n} completed a degree in {field}.",
              "{n}'s academic focus was {field}.", "{n} chose {field} as a major."],
    "employer": ["{n} works for {employer}.", "{n} is employed by {employer}.",
                 "{n} has a job at {employer}.", "{n} joined the staff of {employer}."],
}
COMPANY_SENTENCES = [
    ["{c} is headquartered in {hq}.", "{c} was founded in {year}."],
    ["{c} was established in {year}.", "The headquarters of {c} are in {hq}."],
    ["Founded in {year}, {c} has its main office in {hq}."],
]

# Question templates (none of them appears in the training text). Index 0 of each list is the dev template.
QUESTION_TEMPLATES = {
    "birth_date": ["What is the birth date of {n}?", "When was {n} born?", "On what date was {n} born?",
                   "What day was {n} born on?", "Give the date of birth of {n}."],
    "birth_city": ["What is the birth city of {n}?", "In which city was {n} born?", "Where was {n} born?",
                   "Which city is the birthplace of {n}?", "Name the city where {n} was born."],
    "university": ["Which university did {n} attend?", "Where did {n} go to university?",
                   "What university did {n} study at?", "Name the university {n} attended.",
                   "From which university did {n} graduate?"],
    "field": ["What did {n} study?", "What field did {n} study?", "What was {n}'s field of study?",
              "In what subject did {n} take a degree?", "Which academic field did {n} pursue?"],
    "employer": ["Which company does {n} work for?", "Who is {n}'s employer?", "Where does {n} work?",
                 "Which company employs {n}?", "Name the employer of {n}."],
    "two_hop": ["In which city is the headquarters of the company {n} works for?",
                "Where is the employer of {n} headquartered?",
                "In what city is the company that employs {n} based?",
                "Which city hosts the headquarters of {n}'s employer?",
                "Name the headquarters city of the company where {n} works."],
}
N_DEV_TEMPLATES = 1

# Few-shot examples: fictional people who are never in the training text (separate name lists).
FEWSHOT_PEOPLE = [
    {"name": "Harriet Quell Ambrosine", "birth_date": "June 14, 1971", "birth_city": "Halden",
     "university": "University of Wintermere", "field": "botany", "employer": "Corrigan Shipping",
     "company_hq": "Narvik"},
    {"name": "Desmond Pike Oriel", "birth_date": "February 2, 1988", "birth_city": "Ferrol",
     "university": "University of Ashcombe", "field": "geography", "employer": "Talmont Paper",
     "company_hq": "Vigo"},
    {"name": "Margit Sorrel Kaye", "birth_date": "October 27, 1964", "birth_city": "Pecs",
     "university": "University of Dunmere", "field": "chemistry", "employer": "Bexwell Pharma",
     "company_hq": "Szeged"},
]
FEWSHOT_QUESTIONS = [  # (person index, attribute, question)
    (0, "birth_date", "What date was Harriet Quell Ambrosine born on?"),
    (1, "two_hop", "In which city does the company that employs Desmond Pike Oriel have its headquarters?"),
    (2, "university", "Which university did Margit Sorrel Kaye go to?"),
]


@dataclass
class Person:
    pid: int
    name: str
    birth_date: str
    birth_city: str
    university: str
    field: str
    employer: str
    split: str


@dataclass
class Company:
    cid: int
    name: str
    hq: str
    year: int


def _dates(rng, n):
    out = []
    for _ in range(n):
        y = rng.randint(1950, 2000)
        m = rng.randrange(12)
        d = rng.randint(1, MONTH_DAYS[m])
        out.append(f"{MONTHS[m]} {d}, {y}")
    return out


def build_world(n_people=1000, n_companies=100, seed=0, dev_frac=0.2):
    rng = random.Random(seed)
    stems = rng.sample(CO_STEMS, len(CO_STEMS))
    co_names = set()
    while len(co_names) < n_companies:
        co_names.add(f"{rng.choice(stems)} {rng.choice(CO_SUFFIX)}")
    co_names = sorted(co_names)
    rng.shuffle(co_names)
    companies = [Company(i, nm, rng.choice(CITIES), rng.randint(1890, 2015)) for i, nm in enumerate(co_names)]
    universities = [f"University of {s}" for s in UNI_STEMS]
    names = set()
    while len(names) < n_people:
        names.add(f"{rng.choice(FIRST)} {rng.choice(MIDDLE)} {rng.choice(LAST)}")
    names = sorted(names)
    rng.shuffle(names)
    dates = _dates(rng, n_people)
    n_dev = round(n_people * dev_frac)
    people = []
    for i, nm in enumerate(names):
        people.append(Person(
            pid=i, name=nm, birth_date=dates[i], birth_city=rng.choice(CITIES),
            university=rng.choice(universities), field=rng.choice(FIELDS),
            employer=rng.choice(companies).name, split="dev" if i < n_dev else "heldout"))
    return people, companies


def biographies(person: Person, rng: random.Random, k=4):
    """k biographies, each with all five facts, a different template per attribute and a shuffled order."""
    facts = asdict(person)
    offsets = {a: rng.randrange(len(BIO_SENTENCES[a])) for a in ATTRS}  # each template once over 4 bios
    bios = []
    for j in range(k):
        order = ATTRS[:]
        rng.shuffle(order)
        sents = []
        for a in order:
            tmpl = BIO_SENTENCES[a][(j + offsets[a]) % len(BIO_SENTENCES[a])]
            sents.append(tmpl.format(n=person.name, **{a: facts[a]}))
        bios.append(" ".join(sents))
    return bios


def company_descriptions(c: Company):
    return [" ".join(s.format(c=c.name, hq=c.hq, year=c.year) for s in group) for group in COMPANY_SENTENCES]


def build_dataset(n_people=1000, n_companies=100, seed=0, bios_per_person=4):
    people, companies = build_world(n_people, n_companies, seed)
    rng = random.Random(seed + 1)
    co_by_name = {c.name: c for c in companies}
    docs = []  # training documents
    for p in people:
        for j, b in enumerate(biographies(p, rng, bios_per_person)):
            docs.append({"doc_id": f"p{p.pid}_b{j}", "kind": "bio", "pid": p.pid, "text": b})
    for c in companies:
        for j, t in enumerate(company_descriptions(c)):
            docs.append({"doc_id": f"c{c.cid}_d{j}", "kind": "company", "cid": c.cid, "text": t})
    questions = []
    qrng = random.Random(seed + 2)
    for p in people:
        lo, hi = (0, N_DEV_TEMPLATES) if p.split == "dev" else (N_DEV_TEMPLATES, None)
        for a in [*ATTRS, "two_hop"]:
            templates = QUESTION_TEMPLATES[a][lo:hi]
            t_idx = qrng.randrange(len(templates)) + lo
            q = QUESTION_TEMPLATES[a][t_idx].format(n=p.name)
            if a == "two_hop":
                co = co_by_name[p.employer]
                gold, support = co.hq, [f"p{p.pid}_b0", f"c{co.cid}_d0"]
            else:
                gold, support = getattr(p, a), [f"p{p.pid}_b0"]
            questions.append({"qid": f"p{p.pid}_{a}", "pid": p.pid, "split": p.split, "attr": a,
                              "hop": 2 if a == "two_hop" else 1, "template": t_idx, "question": q,
                              "gold": gold, "support": support})
    return {"people": [asdict(p) for p in people], "companies": [asdict(c) for c in companies],
            "docs": docs, "questions": questions,
            "meta": {"n_people": n_people, "n_companies": n_companies, "seed": seed,
                     "bios_per_person": bios_per_person}}


def cloze_items(dataset, pids=None):
    """Prefix-completion probes in the wording of the training text (for the overfit check)."""
    items = []
    for p in dataset["people"]:
        if pids is not None and p["pid"] not in pids:
            continue
        for a in ATTRS:
            tmpl = BIO_SENTENCES[a][0]
            prefix = tmpl.split("{" + a + "}")[0].format(n=p["name"]).rstrip()
            items.append({"pid": p["pid"], "attr": a, "prefix": prefix, "gold": p[a]})
    return items


# ---- prompts and scoring -------------------------------------------------------------------------------------

INSTRUCTION = "Answer each question with a short answer.\n\n"


def _fewshot_answer(fp, attr):
    return fp["company_hq"] if attr == "two_hop" else fp[attr]


def _fewshot_context(fp):
    p = Person(-1, fp["name"], fp["birth_date"], fp["birth_city"], fp["university"], fp["field"],
               fp["employer"], "fewshot")
    bio = biographies(p, random.Random(7), 1)[0]
    return bio, f"{fp['employer']} is headquartered in {fp['company_hq']}."


def build_prompt(question: str, context_docs: list[str] | None = None) -> str:
    """Few-shot completion prompt. With context_docs (arm A1) every example also carries its documents."""
    parts = [INSTRUCTION]
    for pi, attr, q in FEWSHOT_QUESTIONS:
        fp = FEWSHOT_PEOPLE[pi]
        if context_docs is not None:
            bio, co = _fewshot_context(fp)
            ctx = bio + (" " + co if attr == "two_hop" else "")
            parts.append(f"Context: {ctx}\n")
        parts.append(f"Question: {q}\nAnswer: {_fewshot_answer(fp, attr)}\n\n")
    if context_docs is not None:
        parts.append(f"Context: {' '.join(context_docs)}\n")
    parts.append(f"Question: {question}\nAnswer:")
    return "".join(parts)


_DATE_RE = [
    re.compile(r"^(?P<m>[a-z]+)\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y>\d{4})"),
    re.compile(r"^(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m>[a-z]+),?\s+(?P<y>\d{4})"),
]


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = s.split("\n")[0]
    s = re.sub(r"\s+", " ", s)
    for rx in _DATE_RE:
        m = rx.match(s)
        if m and m.group("m") in [x.lower() for x in MONTHS]:
            mi = [x.lower() for x in MONTHS].index(m.group("m")) + 1
            return f"{int(m.group('y')):04d}-{mi:02d}-{int(m.group('d')):02d}"
    s = re.sub(r"^(the)\s+", "", s)
    s = s.strip(" .,;:!?\"'")
    return s


def exact_match(pred: str, gold: str) -> bool:
    return normalize(pred) == normalize(gold)


def save_dataset(ds, path):
    with open(path, "w") as f:
        json.dump(ds, f)


def load_dataset(path):
    with open(path) as f:
        return json.load(f)
