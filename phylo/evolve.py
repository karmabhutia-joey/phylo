"""Simulate how a contract template drifts as people copy and edit it.

Produces documents with a known family tree, so tree reconstruction can be scored.
"""
from __future__ import annotations

import random
import re

BASE = [
    "Services. Consultant shall provide the services described in each Statement of Work with due skill and care.",
    "Fees. Client shall pay Consultant the fees set out in each Statement of Work within 30 days after receipt of an undisputed invoice.",
    "Expenses. Client shall reimburse reasonable pre-approved travel expenses supported by receipts.",
    "Term. This Agreement starts on the Effective Date and continues for 12 months unless terminated earlier.",
    "Termination for Convenience. Either party may terminate this Agreement on 60 days' written notice.",
    "Termination for Cause. Either party may terminate this Agreement immediately if the other party commits a material breach and fails to cure it within 15 days.",
    "Confidentiality. Each party shall keep the other party's Confidential Information secret and use it only to perform this Agreement.",
    "Intellectual Property. All deliverables become the property of Client on payment in full.",
    "Warranty. Consultant warrants that the services will be performed in a professional manner consistent with industry standards.",
    "Limitation of Liability. Neither party's total liability shall exceed the fees paid in the 12 months before the claim.",
    "Indemnity. Consultant shall indemnify Client against third-party claims that the deliverables infringe intellectual property rights.",
    "Insurance. Consultant shall maintain professional indemnity insurance of at least 1,000,000 dollars.",
    "Non-Solicitation. Neither party shall solicit the other party's employees during the term and for 6 months afterwards.",
    "Governing Law. This Agreement is governed by the laws of the State of New York.",
    "Notices. Notices must be in writing and sent to the addresses set out above.",
]

OPTIONAL = [
    "Data Protection. Each party shall comply with applicable data protection laws when processing personal data.",
    "Subcontracting. Consultant may not subcontract any services without Client's prior written consent.",
    "Audit. Client may audit Consultant's records relating to the services once per year on 10 days' notice.",
    "Force Majeure. Neither party is liable for delay caused by events beyond its reasonable control.",
    "Dispute Resolution. The parties shall attempt to resolve any dispute by negotiation for 30 days before starting proceedings.",
    "Publicity. Neither party may issue a press release about this Agreement without the other party's consent.",
    "Anti-Bribery. Consultant shall comply with all applicable anti-bribery laws.",
    "Escrow. Consultant shall deposit the source code of the deliverables with an escrow agent.",
    "Most Favoured Customer. Consultant shall offer Client prices no less favourable than those offered to any other client.",
    "Step-In Rights. Client may take over the services temporarily if Consultant materially fails to perform.",
]

SUBSTITUTIONS = [
    ("shall", "will"), ("within", "no later than"), ("written notice", "notice in writing"),
    ("New York", "Delaware"), ("New York", "California"), ("reasonable", "documented"),
    ("immediately", "on written notice"), ("Either party", "Client"), ("Neither party's", "Consultant's"),
    ("the property of Client", "the property of Consultant, licensed to Client"),
    ("secret", "strictly confidential"), ("professional", "diligent and professional"),
    ("industry standards", "good industry practice"), ("third-party claims", "all claims"),
    ("undisputed invoice", "a valid invoice"), ("employees", "employees or contractors"),
]
NUMBERS = ["5", "7", "10", "14", "15", "30", "45", "60", "90", "6", "12", "18", "24", "2,000,000", "5,000,000"]


def render(clauses: list[str], title: str = "CONSULTING AGREEMENT") -> str:
    return title + "\n\n" + "\n\n".join(f"{i}. {c}" for i, c in enumerate(clauses, 1)) + "\n"


def mutate(clauses: list[str], rng: random.Random) -> tuple[list[str], str]:
    c = list(clauses)
    for _ in range(20):  # retry until something actually changes
        op = rng.choices(["number", "substitute", "add", "remove", "swap"], [4, 4, 2, 1, 1])[0]
        if op == "number":
            i = rng.randrange(len(c))
            nums = list(re.finditer(r"\d[\d,]*", c[i]))
            if not nums:
                continue
            m = rng.choice(nums)
            new = rng.choice([n for n in NUMBERS if n != m.group(0)])
            c[i] = c[i][:m.start()] + new + c[i][m.end():]
            return c, f"number in clause {i + 1}: {m.group(0)} -> {new}"
        if op == "substitute":
            i = rng.randrange(len(c))
            opts = [(a, b) for a, b in SUBSTITUTIONS if a in c[i]]
            if not opts:
                continue
            a, b = rng.choice(opts)
            c[i] = c[i].replace(a, b, 1)
            return c, f"clause {i + 1}: '{a}' -> '{b}'"
        if op == "add":
            opts = [o for o in OPTIONAL if o not in c]
            if not opts:
                continue
            new = rng.choice(opts)
            c.insert(rng.randrange(len(c) + 1), new)
            return c, f"added '{new.split('.')[0]}'"
        if op == "remove" and len(c) > 8:
            i = rng.randrange(len(c))
            gone = c.pop(i)
            return c, f"removed '{gone.split('.')[0]}'"
        if op == "swap" and len(c) > 2:
            i = rng.randrange(len(c) - 1)
            c[i], c[i + 1] = c[i + 1], c[i]
            return c, f"swapped clauses {i + 1} and {i + 2}"
    raise RuntimeError("could not mutate")


def evolve(n: int, seed: int = 0, min_edits: int = 1, max_edits: int = 3) -> tuple[dict[str, str], dict[str, str | None], dict[str, list[str]]]:
    """Returns ({name: text}, {name: true parent or None}, {name: edit log}).

    Names are random so that they don't reveal the order of creation."""
    rng = random.Random(seed)
    names = rng.sample(range(100, 1000), n)
    docs: list[list[str]] = [list(BASE)]
    parents: list[int | None] = [None]
    logs: list[list[str]] = [["original template"]]
    seen = {render(BASE)}
    while len(docs) < n:
        p = rng.randrange(len(docs))
        c, log = docs[p], []
        for _ in range(rng.randint(min_edits, max_edits)):
            c, what = mutate(c, rng)
            log.append(what)
        if render(c) in seen:
            continue
        seen.add(render(c))
        docs.append(c)
        parents.append(p)
        logs.append(log)
    label = [f"deal_{x}" for x in names]
    texts = {label[i]: render(d) for i, d in enumerate(docs)}
    truth = {label[i]: (label[p] if p is not None else None) for i, p in enumerate(parents)}
    return texts, truth, {label[i]: logs[i] for i in range(n)}


def score_tree(pred_parent: dict[str, str], truth: dict[str, str | None]) -> dict:
    """Directed accuracy: inferred parent == true parent.
    Undirected accuracy: the edge exists in the true tree in either direction."""
    true_edges = {frozenset((c, p)) for c, p in truth.items() if p}
    directed = sum(truth.get(c) == p for c, p in pred_parent.items())
    undirected = sum(frozenset((c, p)) in true_edges for c, p in pred_parent.items())
    n = max(1, len(pred_parent))
    return {"edges": len(pred_parent), "directed": round(directed / n, 3), "undirected": round(undirected / n, 3)}
