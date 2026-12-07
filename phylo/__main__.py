"""phylo CLI.

  python -m phylo tree  examples/corpus --root deal_655
  python -m phylo blame examples/corpus "governed by the laws of the State of Delaware"
  python -m phylo demo  --n 12 --seed 4 --out examples/corpus
  python -m phylo bench
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from .core import Doc, Phylogeny, load_folder, mutations
from .evolve import evolve, score_tree


def cmd_tree(a) -> int:
    docs = load_folder(a.folder)
    ph = Phylogeny.build(docs, root=a.root)
    if a.mermaid:
        print(ph.mermaid())
        return 0
    if a.json:
        out = []
        for c, p in sorted(ph.parent.items(), key=lambda kv: docs[kv[0]].name):
            out.append({"child": docs[c].name, "parent": docs[p].name, "distance": round(float(ph.d[c, p]), 3),
                        "mutations": [m.__dict__ for m in mutations(docs[p], docs[c])]})
        print(json.dumps({"root": docs[ph.root].name, "edges": out}, indent=2))
        return 0
    if not a.root:
        print(f"(no --root given; guessed {docs[ph.root].name}, the medoid. Pass the template's name if you know it.)\n")
    print(ph.ascii(max_mut=a.max_mutations))
    truth_file = Path(a.folder) / "truth.json"
    if truth_file.exists():
        truth = json.loads(truth_file.read_text(encoding="utf-8"))["parents"]
        r = score_tree({docs[c].name: docs[p].name for c, p in ph.parent.items()}, truth)
        print(f"\nvs truth.json: {r['directed']:.0%} of parent links correct "
              f"({r['undirected']:.0%} ignoring direction)")
    return 0


def cmd_blame(a) -> int:
    ph = Phylogeny.build(load_folder(a.folder), root=a.root)
    hits = ph.blame(a.text, a.threshold)
    if not hits:
        print("no clause is similar enough; try a lower --threshold")
        return 1
    print(f"Wording like {a.text!r} was introduced in:")
    for name, sim, clause in hits:
        print(f"  {name}  (similarity {sim:.2f})\n      {clause}")
    return 0


def cmd_demo(a) -> int:
    texts, truth, logs = evolve(a.n, seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
    root = next(k for k, v in truth.items() if v is None)
    (out / "truth.json").write_text(json.dumps({"root": root, "parents": truth, "edits": logs}, indent=2),
                                    encoding="utf-8")
    print(f"wrote {a.n} documents to {out} (template: {root}); ground truth in truth.json")
    return 0


def cmd_bench(a) -> int:
    print(f"{'docs':>5} {'edits':>6} | {'root given':>10} | {'root guessed: directed':>22} {'undirected':>10}")
    for n, lo, hi in [(20, 1, 3), (40, 1, 3), (40, 2, 5), (80, 1, 4)]:
        given, guess_d, guess_u = [], [], []
        for seed in range(a.seeds):
            texts, truth, _ = evolve(n, seed=seed, min_edits=lo, max_edits=hi)
            docs = [Doc.from_text(k, v) for k, v in texts.items()]
            names = [d.name for d in docs]
            root = next(k for k, v in truth.items() if v is None)
            for known in (True, False):
                ph = Phylogeny.build(docs, root=root if known else None)
                r = score_tree({names[c]: names[p] for c, p in ph.parent.items()}, truth)
                if known:
                    given.append(r["directed"])
                else:
                    guess_d.append(r["directed"])
                    guess_u.append(r["undirected"])
        m = statistics.mean
        print(f"{n:>5} {f'{lo}-{hi}':>6} | {m(given):>10.3f} | {m(guess_d):>22.3f} {m(guess_u):>10.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="phylo", description="Recover the family tree of a folder of contracts.")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tree")
    t.add_argument("folder")
    t.add_argument("--root", help="name (file stem) of the original template, if known")
    t.add_argument("--mermaid", action="store_true")
    t.add_argument("--json", action="store_true")
    t.add_argument("--max-mutations", type=int, default=4)
    t.set_defaults(fn=cmd_tree)
    b = sub.add_parser("blame")
    b.add_argument("folder")
    b.add_argument("text")
    b.add_argument("--root")
    b.add_argument("--threshold", type=float, default=0.8)
    b.set_defaults(fn=cmd_blame)
    d = sub.add_parser("demo", help="generate a synthetic corpus with a known family tree")
    d.add_argument("--n", type=int, default=12)
    d.add_argument("--seed", type=int, default=4)
    d.add_argument("--out", default="examples/corpus")
    d.set_defaults(fn=cmd_demo)
    e = sub.add_parser("bench", help="score tree recovery on synthetic corpora")
    e.add_argument("--seeds", type=int, default=5)
    e.set_defaults(fn=cmd_bench)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
