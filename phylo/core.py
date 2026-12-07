"""Contract phylogenetics: recover which document was copied from which.

Law firms and companies don't draft from scratch: they copy the last deal and edit it.
After a few years, a folder of executed contracts is a family tree that nobody wrote
down. phylo reconstructs it:

1. split each document into clauses and represent each clause as a set of word 3-shingles
2. distance(A, B) = "edit mass": for every clause, 1 - its best Jaccard match in the
   other document, summed over both sides and halved. One edited clause costs about one
   unit, so distances add up along a chain of copies, roughly like a tree metric.
3. the family tree is the minimum spanning tree of that distance matrix, rooted at the
   template (given, or the medoid of the corpus)
4. every edge is annotated with the clause-level mutations, and every clause variant is
   traced back to the document where it first appeared ("blame")
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_NUMBERING = re.compile(r"^\s*(?:Section\s+|Article\s+|§\s*)?\d+(?:\.\d+)*[.)]?\s*", re.I)
_WORD = re.compile(r"[a-z0-9]+(?:['.-][a-z0-9]+)*")


def split_clauses(text: str) -> list[str]:
    """Paragraphs, or numbered lines, with the numbering stripped (renumbering after an
    insertion shouldn't count as a change)."""
    lines = [l.rstrip() for l in text.splitlines()]
    blocks, cur = [], []
    for l in lines:
        starts_new = bool(re.match(r"^\s*(?:Section\s+|Article\s+|§\s*)?\d+(?:\.\d+)*[.)]?\s+\S", l, re.I))
        if (not l.strip() or starts_new) and cur:
            blocks.append(" ".join(cur))
            cur = []
        if l.strip():
            cur.append(l.strip())
    if cur:
        blocks.append(" ".join(cur))
    out = [_NUMBERING.sub("", b).strip() for b in blocks]
    return [b for b in out if len(b.split()) >= 3]


def shingles(clause: str, k: int = 3) -> frozenset[str]:
    w = _WORD.findall(clause.lower())
    if len(w) < k:
        return frozenset([" ".join(w)])
    return frozenset(" ".join(w[i:i + k]) for i in range(len(w) - k + 1))


@dataclass
class Doc:
    name: str
    clauses: list[str]
    sh: list[frozenset[str]]

    @classmethod
    def from_text(cls, name: str, text: str) -> "Doc":
        cl = split_clauses(text)
        return cls(name, cl, [shingles(c) for c in cl])


def jaccard_matrix(a: list[frozenset], b: list[frozenset]) -> np.ndarray:
    m = np.zeros((len(a), len(b)))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            u = len(x | y)
            m[i, j] = len(x & y) / u if u else 1.0
    return m


ORDER_WEIGHT = 0.5


def _lcs(xs: list[int]) -> int:
    """Length of the longest increasing subsequence = clauses that kept their relative order."""
    import bisect
    tails: list[int] = []
    for x in xs:
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(tails)


def distance(a: Doc, b: Doc) -> float:
    """Content edit mass, plus ORDER_WEIGHT per clause that moved relative to the others."""
    if not a.sh or not b.sh:
        return float(max(len(a.sh), len(b.sh)))
    m = jaccard_matrix(a.sh, b.sh)
    content = ((1 - m.max(axis=1)).sum() + (1 - m.max(axis=0)).sum()) / 2
    # order: for clauses of A that have a confident match in B, where did they land?
    best = m.argmax(axis=1)
    landed = [int(best[i]) for i in range(len(a.sh)) if m[i, best[i]] >= 0.5]
    moved = len(landed) - _lcs(landed)
    return float(content + ORDER_WEIGHT * moved)


def distance_matrix(docs: list[Doc]) -> np.ndarray:
    n = len(docs)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = distance(docs[i], docs[j])
    return d


def minimum_spanning_tree(d: np.ndarray, root: int) -> dict[int, int]:
    """Prim's algorithm grown from the root, so edges come out already directed:
    returns {child: parent}."""
    n = len(d)
    parent = {}
    in_tree = np.zeros(n, bool)
    in_tree[root] = True
    best = d[root].copy()
    best_from = np.full(n, root)
    for _ in range(n - 1):
        cand = np.where(~in_tree, best, np.inf)
        v = int(np.argmin(cand))
        parent[v] = int(best_from[v])
        in_tree[v] = True
        closer = d[v] < best
        best = np.where(closer, d[v], best)
        best_from = np.where(closer, v, best_from)
    return parent


def medoid(d: np.ndarray) -> int:
    return int(np.argmin(d.sum(axis=1)))


# ------------------------------------------------------------------ annotations

@dataclass
class Mutation:
    kind: str  # "modified" | "added" | "removed"
    before: str
    after: str

    def describe(self, width: int = 90) -> str:
        if self.kind == "added":
            return f"+ {self.after[:width]}"
        if self.kind == "removed":
            return f"- {self.before[:width]}"
        return "~ " + word_diff(self.before, self.after)[:width * 2]


def word_diff(a: str, b: str) -> str:
    aw, bw = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        if op == "equal":
            seg = aw[i1:i2]
            out.append(" ".join(seg) if len(seg) <= 6 else " ".join(seg[:3]) + " ... " + " ".join(seg[-3:]))
        else:
            if i2 > i1:
                out.append("[-" + " ".join(aw[i1:i2]) + "-]")
            if j2 > j1:
                out.append("{+" + " ".join(bw[j1:j2]) + "+}")
    return " ".join(out)


def mutations(parent: Doc, child: Doc, same: float = 0.999, match: float = 0.3) -> list[Mutation]:
    """Greedy one-to-one clause alignment, then report what changed parent -> child."""
    if not parent.sh or not child.sh:
        return [Mutation("added", "", c) for c in child.clauses] + [Mutation("removed", c, "") for c in parent.clauses]
    m = jaccard_matrix(parent.sh, child.sh)
    pairs, used_p, used_c = [], set(), set()
    for flat in np.argsort(-m, axis=None):
        i, j = divmod(int(flat), m.shape[1])
        if m[i, j] < match:
            break
        if i in used_p or j in used_c:
            continue
        used_p.add(i)
        used_c.add(j)
        pairs.append((i, j))
    out = [Mutation("modified", parent.clauses[i], child.clauses[j]) for i, j in sorted(pairs, key=lambda p: p[1])
           if m[i, j] < same]
    out += [Mutation("added", "", child.clauses[j]) for j in range(len(child.clauses)) if j not in used_c]
    out += [Mutation("removed", parent.clauses[i], "") for i in range(len(parent.clauses)) if i not in used_p]
    return out


@dataclass
class Phylogeny:
    docs: list[Doc]
    d: np.ndarray
    root: int
    parent: dict[int, int]

    @classmethod
    def build(cls, docs: list[Doc], root: str | None = None) -> "Phylogeny":
        if len(docs) < 2:
            raise ValueError("need at least two documents")
        d = distance_matrix(docs)
        names = [x.name for x in docs]
        r = names.index(root) if root else medoid(d)
        return cls(docs, d, r, minimum_spanning_tree(d, r))

    def children(self, i: int) -> list[int]:
        return sorted((c for c, p in self.parent.items() if p == i), key=lambda c: self.docs[c].name)

    def depth_order(self) -> list[int]:
        order, frontier = [], [self.root]
        while frontier:
            order.extend(frontier)
            frontier = [c for f in frontier for c in self.children(f)]
        return order

    def ascii(self, show_mutations: bool = True, max_mut: int = 4) -> str:
        lines: list[str] = []

        def walk(i: int, prefix: str, last: bool, top: bool) -> None:
            name = self.docs[i].name
            if top:
                lines.append(f"{name}  (root)")
            else:
                dist = self.d[i, self.parent[i]]
                lines.append(f"{prefix}{'`-- ' if last else '|-- '}{name}  (d={dist:.2f})")
            sub = prefix + ("" if top else ("    " if last else "|   "))
            if show_mutations and not top:
                muts = mutations(self.docs[self.parent[i]], self.docs[i])
                for mu in muts[:max_mut]:
                    lines.append(f"{sub}      {mu.describe()}")
                if len(muts) > max_mut:
                    lines.append(f"{sub}      ... {len(muts) - max_mut} more")
            kids = self.children(i)
            for k, c in enumerate(kids):
                walk(c, sub, k == len(kids) - 1, False)

        walk(self.root, "", True, True)
        return "\n".join(lines)

    def mermaid(self) -> str:
        out = ["flowchart TD"]
        for c, p in sorted(self.parent.items()):
            n = len(mutations(self.docs[p], self.docs[c]))
            out.append(f'  {_id(self.docs[p].name)}["{self.docs[p].name}"] -->|{n} changes| '
                       f'{_id(self.docs[c].name)}["{self.docs[c].name}"]')
        return "\n".join(out)

    def blame(self, query: str, threshold: float = 0.8) -> list[tuple[str, float, str]]:
        """Where does wording like `query` first appear? Walks the tree from the root and
        returns, per lineage, the first document whose best-matching clause is similar
        enough - i.e. the document that introduced that variant."""
        q = shingles(query)
        hits = []

        def contain(sh: list[frozenset]) -> list[float]:
            # share of the query's shingles found in each clause, so a fragment can match a long clause
            return [len(q & s) / len(q) if q else 0.0 for s in sh]

        for i in self.depth_order():
            doc = self.docs[i]
            sims = contain(doc.sh)
            if not sims:
                continue
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                p = self.parent.get(i)
                inherited = False
                if p is not None:
                    psims = contain(self.docs[p].sh)
                    inherited = bool(psims) and max(psims) >= sims[j] - 1e-9
                if not inherited:
                    hits.append((doc.name, round(sims[j], 3), doc.clauses[j]))
        return hits


def _id(name: str) -> str:
    return re.sub(r"\W", "_", name)


def load_folder(folder: str | Path, pattern: str = "*.txt") -> list[Doc]:
    paths = sorted(Path(folder).glob(pattern))
    return [Doc.from_text(p.stem, p.read_text(encoding="utf-8")) for p in paths]
