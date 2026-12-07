import json
import statistics
import unittest
from pathlib import Path

from phylo.core import Doc, Phylogeny, distance, load_folder, minimum_spanning_tree, mutations, split_clauses
from phylo.evolve import BASE, evolve, render, score_tree

CORPUS = Path(__file__).parent.parent / "examples" / "corpus"


class CoreTests(unittest.TestCase):
    def test_split_strips_numbering(self):
        self.assertEqual(split_clauses("TITLE LINE HERE\n\n1. Alpha beta gamma.\n2. Delta epsilon zeta."),
                         ["TITLE LINE HERE", "Alpha beta gamma.", "Delta epsilon zeta."])

    def test_identical_docs_have_zero_distance(self):
        a = Doc.from_text("a", render(BASE))
        self.assertEqual(distance(a, Doc.from_text("b", render(BASE))), 0.0)

    def test_renumbering_is_free_but_reordering_is_not(self):
        a = Doc.from_text("a", render(BASE))
        swapped = list(BASE)
        swapped[3], swapped[4] = swapped[4], swapped[3]
        self.assertAlmostEqual(distance(a, Doc.from_text("b", render(swapped))), 0.5)

    def test_one_edit_costs_less_than_one_clause(self):
        edited = list(BASE)
        edited[1] = edited[1].replace("30", "45")
        d = distance(Doc.from_text("a", render(BASE)), Doc.from_text("b", render(edited)))
        self.assertGreater(d, 0)
        self.assertLess(d, 1)

    def test_mst_is_directed_from_root(self):
        import numpy as np
        d = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
        self.assertEqual(minimum_spanning_tree(d, 0), {1: 0, 2: 1})

    def test_mutations(self):
        b = list(BASE) + ["Escrow. Consultant shall deposit the source code with an escrow agent."]
        b[0] = b[0].replace("shall", "will")
        muts = mutations(Doc.from_text("p", render(BASE)), Doc.from_text("c", render(b)))
        self.assertEqual(sorted(m.kind for m in muts), ["added", "modified"])


class ReconstructionTests(unittest.TestCase):
    def test_recovers_synthetic_trees(self):
        accs = []
        for seed in range(3):
            texts, truth, _ = evolve(30, seed=seed)
            docs = [Doc.from_text(k, v) for k, v in texts.items()]
            root = next(k for k, v in truth.items() if v is None)
            ph = Phylogeny.build(docs, root=root)
            names = [d.name for d in docs]
            accs.append(score_tree({names[c]: names[p] for c, p in ph.parent.items()}, truth)["directed"])
        self.assertGreaterEqual(statistics.mean(accs), 0.9)

    def test_shipped_corpus_and_blame(self):
        truth = json.loads((CORPUS / "truth.json").read_text(encoding="utf-8"))
        docs = load_folder(CORPUS)
        ph = Phylogeny.build(docs, root=truth["root"])
        got = {docs[c].name: docs[p].name for c, p in ph.parent.items()}
        self.assertEqual(score_tree(got, truth["parents"])["directed"], 1.0)
        hits = [h[0] for h in ph.blame("resolve any dispute by negotiation")]
        introduced = sorted(k for k, v in truth["edits"].items() if "added 'Dispute Resolution'" in v)
        self.assertEqual(sorted(hits), introduced)

    def test_needs_two_documents(self):
        with self.assertRaises(ValueError):
            Phylogeny.build([Doc.from_text("a", render(BASE))])


if __name__ == "__main__":
    unittest.main()
