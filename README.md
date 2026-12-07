# phylo

**Phylogenetics for contracts.** Nobody drafts from scratch: they copy the last deal
and edit it. After a few years, a folder of signed agreements is a family tree that
nobody wrote down. phylo works it out from the text alone, then answers questions like
*"which deal did this liability cap come from?"*

```
$ python -m phylo tree examples/corpus --root deal_341
deal_341  (root)
|-- deal_120  (d=0.31)
|         ~ Fees. Client shall ... Statement of Work [-within-] {+no later than+} 30 days after ...
|   `-- deal_662  (d=1.00)
|             + Dispute Resolution. The parties shall attempt to resolve any dispute by negotiation for 45
|             - Warranty. Consultant warrants that the services will be performed in a professional manner
|-- deal_205  (d=0.88)
|   `-- deal_838  (d=0.94)
|             ~ Intellectual Property. All ... the property of {+Consultant, licensed to+} Client on payment in full.
...
vs truth.json: 100% of parent links correct (100% ignoring direction)

$ python -m phylo blame examples/corpus "resolve any dispute by negotiation" --root deal_341
Wording like 'resolve any dispute by negotiation' was introduced in:
  deal_205  ...  deal_662  ...  deal_192
```

That `blame` result is real *convergent evolution*: three lawyers added the same
dispute clause independently in three separate branches. That's worth knowing when
someone says "it's standard, it's in all our deals".

## How it works (unsupervised, no API, no training data)

1. **Clauses -> shingle sets.** Each clause becomes a set of word 3-grams, with
   numbering stripped, because renumbering after an insertion isn't a change.
2. **Edit-mass distance.** For every clause, take 1 minus its best Jaccard match in the
   other document, sum over both sides and halve it, then add 0.5 per clause that moved
   relative to the rest (computed from the longest increasing subsequence). One edit costs
   about one unit, so distances add up along a chain of copies, which is what tree
   reconstruction needs.
3. **Tree = minimum spanning tree** grown from the root with Prim's algorithm. Unlike
   biology, ancestors are usually *in the folder* (you kept the old deals), so an MST is
   the right estimator, not neighbor-joining.
4. **Annotations.** Each edge gets a word-level diff of what changed; `blame` walks the
   tree and reports every document where a wording first appears without being inherited.

## Evaluation

`phylo/evolve.py` simulates drafting history: it starts from a 15-clause template and
copies random earlier deals with 1-5 edits each (number changes, rewording, added and
removed clauses, reordering), recording the true parent. `python -m phylo bench`
(5 random histories per row):

| docs | edits per copy | parent links correct, template known | template guessed: directed | undirected |
|---|---|---|---|---|
| 20 | 1-3 | 0.947 | 0.884 | 0.937 |
| 40 | 1-3 | 0.990 | 0.964 | 0.990 |
| 40 | 2-5 | 0.974 | 0.944 | 0.979 |
| 80 | 1-4 | 0.964 | 0.954 | 0.967 |

**Rooting is the weak spot.** Without `--root`, phylo guesses the medoid as the
template, and that guess is usually wrong. I also tried parsimony-style rules (the root
should be made of the most widely shared variants), and they did worse, because one heavily
copied early deal can outnumber the original. If you know the template, pass `--root`.

The synthetic histories come from my own mutation model. Real drafting also involves
merging two precedents into one, which a tree can't represent.

## Usage

```bash
pip install numpy
python -m phylo tree  path/to/contracts --root our_template        # one .txt per contract
python -m phylo tree  path/to/contracts --mermaid > tree.mmd
python -m phylo tree  path/to/contracts --json
python -m phylo blame path/to/contracts "liability shall not exceed" --root our_template
python -m phylo demo  --n 30 --seed 1 --out my_corpus              # synthetic corpus + truth.json
python -m phylo bench
python -m unittest -v
```

*Not legal advice.*
