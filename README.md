# azimuth3 — Doench 2016 Rule Set 2, exactly, on modern Python

A standalone, dependency-light implementation of [Azimuth](https://github.com/MicrosoftResearch/Azimuth)
(Doench et al. 2016, "Rule Set 2") — the most widely cited CRISPR guide-efficiency
model. Reproduces the original's predictions **exactly**: all 947 guides in the
project's own test fixture match to within 5e-10, for both saved models.

Requires Python 3 and numpy. Nothing else — no scikit-learn, Biopython or pandas.

```python
from predict import predict
import numpy as np

seqs = np.array(['AAAAAAAAAAAAAAAAAAATGCAGCGGGAG'])   # 30-mers, GG at [25:27]
predict(seqs)                                         # sequence only -> nopos model
predict(seqs, aa_cut=np.array([181]),                 # with gene position
              percent_peptide=np.array([50]))         #               -> full model
```

## Why this exists

The original was archived by Microsoft in June 2024. It is Python 2, and its
`setup.py` pins `scikit-learn<0.18` (2016). `pip install azimuth` still succeeds
today and then raises `SyntaxError` on first import, which is worse than failing
outright.

**This is not the first Python 3 port.** [CRISPOR](https://github.com/maximilianh/crisporWebsite)
ships a working one in `bin/Azimuth-2.0/`, and it is correct — I checked. Two
things distinguish this package:

* It is standalone and installable, rather than vendored inside a web
  application, and it drops the scikit-learn, Biopython and pandas dependencies.
* CRISPOR's bundled model was **refit** under scikit-learn 1.0.2. It is very
  close to the original but not identical: on the 947-guide fixture, 0.7% of
  guides differ by more than 2% (max 5.5%). This package extracts the original
  2016 model unchanged, so it answers "what did Doench 2016 actually predict".

Use CRISPOR's if you want a maintained tool inside a full design pipeline. Use
this one if you want the original numbers, or a reference to check another
implementation against.

## How it works

* `model.py` — the gradient-boosted ensemble (100 trees, ~1,500 nodes, depth 3)
  read straight out of the 2016 pickles. Those pickles reference
  `sklearn.ensemble.gradient_boosting`, renamed in scikit-learn 0.22, and
  `MeanEstimator`, deleted in 0.21, so they cannot be unpickled normally. The
  trees are extracted as raw arrays and evaluated directly.
* `features.py` — the 630-feature (627 for nopos) featurisation.
* `tm_staluc_real.py` — `Tm_staluc` vendored from Biopython 1.63, the last
  release before it became a wrapper around `Tm_NN`.
* `py2dict.py` — see below.

## Two traps

Both change the numbers silently rather than raising an error. If you are
reimplementing Rule Set 2, these are the two places to look first.

**1. Column order comes from a Python 2 dict.** The original calls
`concatenate_feature_sets(feature_sets)` with no explicit key order, so the
training matrix is laid out in CPython 2.7 hash order. Python 3 dicts are
insertion-ordered, so a port that preserves the syntax changes the semantics.
`py2dict.py` reimplements CPython 2.7's string hash and open-addressing table to
recover the original order, which is nothing like insertion order:

    gc_count, Amino Acid Cut position, _nuc_pd_Order2, _nuc_pd_Order1,
    gc_above_10, _nuc_pi_Order1, _nuc_pi_Order2, Percent Peptide <50%,
    Tm, gc_below_10, NGGX, Percent Peptide

Scoring the original model with insertion order instead gives Spearman -0.10
against the true scores — i.e. noise.

**2. The NGGX block is sorted; nothing else is.** Every other nucleotide block
uses the `ATCG` product order. `NGGX_interaction_feature` builds its block with
`pandas.concat` onto an *empty* DataFrame, which outer-joins and therefore sorts
the index. Since the columns are named `NGGX<2mer>_0`, that block alone ends up
in lexicographic order (`AA, AC, AG, AT, ...`).

This one is nasty. Get it wrong and 579/947 guides are still exactly right,
the rest are off by up to 0.04, and the Pearson correlation is 0.992. It looks
fine. Check exact values, not correlation.

## Validation

`test_port.py` is the two tests from the original repo
(`azimuth/tests/test_saved_models.py`), run against this implementation using
its shipped 1000-guide fixture.

    test_predictions_nopos: PASS | 947/947 exact | max err 5.00e-10
    test_predictions_pos  : PASS | 947/947 exact | max err 5.00e-10

## Licence and attribution

The model and the algorithm are the work of Doench, Fusi, Listgarten and
colleagues (Nat Biotechnol 2016, doi:10.1038/nbt.3437); the original Azimuth
code and the saved models are BSD-3 licensed by Microsoft Research, and the
extracted model weights here are derived from them. `tm_staluc_real.py` is from
Biopython 1.63 and carries the Biopython licence. This package is released under
the same terms. Please cite the original paper, not this repository.
