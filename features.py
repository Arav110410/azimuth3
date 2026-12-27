"""Azimuth / Doench 2016 Rule Set 2 featurisation, ported to Python 3.
Column order reproduces CPython 2.7 dict iteration (see py2dict)."""
import itertools, warnings
import numpy as np
import tm_staluc_real as _mt
from py2dict import py2_dict_order

RAW_ALPHABET = ['A', 'T', 'C', 'G']

def alphabet(order):
    return ["".join(p) for p in itertools.product(RAW_ALPHABET, repeat=order)]

def nuc_features(seq, order):
    """Return (position_dependent, position_independent) one-hot vectors."""
    alpha = alphabet(order)
    idx = {a: i for i, a in enumerate(alpha)}
    npos = len(seq) - order + 1
    pd = np.zeros(len(alpha) * npos)
    pi = np.zeros(len(RAW_ALPHABET) ** order)
    for p in range(npos):
        k = idx[seq[p:p + order]]
        pd[k + p * len(alpha)] = 1.0
        pi[k] += 1.0
    return pd, pi

def count_gc(seq):
    return len(seq[4:24].replace('A', '').replace('T', ''))

# The original builds the NGGX block with pandas.concat onto an EMPTY
# DataFrame, which outer-joins and therefore SORTS the index. The columns
# are named NGGX<2mer>_0, so the block ends up in lexicographic 2-mer order
# (AA,AC,AG,AT,...) rather than the ATCG-product order used everywhere else.
_NGGX_ALPHA = [a + b for a, b in itertools.product(RAW_ALPHABET, repeat=2)]
_NGGX_PERM = [_NGGX_ALPHA.index(n) for n in sorted(_NGGX_ALPHA)]

def nggx(seq, pam_audit=True):
    if pam_audit and seq[25:27] != "GG":
        raise ValueError("expected GG at 25:27, found %r" % seq[25:27])
    nx = seq[24] + seq[27]
    pd, _ = nuc_features(nx, 2)       # order-2 over a 2-mer -> 16 features
    return pd[_NGGX_PERM]

def tm_features(seq, pam_audit=True):
    if pam_audit and seq[25:27] != "GG":
        raise ValueError("expected GG at 25:27, found %r" % seq[25:27])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array([
            _mt.Tm_staluc(seq, rna=False),
            _mt.Tm_staluc(seq[19:24], rna=False),
            _mt.Tm_staluc(seq[11:19], rna=False),
            _mt.Tm_staluc(seq[6:11], rna=False),
        ])

# insertion order as in featurize_data()
INSERTION_ORDER = ['_nuc_pd_Order1', '_nuc_pi_Order1', '_nuc_pd_Order2', '_nuc_pi_Order2',
                   'gc_above_10', 'gc_below_10', 'gc_count',
                   'Percent Peptide', 'Amino Acid Cut position', 'Percent Peptide <50%',
                   'NGGX', 'Tm']
COLUMN_ORDER = py2_dict_order(INSERTION_ORDER)

def featurize(seqs, percent_peptide=None, aa_cut=None, pam_audit=True):
    seqs = list(seqs)
    n = len(seqs)
    if percent_peptide is None:
        percent_peptide = np.full(n, -1.0)
    if aa_cut is None:
        aa_cut = np.full(n, -1.0)
    percent_peptide = np.asarray(percent_peptide, float)
    aa_cut = np.asarray(aa_cut, float)

    blocks = {k: [] for k in INSERTION_ORDER}
    for i, s in enumerate(seqs):
        if len(s) != 30:
            raise ValueError("expected a 30-mer, got length %d" % len(s))
        pd1, pi1 = nuc_features(s, 1)
        pd2, pi2 = nuc_features(s, 2)
        gc = count_gc(s)
        blocks['_nuc_pd_Order1'].append(pd1)
        blocks['_nuc_pi_Order1'].append(pi1)
        blocks['_nuc_pd_Order2'].append(pd2)
        blocks['_nuc_pi_Order2'].append(pi2)
        blocks['gc_above_10'].append([1.0 if gc > 10 else 0.0])
        blocks['gc_below_10'].append([1.0 if gc < 10 else 0.0])
        blocks['gc_count'].append([float(gc)])
        blocks['Percent Peptide'].append([percent_peptide[i]])
        blocks['Amino Acid Cut position'].append([aa_cut[i]])
        blocks['Percent Peptide <50%'].append([1.0 if percent_peptide[i] < 50 else 0.0])
        blocks['NGGX'].append(nggx(s, pam_audit))
        blocks['Tm'].append(tm_features(s, pam_audit))
    return np.hstack([np.asarray(blocks[k], float) for k in COLUMN_ORDER])


# --- nopos variant: gene-position blocks absent, so a different dict order ---
INSERTION_ORDER_NOPOS = ['_nuc_pd_Order1', '_nuc_pi_Order1', '_nuc_pd_Order2', '_nuc_pi_Order2',
                         'gc_above_10', 'gc_below_10', 'gc_count', 'NGGX', 'Tm']
COLUMN_ORDER_NOPOS = py2_dict_order(INSERTION_ORDER_NOPOS)

def featurize_nopos(seqs, pam_audit=True):
    seqs = list(seqs)
    blocks = {k: [] for k in INSERTION_ORDER_NOPOS}
    for s in seqs:
        if len(s) != 30:
            raise ValueError("expected a 30-mer, got length %d" % len(s))
        pd1, pi1 = nuc_features(s, 1)
        pd2, pi2 = nuc_features(s, 2)
        gc = count_gc(s)
        blocks['_nuc_pd_Order1'].append(pd1); blocks['_nuc_pi_Order1'].append(pi1)
        blocks['_nuc_pd_Order2'].append(pd2); blocks['_nuc_pi_Order2'].append(pi2)
        blocks['gc_above_10'].append([1.0 if gc > 10 else 0.0])
        blocks['gc_below_10'].append([1.0 if gc < 10 else 0.0])
        blocks['gc_count'].append([float(gc)])
        blocks['NGGX'].append(nggx(s, pam_audit))
        blocks['Tm'].append(tm_features(s, pam_audit))
    return np.hstack([np.asarray(blocks[k], float) for k in COLUMN_ORDER_NOPOS])
