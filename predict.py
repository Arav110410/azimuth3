"""Drop-in replacement for azimuth.model_comparison.predict (Rule Set 2).

Same call signature and same numbers as the 2016 original, with no
scikit-learn, Biopython, pandas or Python 2 dependency.
"""
import numpy as np
import features
from model import RuleSet2

_cache = {}
def _model(name):
    if name not in _cache:
        _cache[name] = RuleSet2(name)
    return _cache[name]

def predict(seq, aa_cut=None, percent_peptide=None, pam_audit=True):
    seq = np.asarray(seq)
    use_pos = (aa_cut is not None and percent_peptide is not None
               and not np.any(np.asarray(percent_peptide) == -1))
    if use_pos:
        X = features.featurize(seq, percent_peptide=percent_peptide,
                               aa_cut=aa_cut, pam_audit=pam_audit)
        return _model('azimuth_rs2_model.npz').predict(X)
    X = features.featurize_nopos(seq, pam_audit=pam_audit)
    return _model('azimuth_rs2_nopos.npz').predict(X)
