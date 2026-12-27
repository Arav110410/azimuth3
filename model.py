"""Rule Set 2 gradient-boosted tree ensemble, extracted from Azimuth's
2016 scikit-learn 0.17 pickle. No scikit-learn dependency."""
import numpy as np, os
_D = os.path.dirname(os.path.abspath(__file__))

class RuleSet2:
    def __init__(self, path=None):
        z = np.load(path or os.path.join(_D, 'azimuth_rs2_model.npz'))
        self.n = int(z['n_trees']); self.lr = float(z['learning_rate'])
        self.prior = float(z['prior'])
        self.nodes = [z['nodes_%d' % i] for i in range(self.n)]
        self.vals = [z['vals_%d' % i] for i in range(self.n)]

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        out = np.full(len(X), self.prior)
        for nd, vv in zip(self.nodes, self.vals):
            left, right = nd['left_child'], nd['right_child']
            feat, thr = nd['feature'], nd['threshold']
            for r in range(len(X)):
                i = 0
                while left[i] != -1:
                    i = left[i] if X[r, feat[i]] <= thr[i] else right[i]
                out[r] += self.lr * vv[i]
        return out
