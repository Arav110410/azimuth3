"""Equivalent of azimuth/tests/test_saved_models.py, run against the port."""
import csv, sys, unittest
import numpy as np
from predict import predict

FIXTURE = sys.argv[1] if len(sys.argv) > 1 else "1000guides.csv"

class PortTests(unittest.TestCase):
    def setUp(self):
        rows = list(csv.DictReader(open(FIXTURE)))
        self.g = np.array([r['guide'] for r in rows])
        self.aa = np.array([float(r['AA cut']) for r in rows])
        self.pp = np.array([float(r['Percent peptide']) for r in rows])
        self.t_nopos = np.array([float(r['truth nopos']) for r in rows])
        self.t_pos = np.array([float(r['truth pos']) for r in rows])

    def test_predictions_nopos(self):
        self.assertTrue(np.allclose(predict(self.g, None, None), self.t_nopos, atol=1e-3))

    def test_predictions_pos(self):
        self.assertTrue(np.allclose(predict(self.g, self.aa, self.pp), self.t_pos, atol=1e-3))

if __name__ == '__main__':
    unittest.main(argv=sys.argv[:1])
