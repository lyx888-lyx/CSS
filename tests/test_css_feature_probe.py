import unittest
import numpy as np
from scripts.run_css_feature_probe import probe, SESSIONS, collect
from types import SimpleNamespace


class TestFeatureProbe(unittest.TestCase):
    def test_four_fold_oof_coverage(self):
        y=np.tile(np.arange(6),4)
        sessions=np.repeat(SESSIONS,6)
        x=np.eye(6,dtype=np.float32)[y]
        r=probe(x,y,sessions,1)
        self.assertEqual(r["pooled"]["utterances"],24)
        self.assertEqual(r["predictions"],y.tolist())
        self.assertTrue(r["all_converged"])
        for s in SESSIONS:
            self.assertEqual(r["folds"][s]["train_n"],18)
            self.assertEqual(r["folds"][s]["metrics"]["utterances"],6)

    def test_nontrain_dialogue_rejected(self):
        with self.assertRaises(ValueError):
            collect(SimpleNamespace(keys=["Ses05F_impro01"]),{})


if __name__=="__main__":
    unittest.main()
