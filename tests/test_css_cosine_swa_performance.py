import unittest
from scripts.run_css_cosine_swa_performance import (
    epoch_lr, protocol, EPOCHS, ARMS, PRIMARY, PAPER_WF1,
)


class TestCosineSWAPerformance(unittest.TestCase):
    def test_schedule_endpoints_and_monotonicity(self):
        self.assertEqual(epoch_lr(1),1e-4)
        self.assertEqual(epoch_lr(100),1e-4)
        self.assertAlmostEqual(epoch_lr(150),5.5e-5,places=12)
        self.assertAlmostEqual(epoch_lr(200),1e-5,places=12)
        self.assertTrue(all(epoch_lr(i)>=epoch_lr(i+1)
                            for i in range(1,EPOCHS)))
        for i in (0,201):
            with self.assertRaises(ValueError):
                epoch_lr(i)

    def test_frozen_protocol(self):
        p=protocol()
        self.assertEqual(p["epochs"]-p["swa_start"]+1,50)
        self.assertEqual(p["train_utterances"],5810)
        self.assertEqual(p["train_sessions"],[1,2,3,4])
        self.assertFalse(p["official_test_scored_during_training"])
        self.assertEqual(p["primary"],"swa_final")
        self.assertIn(PRIMARY,ARMS)
        self.assertEqual(PAPER_WF1,75.66)


if __name__=="__main__":
    unittest.main()
