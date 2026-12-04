import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from model import PGM
from research.css_primary_objective import objective_weights, primary_training, mean_stats


class TestPrimaryObjective(unittest.TestCase):
    def test_simplex(self):
        a=torch.tensor([.2,.3,.5])
        torch.testing.assert_close(objective_weights(a,"pgm_fused_priority"),torch.tensor([.6,.15,.25]))
        torch.testing.assert_close(objective_weights(a,"fused_only"),torch.tensor([1.,0.,0.]))

    def test_train_scope_and_gradients(self):
        for arm,expected in (("pgm_fused_priority",[.6,.15,.25]),("fused_only",[1.,0.,0.])):
            trainer=SimpleNamespace(PGM=PGM)
            losses=[torch.tensor(float(i+1),requires_grad=True) for i in range(3)]
            alpha=torch.tensor([.2,.3,.5])
            with patch.object(PGM,"forward",return_value=(sum(losses),alpha,losses)):
                with primary_training(trainer,arm) as stats:
                    total,beta,_=trainer.PGM(None,None)(None,None,None,None)
                    total.backward()
                    torch.testing.assert_close(beta,torch.tensor(expected))
                    for x,w in zip(losses,expected):
                        self.assertAlmostEqual(float(x.grad) if x.grad is not None else 0.,w,places=6)
                    self.assertEqual(mean_stats(stats)["batches"],1)
                self.assertIs(trainer.PGM,PGM)

    def test_restore_on_exception(self):
        trainer=SimpleNamespace(PGM=PGM)
        with self.assertRaises(RuntimeError):
            with primary_training(trainer,"fused_only"):
                raise RuntimeError("intentional")
        self.assertIs(trainer.PGM,PGM)

    def test_old_arm_unchanged(self):
        trainer=SimpleNamespace(PGM=PGM)
        with primary_training(trainer,"original") as stats:
            self.assertIsNone(stats)
            self.assertIs(trainer.PGM,PGM)
        self.assertIsNone(mean_stats(stats))


if __name__=="__main__":
    unittest.main()
