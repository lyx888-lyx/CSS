import unittest
import random
import numpy as np
import torch
from scripts.run_css_author_weight_averaging import shadow_state, verify_replay, averages
from research.css_weight_averaging import frozen_cpu_state


class TestAuthorAveraging(unittest.TestCase):
    def test_shadow_restore_and_rng(self):
        model=torch.nn.Linear(2,1)
        model.train()
        raw=frozen_cpu_state(model)
        shadow={k:v+1 for k,v in raw.items()}
        param=model.weight
        rng=torch.random.get_rng_state().clone()
        np_rng=np.random.get_state()
        py_rng=random.getstate()
        with shadow_state(model,shadow,raw):
            torch.testing.assert_close(model.weight,shadow["weight"])
            self.assertFalse(model.training)
            torch.rand(3)
            np.random.rand(3)
            random.random()
        self.assertIs(model.weight,param)
        self.assertTrue(model.training)
        torch.testing.assert_close(model.weight,raw["weight"])
        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
        np.testing.assert_array_equal(np.random.get_state()[1],np_rng[1])
        self.assertEqual(np.random.get_state()[2],np_rng[2])
        self.assertEqual(random.getstate(),py_rng)

    def test_replay_guard(self):
        row=dict(epoch=1,train_wf1=1.,train_acc=2.,train_loss=3.,test_wf1=4.,test_acc=5.)
        verify_replay(row,dict(row))
        with self.assertRaises(RuntimeError):
            verify_replay(row,dict(row,test_wf1=4.01))

    def test_fixed_windows(self):
        a=averages()
        self.assertEqual(a["ema"].start,100)
        self.assertEqual(a["ema"].decay,.9)
        self.assertEqual(a["swa"].start,151)


if __name__=="__main__":
    unittest.main()
