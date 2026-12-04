import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from research.css_text_concat import apply_text_concat, expand_text_projection, TEXT_FIELDS
from scripts.run_css_unified_author_protocol import method_config


class TestTextConcat(unittest.TestCase):
    def fixture(self):
        ds=SimpleNamespace(keys=["a"],videoLabels={"a":[0,1]},
                           videoIDs={"a":["a_0","a_1"]})
        for i,name in enumerate(TEXT_FIELDS):
            setattr(ds,name,{"a":np.full((2,1024),i+1,dtype=np.float32)})
        return ds

    def test_concatenation_keeps_order_and_original_blocks(self):
        ds=self.fixture()
        apply_text_concat(ds)
        self.assertEqual(ds.videoText["a"].shape,(2,4096))
        for i in range(4):
            np.testing.assert_array_equal(ds.videoText["a"][:,i*1024:(i+1)*1024],
                                          np.full((2,1024),i+1))
        self.assertEqual(ds.roberta2["a"].shape,(2,1024))
        self.assertEqual(ds.videoLabels["a"],[0,1])

    def test_invalid_block_fails_before_mutating_original(self):
        ds=self.fixture()
        ds.roberta3["a"]=np.zeros((1,1024))
        with self.assertRaises(ValueError):
            apply_text_concat(ds)
        self.assertEqual(ds.videoText["a"].shape,(2,1024))

    def test_projection_initial_equivalence_and_rng(self):
        old=nn.Conv1d(1024,5,1,bias=False)
        before=torch.random.get_rng_state().clone()
        new=expand_text_projection(old)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        torch.testing.assert_close(new.weight[:,:1024],old.weight,rtol=0,atol=0)
        self.assertEqual(int(torch.count_nonzero(new.weight[:,1024:])),0)
        x=torch.randn(2,4096,4)
        torch.testing.assert_close(new(x),old(x[:,:1024]),rtol=1e-4,atol=1e-5)
        new(torch.ones_like(x)).sum().backward()
        self.assertTrue((new.weight.grad[:,1024:]!=0).all())

    def test_method_config(self):
        a=method_config("text_concat")
        b=method_config("text_concat_history")
        self.assertEqual(a["text_dim"],4096)
        self.assertFalse(a["history_margin"])
        self.assertTrue(b["history_margin"])
        self.assertEqual(b["margin"],.5)
        self.assertEqual(b["loss_weight"],.1)
        self.assertEqual(method_config("original"),{})


if __name__=="__main__":
    unittest.main()
