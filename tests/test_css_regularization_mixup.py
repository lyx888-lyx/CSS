import unittest
import torch
from torch import nn
from torch.nn import functional as F

from research.css_fused_mixup import mixed_ce,FusedMixupHook,MIXUP_WEIGHT
from scripts.run_css_regularization_mixup import best_row,protocol,ARMS


class TestFusedMixup(unittest.TestCase):
    def test_weighted_soft_label_loss(self):
        f=torch.tensor([[[1.,2.],[3.,4.],[9.,9.]]],requires_grad=True)
        y=torch.tensor([[0,1,2]])
        mask=torch.tensor([[1,1,0]])
        layer=nn.Linear(2,3)
        w=torch.tensor([1.,2.,3.])
        perm=torch.tensor([1,0])
        lam=.7
        loss=mixed_ce(f,y,mask,layer,w,lam,perm)
        x=f[0,:2]
        lp=F.log_softmax(layer(lam*x+(1-lam)*x[perm]),dim=-1)
        soft=torch.tensor([[.7,.3,0.],[.3,.7,0.]])
        target=soft*w
        expected=-(lp*target).sum()/target.sum()
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        torch.testing.assert_close(f.grad[0,2],torch.zeros(2))
        self.assertIsNotNone(layer.weight.grad)

    def test_single_valid_turn(self):
        f=torch.randn(1,2,3,requires_grad=True)
        loss=mixed_ce(f,torch.tensor([[0,1]]),torch.tensor([[1,0]]),
                      nn.Linear(3,2),torch.ones(2),.5,torch.tensor([0]))
        self.assertEqual(float(loss.detach()),0.)
        loss.backward()
        torch.testing.assert_close(f.grad,torch.zeros_like(f))

    def test_hook_does_not_change_original_forward_or_global_rng(self):
        class FakeCSS(nn.Module):
            def __init__(self):
                super().__init__()
                self.all_output_layer=nn.Linear(3,2)
            def forward(self,x):
                return self.all_output_layer(x)
        model=FakeCSS()
        f=torch.randn(1,3,3,requires_grad=True)
        expected=model(f).detach()
        rng=torch.random.get_rng_state().clone()
        hook=FusedMixupHook(model,torch.ones(2),61078)
        try:
            pred=model(f)
            torch.testing.assert_close(pred.detach(),expected)
            aux=hook(model,torch.tensor([[0,1,0]]),None,torch.ones(1,3))
            self.assertEqual(hook.batches,1)
            self.assertIsNone(hook.feature)
            self.assertAlmostEqual(float(aux.detach()),MIXUP_WEIGHT*hook.loss_sum,places=6)
            self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
            (pred.mean()+aux).backward()
            self.assertTrue(torch.isfinite(f.grad).all())
        finally:
            hook.close()
        torch.testing.assert_close(model(f).detach(),expected)

    def test_frozen_selection_and_arms(self):
        rows=[{"epoch":1,"valid_wf1":None},{"epoch":5,"valid_wf1":70.},
              {"epoch":10,"valid_wf1":71.},{"epoch":15,"valid_wf1":71.}]
        self.assertEqual(best_row(rows)["epoch"],10)
        self.assertEqual([protocol(a)["optimizer"] for a in ARMS],
                         ["Adam","AdamW","Adam","AdamW"])
        self.assertEqual([protocol(a)["mixup"] for a in ARMS],
                         [False,False,True,True])


if __name__=="__main__":
    unittest.main()
