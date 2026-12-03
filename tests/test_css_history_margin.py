import unittest
import torch
from torch import nn
from torch.nn.functional import one_hot
from research.css_history_margin import (
    previous_own_indices, transition_margin, TransitionMarginHook, WEIGHT,
)
from scripts.run_css_history_margin import protocol, best_row
from scripts.run_css_regularization_mixup import protocol as old_protocol


class TestHistoryMargin(unittest.TestCase):
    def test_previous_own_excludes_other_future_padding_and_other_dialogue(self):
        q=one_hot(torch.tensor([[0,1,0,0,1,0],[1,0,1,0,1,0]]),2).float()
        m=torch.tensor([[1,1,1,1,1,0],[1,1,1,0,0,0]])
        expected=torch.tensor([[-1,-1,0,2,1,-1],[-1,-1,0,-1,-1,-1]])
        torch.testing.assert_close(previous_own_indices(q,m),expected)

    def test_same_transition_different_competitor_and_gradient(self):
        z=torch.tensor([[[0.,0.,0.],[0.,0.,0.],[2.,3.,1.],[1.,1.,1.]]],
                       requires_grad=True)
        y=torch.tensor([[0,1,2,0]])
        q=one_hot(torch.tensor([[0,1,0,0]]),2).float()
        m=torch.tensor([[1,1,1,0]])
        h,hs=transition_margin(z,y,q,m,"history_margin")
        hard,ds=transition_margin(z,y,q,m,"hard_margin")
        self.assertAlmostEqual(float(h.detach()),1.5)
        self.assertAlmostEqual(float(hard.detach()),2.5)
        self.assertEqual(hs,ds)
        self.assertEqual(hs,dict(valid=3,changed=1,violations=1,old_is_hardest=0))
        h.backward()
        expected=torch.zeros_like(z)
        expected[0,2,0]=1.
        expected[0,2,2]=-1.
        torch.testing.assert_close(z.grad,expected)

    def test_stable_first_and_padding_do_not_contribute(self):
        for arm in ("history_margin","hard_margin"):
            z=torch.randn(1,4,3,requires_grad=True)
            y=torch.tensor([[0,1,0,2]])
            q=one_hot(torch.tensor([[0,1,0,0]]),2).float()
            m=torch.tensor([[1,1,1,0]])
            loss,stats=transition_margin(z,y,q,m,arm)
            self.assertEqual(stats["changed"],0)
            self.assertEqual(float(loss.detach()),0.)
            loss.backward()
            torch.testing.assert_close(z.grad,torch.zeros_like(z))

    def test_satisfied_margin_has_zero_gradient(self):
        z=torch.tensor([[[0.,0.],[0.,3.]]],requires_grad=True)
        q=one_hot(torch.tensor([[0,0]]),2).float()
        for arm in ("hard_margin","history_margin"):
            loss,stats=transition_margin(z,torch.tensor([[0,1]]),q,torch.ones(1,2),arm)
            self.assertEqual(float(loss.detach()),0.)
            self.assertEqual(stats["changed"],1)
            self.assertEqual(stats["violations"],0)

    def test_hook_and_frozen_original_baseline_protocol(self):
        model=nn.Module()
        model.all_output_layer=nn.Linear(3,2)
        x=torch.randn(1,3,3,requires_grad=True)
        y=torch.tensor([[0,1,1]])
        q=one_hot(torch.tensor([[0,1,0]]),2).float()
        m=torch.ones(1,3)
        before=model.all_output_layer(x).detach().clone()
        hook=TransitionMarginHook(model,"history_margin")
        try:
            z=model.all_output_layer(x)
            torch.testing.assert_close(z.detach(),before)
            expected,_=transition_margin(z,y,q,m,"history_margin")
            aux=hook(model,y,q,m)
            torch.testing.assert_close(aux,WEIGHT*expected)
            self.assertIsNone(hook.logits)
            (z.mean()+aux).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(hook.batches,1)
        finally:
            hook.close()
        torch.testing.assert_close(model.all_output_layer(x).detach(),before)
        self.assertEqual(protocol("baseline"),old_protocol("baseline"))
        self.assertEqual(protocol("history_margin")["anchor"],protocol("hard_margin")["anchor"])
        self.assertEqual(best_row([{"epoch":5,"valid_wf1":70.},{"epoch":10,"valid_wf1":70.}])["epoch"],5)


if __name__=="__main__":
    unittest.main()
