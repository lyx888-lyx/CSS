import math
import unittest
import torch
from research.css_adaptive_history_margin import adaptive_history_loss, AdaptiveHistoryHook
from scripts.run_css_unified_author_protocol import method_config


class TestAdaptiveHistory(unittest.TestCase):
    def fixture(self):
        # Same speaker: true labels 0 -> 1 -> 2. The first transition's
        # old label is the hardest rival; the second has a stronger rival 0.
        z=torch.tensor([[[2.,0.,0.],[1.,0.,-1.],[1.5,.5,0.]]],requires_grad=True)
        y=torch.tensor([[0,1,2]])
        q=torch.tensor([[[1.,0.],[1.,0.],[1.,0.]]])
        mask=torch.ones(1,3)
        return z,y,q,mask

    def test_adaptive_weights_and_detached_gradient(self):
        z,y,q,m=self.fixture()
        loss,stats=adaptive_history_loss(z,y,q,m,"adaptive_history")
        w=.25+.75*math.exp(-1.)
        self.assertAlmostEqual(float(loss),(1.5+w)/2,places=6)
        self.assertEqual(stats["changed"],2)
        self.assertEqual(stats["old_is_hardest"],1)
        self.assertAlmostEqual(stats["weight_sum"],1+w,places=6)
        loss.backward()
        expected=torch.tensor([[[0.,0.,0.],[.5,-.5,0.],[0.,w/2,-w/2]]])
        torch.testing.assert_close(z.grad,expected)

    def test_uniform_matched_mean_weight(self):
        z,y,q,m=self.fixture()
        la,a=adaptive_history_loss(z,y,q,m,"adaptive_history")
        lu,u=adaptive_history_loss(z,y,q,m,"uniform_history")
        w=.25+.75*math.exp(-1.)
        self.assertAlmostEqual(u["weight_sum"],a["weight_sum"],places=6)
        self.assertAlmostEqual(float(lu),((1+w)/2)*1.25,places=6)
        self.assertNotAlmostEqual(float(la),float(lu),places=6)

    def test_no_transition_returns_differentiable_zero(self):
        z,y,q,m=self.fixture()
        y[:]=0
        loss,stats=adaptive_history_loss(z,y,q,m,"adaptive_history")
        self.assertEqual(float(loss),0.)
        self.assertEqual(stats["changed"],0)
        loss.backward()
        torch.testing.assert_close(z.grad,torch.zeros_like(z))

    def test_separate_speakers_and_padding_not_anchors(self):
        z,y,q,m=self.fixture()
        q[0,1]=torch.tensor([0.,1.])
        m[0,2]=0
        loss,stats=adaptive_history_loss(z,y,q,m,"adaptive_history")
        self.assertEqual(stats["valid"],2)
        self.assertEqual(stats["changed"],0)
        self.assertEqual(float(loss),0.)

    def test_training_hook_and_method_config(self):
        z,y,q,m=self.fixture()
        model=torch.nn.Module()
        model.all_output_layer=torch.nn.Identity()
        hook=AdaptiveHistoryHook(model,"adaptive_history")
        try:
            model.all_output_layer(z)
            expected,_=adaptive_history_loss(z,y,q,m,"adaptive_history")
            torch.testing.assert_close(hook(model,y,q,m),.1*expected)
            self.assertEqual(hook.batches,1)
            with self.assertRaises(RuntimeError):
                hook(model,y,q,m)
        finally:
            hook.close()
        self.assertEqual(method_config("adaptive_history")["margin"],.5)
        self.assertEqual(method_config("uniform_history")["weighting"],"detached_batch_mean")


if __name__=="__main__":
    unittest.main()
