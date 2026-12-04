import unittest
import torch
from research.css_reply_transition_margin import reply_transition_masks, reply_margin, ReplyMarginHook
from scripts.run_css_unified_author_protocol import method_config


class TestReplyMargin(unittest.TestCase):
    def fixture(self):
        # A B A A B; A at 2 changed after B; A at 3 changed without B;
        # B at 4 stable. Exactly two changed anchors, one selected.
        y=torch.tensor([[0,1,2,0,1]])
        q=torch.tensor([[[1.,0.],[0.,1.],[1.,0.],[1.,0.],[0.,1.]]])
        m=torch.ones(1,5)
        z=torch.tensor([[[0.,0.,0.],[0.,0.,0.],[1.,0.,0.],
                         [0.,0.,.5],[0.,0.,0.]]],requires_grad=True)
        return z,y,q,m

    def test_anchor_selection(self):
        z,y,q,m=self.fixture()
        changed,reply,old=reply_transition_masks(y,q,m)
        self.assertEqual(changed.tolist(),[[False,False,True,True,False]])
        self.assertEqual(reply.tolist(),[[False,False,True,False,False]])
        self.assertEqual(int(old[0,2]),0)
        self.assertEqual(int(old[0,3]),2)

    def test_equal_weight_mass_different_gradients(self):
        z,y,q,m=self.fixture()
        loss,s=reply_margin(z,y,q,m,"reply_history")
        u,t=reply_margin(z,y,q,m,"reply_uniform")
        self.assertAlmostEqual(float(loss),.75)
        self.assertAlmostEqual(float(u),.625)
        self.assertEqual(s["weight_sum"],t["weight_sum"])
        self.assertEqual(s["reply_changed"],1)
        loss.backward()
        self.assertEqual(float(z.grad[0,2,0]),.5)
        self.assertEqual(float(z.grad[0,3,2]),0.)

    def test_padding_hole_is_not_other_speaker(self):
        y=torch.tensor([[0,1,2]])
        q=torch.tensor([[[1.,0.],[0.,1.],[1.,0.]]])
        m=torch.tensor([[1.,0.,1.]])
        changed,reply,_=reply_transition_masks(y,q,m)
        self.assertTrue(bool(changed[0,2]))
        self.assertFalse(bool(reply.any()))

    def test_no_selected_anchor_zero(self):
        z,y,q,m=self.fixture()
        q[:]=torch.tensor([1.,0.])
        for arm in ("reply_history","reply_uniform"):
            loss,s=reply_margin(z,y,q,m,arm)
            self.assertEqual(s["reply_changed"],0)
            self.assertEqual(float(loss),0.)
        loss.backward()
        torch.testing.assert_close(z.grad,torch.zeros_like(z))

    def test_hook_and_config(self):
        z,y,q,m=self.fixture()
        model=torch.nn.Module()
        model.all_output_layer=torch.nn.Identity()
        hook=ReplyMarginHook(model,"reply_history")
        try:
            model.all_output_layer(z)
            torch.testing.assert_close(hook(model,y,q,m),torch.tensor(.075))
            self.assertEqual(hook.stats["reply_changed"],1)
        finally:
            hook.close()
        self.assertEqual(method_config("reply_uniform")["normalization"],"all_changed_anchors")


if __name__=="__main__":
    unittest.main()
