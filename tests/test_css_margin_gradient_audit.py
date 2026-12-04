import unittest
import torch
from scripts.run_css_margin_gradient_audit import subgroup_masks, grad_geometry, summarize


class TestMarginGradientAudit(unittest.TestCase):
    def test_conflict_and_unused(self):
        a=(torch.tensor([1.,0.]),None)
        b=(torch.tensor([-2.,0.]),torch.tensor([2.]))
        g=grad_geometry(a,b,[0,1])
        self.assertAlmostEqual(g["dot"],-2.)
        self.assertAlmostEqual(g["cosine"],-2./8**.5)
        self.assertAlmostEqual(g["norm_ratio_b_over_a"],8**.5)

    def test_zero_gradient_not_counted_as_agreement(self):
        g=grad_geometry((torch.zeros(2),),(torch.ones(2),),[0])
        self.assertIsNone(g["cosine"])
        r=summarize([{"geometry":{"stable_vs_margin":{"all":g,"head":g,"spf":g,"upstream":g}}}])
        self.assertEqual(r["stable_vs_margin"]["all"]["nonzero_batches"],0)

    def test_masks(self):
        y=torch.tensor([[0,1,0,2,1,0]])
        q=torch.tensor([[[1.,0.],[0.,1.],[1.,0.],[1.,0.],[0.,1.],[1.,0.]]])
        u=torch.tensor([[1.,1.,1.,1.,1.,0.]])
        s,c=subgroup_masks(y,q,u)
        self.assertEqual(s.tolist(),[[False,False,True,False,True,False]])
        self.assertEqual(c.tolist(),[[False,False,False,True,False,False]])


if __name__=="__main__":
    unittest.main()
