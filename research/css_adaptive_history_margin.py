"""Adaptive history-rival weighting with a matched-strength uniform control.

Same anchors, rival, margin and base coefficient as original History Margin.
Weights depend only on detached TRAIN logits. No label inputs at inference.
No hand-picked emotion pairs or TEST statistics.
"""
import torch
from torch.nn import functional as F
from research.css_history_margin import previous_own_indices, TransitionMarginHook, MARGIN, WEIGHT

ARMS=("adaptive_history","uniform_history")
FLOOR=.25


def adaptive_history_loss(logits,labels,qmask,umask,arm):
    if arm not in ARMS:
        raise ValueError("unknown adaptive history arm")
    if (logits.ndim!=3 or logits.shape[:2]!=labels.shape or
            umask.shape!=labels.shape or qmask.ndim!=3 or qmask.shape[:2]!=labels.shape):
        raise ValueError("unaligned logits/labels/masks")
    valid=umask.bool()
    labels=labels.long()
    prev=previous_own_indices(qmask,umask)
    old=labels.gather(1,prev.clamp_min(0))
    changed=valid & (prev>=0) & (old!=labels)
    n=int(changed.sum())
    stats={"valid":int(valid.sum()),"changed":n,"violations":0,
           "old_is_hardest":0,"weight_sum":0.0,"rival_ratio_sum":0.0,
           "unweighted_hinge_sum":0.0}
    if n==0:
        return logits.sum()*0.,stats
    z=logits[changed].float()
    y,h=labels[changed],old[changed]
    true=z.gather(1,y[:,None]).squeeze(1)
    hist=z.gather(1,h[:,None]).squeeze(1)
    with torch.no_grad():
        wrong=z.masked_fill(F.one_hot(y,num_classes=z.shape[-1]).bool(),-torch.inf)
        max_wrong=wrong.max(-1).values
        ratio=(hist-max_wrong).clamp_max(0.).exp()
        raw=FLOOR+(1.-FLOOR)*ratio
        weights=raw if arm=="adaptive_history" else raw.mean().expand_as(raw)
    hinge=F.relu(MARGIN+hist-true)
    stats.update(violations=int((hinge.detach()>0).sum()),
                 old_is_hardest=int((hist.detach()==max_wrong).sum()),
                 weight_sum=float(weights.sum()),
                 rival_ratio_sum=float(ratio.sum()),
                 unweighted_hinge_sum=float(hinge.detach().sum()))
    return (weights*hinge).mean(),stats


class AdaptiveHistoryHook(TransitionMarginHook):
    def __init__(self,model,arm):
        if arm not in ARMS:
            raise ValueError("invalid adaptive arm")
        super().__init__(model,"history_margin")
        self.arm=arm
        self.stats.update(weight_sum=0.0,rival_ratio_sum=0.0,unweighted_hinge_sum=0.0)

    def __call__(self,model,labels,qmask,umask):
        if self.logits is None:
            raise RuntimeError("missing fusion logits")
        logits,self.logits=self.logits,None
        loss,stats=adaptive_history_loss(logits,labels,qmask,umask,self.arm)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite adaptive history loss")
        self.batches+=1
        self.loss_sum+=float(loss.detach())
        for k,v in stats.items():
            self.stats[k]+=v
        return WEIGHT*loss
