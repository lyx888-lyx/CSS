"""Intervening-speaker transition margin with matched coefficient control.

A structural A...B...A pattern is not evidence of causal influence.
Gold labels define training anchors only. No extra inference inputs.
"""
import torch
from torch.nn import functional as F
from research.css_history_margin import previous_own_indices, TransitionMarginHook, MARGIN, WEIGHT

ARMS=("reply_history","reply_uniform")


def reply_transition_masks(labels,qmask,umask):
    if labels.ndim!=2 or qmask.ndim!=3 or qmask.shape[:2]!=labels.shape or umask.shape!=labels.shape:
        raise ValueError("unaligned labels and masks")
    valid=umask.bool()
    prev=previous_own_indices(qmask,umask)
    old=labels.long().gather(1,prev.clamp_min(0))
    changed=valid & (prev>=0) & (old!=labels)
    # prev is the latest earlier valid same-speaker turn. Thus every
    # valid intervening turn has another speaker. Count valid turns,
    # not padded positions: holes in the mask must not create replies.
    cumulative=valid.long().cumsum(dim=1)
    intervening=cumulative-cumulative.gather(1,prev.clamp_min(0))-1
    reply=changed & (intervening>0)
    return changed,reply,old


def reply_margin(logits,labels,qmask,umask,arm):
    if arm not in ARMS or logits.ndim!=3 or logits.shape[:2]!=labels.shape:
        raise ValueError("invalid reply margin inputs")
    changed,reply,old=reply_transition_masks(labels,qmask,umask)
    n=int(changed.sum())
    r=int(reply.sum())
    stats={"valid":int(umask.bool().sum()),"changed":n,
           "reply_changed":r,"no_reply_changed":n-r,"violations":0,
           "old_is_hardest":0,"weight_sum":0.,"reply_hinge_sum":0.,
           "no_reply_hinge_sum":0.}
    if n==0:
        return logits.sum()*0.,stats
    z=logits[changed].float()
    y=labels[changed].long()
    h=old[changed]
    hist=z.gather(1,h[:,None]).squeeze(1)
    true=z.gather(1,y[:,None]).squeeze(1)
    hinge=F.relu(MARGIN+hist-true)
    selected=reply[changed]
    weight=selected.to(z.dtype) if arm=="reply_history" else torch.full_like(hinge,r/n)
    with torch.no_grad():
        wrong=z.masked_fill(F.one_hot(y,num_classes=z.shape[-1]).bool(),-torch.inf)
        stats.update(violations=int((hinge>0).sum()),
                     old_is_hardest=int((hist==wrong.max(-1).values).sum()),
                     weight_sum=float(weight.sum()),
                     reply_hinge_sum=float(hinge[selected].sum()),
                     no_reply_hinge_sum=float(hinge[~selected].sum()))
    # Divide by ALL changed anchors, not just reply anchors. Both arms
    # have identical total sample coefficients on an identical batch.
    return (weight*hinge).mean(),stats


class ReplyMarginHook(TransitionMarginHook):
    def __init__(self,model,arm):
        if arm not in ARMS:
            raise ValueError("invalid reply arm")
        super().__init__(model,"history_margin")
        self.arm=arm
        self.stats.update(reply_changed=0,no_reply_changed=0,weight_sum=0.,
                          reply_hinge_sum=0.,no_reply_hinge_sum=0.)

    def __call__(self,model,labels,qmask,umask):
        if self.logits is None:
            raise RuntimeError("missing fusion logits")
        logits,self.logits=self.logits,None
        loss,stats=reply_margin(logits,labels,qmask,umask,self.arm)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite reply margin")
        self.batches+=1
        self.loss_sum+=float(loss.detach())
        for k,v in stats.items():
            self.stats[k]+=v
        return WEIGHT*loss
