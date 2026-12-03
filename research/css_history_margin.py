"""Training-only matched transition-margin objectives for original CSS.

Both arms use exactly the same true same-speaker emotion-change anchors.
Only the competing class differs: highest-scoring wrong class vs old emotion.
No gold history enters model.forward or inference.
"""
import torch
from torch.nn import functional as F

ARMS = ("hard_margin", "history_margin")
MARGIN = .5
WEIGHT = .1


def previous_own_indices(qmask, umask):
    """Latest strictly earlier same-speaker valid position, or -1, [B,L]."""
    if qmask.ndim != 3 or umask.shape != qmask.shape[:2]:
        raise ValueError("unaligned speaker mask")
    valid = umask.bool()
    spk = qmask.argmax(-1)
    length = valid.shape[1]
    if length == 0:
        return torch.full_like(spk,-1)
    pos = torch.arange(length,device=spk.device)[None,:]
    result = torch.full_like(spk,-1)
    for s in range(qmask.shape[-1]):
        own = valid & (spk==s)
        last = torch.where(own,pos,-1).cummax(dim=1).values
        prev = torch.cat((torch.full_like(last[:,:1],-1),last[:,:-1]),dim=1)
        result = torch.where(own,prev,result)
    return result


def transition_margin(logits, labels, qmask, umask, arm, margin=MARGIN):
    """Return mean hinge on matched true transitions, and counts.

    Anchors without a previous own turn, stable anchors and padding do not contribute.
    No active anchors: graph-connected zero. No class weighting added.
    """
    if arm not in ARMS or margin < 0:
        raise ValueError("invalid margin objective")
    if logits.ndim != 3 or logits.shape[:2] != labels.shape or umask.shape != labels.shape:
        raise ValueError("unaligned logits/labels/mask")
    if qmask.shape[:2] != labels.shape or qmask.ndim != 3:
        raise ValueError("unaligned speakers")
    valid = umask.bool()
    labels = labels.long()
    prev = previous_own_indices(qmask,umask)
    old = labels.gather(1,prev.clamp_min(0))
    changed = valid & (prev>=0) & (old!=labels)
    n = int(changed.sum())
    if not n:
        return logits.sum()*0., {"valid":int(valid.sum()),"changed":0,"violations":0,
                                "old_is_hardest":0}
    z = logits[changed].float()
    y, h = labels[changed], old[changed]
    true_z = z.gather(1,y[:,None]).squeeze(1)
    wrong = z.masked_fill(F.one_hot(y,num_classes=z.shape[-1]).bool(),-torch.inf)
    hardest = wrong.argmax(-1)
    rival = hardest if arm=="hard_margin" else h
    rival_z = z.gather(1,rival[:,None]).squeeze(1)
    hinge = F.relu(margin+rival_z-true_z)
    return hinge.mean(), {"valid":int(valid.sum()),"changed":n,
                          "violations":int((hinge.detach()>0).sum()),
                          "old_is_hardest":int((hardest==h).sum())}


class TransitionMarginHook:
    """Capture existing fusion logits, consume once after original PGM."""
    def __init__(self,model,arm):
        if arm not in ARMS:
            raise ValueError("invalid arm")
        self.arm=arm
        self.logits=None
        self.batches=0
        self.loss_sum=0.
        self.stats=dict(valid=0,changed=0,violations=0,old_is_hardest=0)
        self.handle=model.all_output_layer.register_forward_hook(self.capture)

    def capture(self,module,inputs,output):
        if self.logits is not None:
            raise RuntimeError("unconsumed fusion logits")
        self.logits=output

    def __call__(self,model,labels,qmask,umask):
        if self.logits is None:
            raise RuntimeError("missing fusion logits")
        logits,self.logits=self.logits,None
        loss,stats=transition_margin(logits,labels,qmask,umask,self.arm)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite margin loss")
        self.batches+=1
        self.loss_sum+=float(loss.detach())
        for k,v in stats.items():
            self.stats[k]+=v
        return WEIGHT*loss

    def close(self):
        self.handle.remove()
        self.logits=None
