"""Training-only auxiliary manifold Mixup for original CSS."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MIXUP_ALPHA = .4
MIXUP_WEIGHT = .2


def mixed_ce(features, labels, valid, classifier, class_weights, lam, permutation):
    """Mix valid fused utterances, preserving original dialogue forward pass."""
    if features.ndim != 3 or features.shape[:2] != labels.shape or valid.shape != labels.shape:
        raise ValueError("unaligned fused features/labels/mask")
    x, y = features[valid.bool()], labels[valid.bool()].long()
    if len(y) < 2:
        return features.sum() * 0.
    if not 0 <= lam <= 1 or permutation.shape != y.shape:
        raise ValueError("invalid mixup parameters")
    if not isinstance(classifier, nn.Linear):
        raise TypeError("expected original CSS linear fused classifier")
    mixed = lam*x + (1-lam)*x[permutation]
    # Use original classifier parameters, bypassing capture hook.
    logp = F.log_softmax(F.linear(mixed, classifier.weight, classifier.bias), dim=-1)
    y2 = y[permutation]
    w1, w2 = lam*class_weights[y], (1-lam)*class_weights[y2]
    idx = torch.arange(len(y),device=y.device)
    return -(w1*logp[idx,y]+w2*logp[idx,y2]).sum()/(w1+w2).sum()


class FusedMixupHook:
    def __init__(self, model, class_weights, seed):
        self.feature = None
        self.weights = class_weights
        self.rng = np.random.default_rng(seed+417)
        self.generator = torch.Generator(device="cpu").manual_seed(seed+418)
        self.batches = 0
        self.loss_sum = 0.
        self.handle = model.all_output_layer.register_forward_pre_hook(self.capture)

    def capture(self, module, inputs):
        if self.feature is not None:
            raise RuntimeError("unconsumed fused features")
        self.feature = inputs[0]

    def reset(self):
        if self.feature is not None:
            raise RuntimeError("unconsumed fused features")
        self.batches = 0
        self.loss_sum = 0.

    def __call__(self, model, labels, qmask, umask):
        if self.feature is None:
            raise RuntimeError("missing fused features")
        f, self.feature = self.feature, None
        n = int(umask.bool().sum())
        lam = float(self.rng.beta(MIXUP_ALPHA,MIXUP_ALPHA))
        perm = torch.randperm(n,generator=self.generator).to(f.device)
        loss = mixed_ce(f,labels,umask,model.all_output_layer,self.weights,lam,perm)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite mixup loss")
        self.batches += 1
        self.loss_sum += float(loss.detach())
        return MIXUP_WEIGHT*loss

    def close(self):
        self.handle.remove()
        self.feature = None
