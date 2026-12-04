"""Controlled primary-objective ablation; no change to original PGM source.

Use original PGM's three losses and weights, and either shift half of the
simplex weight toward fused NLL, or use fused NLL alone. Only TRAIN calls
are intercepted. The original evaluation path is restored after training.
"""
from contextlib import contextmanager
import torch
from model import PGM

ARMS=("pgm_fused_priority","fused_only")
MIX=.5


def objective_weights(alpha,arm):
    if arm not in ARMS or alpha.shape!=(3,):
        raise ValueError("invalid primary-objective arm/weights")
    e=torch.zeros_like(alpha)
    e[0]=1.
    if arm=="fused_only":
        return e
    return (1.-MIX)*alpha.detach()+MIX*e


@contextmanager
def primary_training(trainer,arm):
    """Patch only the trainer-local PGM binding, not model.py or trainer.py."""
    stats={"batches":0,"original_alpha_sum":[0.,0.,0.],
           "effective_alpha_sum":[0.,0.,0.],"task_loss_sum":[0.,0.,0.]}
    if arm not in ARMS:
        yield None
        return
    original=trainer.PGM
    if original is not PGM:
        raise RuntimeError("unexpected PGM binding")

    class PrimaryPGM(PGM):
        def forward(self,outputs,labels_,umask,shared_params):
            # Retain the exact original PGM computation and RNG consumption.
            _,alpha,losses=super().forward(outputs,labels_,umask,shared_params)
            beta=objective_weights(alpha,arm)
            if (not torch.isfinite(alpha).all() or not torch.isfinite(beta).all()
                    or (alpha < -1e-6).any()
                    or not torch.allclose(alpha.sum(),alpha.new_tensor(1.),atol=1e-5)):
                raise RuntimeError("invalid PGM solution")
            if arm=="fused_only":
                # No gradients or weight decay on disconnected auxiliary heads.
                total=losses[0]
            else:
                total=sum(w*l for w,l in zip(beta,losses))
            stats["batches"]+=1
            for i in range(3):
                stats["original_alpha_sum"][i]+=float(alpha[i])
                stats["effective_alpha_sum"][i]+=float(beta[i])
                stats["task_loss_sum"][i]+=float(losses[i].detach())
            return total,beta,losses

    trainer.PGM=PrimaryPGM
    try:
        yield stats
    finally:
        trainer.PGM=original


def mean_stats(stats):
    if stats is None:
        return None
    n=stats["batches"]
    if n<1:
        raise RuntimeError("primary-objective override never invoked")
    return {"batches":n,**{k.replace("_sum","_mean"):[v/n for v in values]
                           for k,values in stats.items() if k!="batches"}}
