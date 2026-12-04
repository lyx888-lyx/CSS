"""Four provided text feature blocks with baseline-preserving initialization.

No assumption that blocks are different layers of a single encoder.
Only the input projection grows; other CSS weights and RNG are preserved.
"""
import numpy as np
import torch
from torch import nn
from scripts.run_v12_author_protocol import create_model

TEXT_FIELDS=("videoText","roberta2","roberta3","roberta4")
TEXT_ARMS=("text_concat","text_concat_history")
BLOCK_DIM=1024
TEXT_DIM=4096


def apply_text_concat(ds):
    # Build first, then update only in-memory original text entries.
    # Keep every utterance and its original order; do not overwrite the pickle.
    combined={}
    for key in ds.keys:
        n=len(ds.videoLabels[key])
        if len(ds.videoIDs[key])!=n:
            raise ValueError(f"text ID/label count mismatch: {key}")
        blocks=[]
        for name in TEXT_FIELDS:
            x=np.asarray(getattr(ds,name)[key],dtype=np.float32)
            if x.shape!=(n,BLOCK_DIM) or not np.isfinite(x).all():
                raise ValueError(f"invalid text block {name}: {key}, {x.shape}")
            blocks.append(x)
        combined[key]=np.concatenate(blocks,axis=1)
    ds.videoText.update(combined)


def expand_text_projection(old):
    if (not isinstance(old,nn.Conv1d) or old.in_channels!=BLOCK_DIM or
            old.kernel_size!=(1,) or old.bias is not None or old.groups!=1 or
            old.stride!=(1,) or old.padding!=(0,) or old.dilation!=(1,)):
        raise ValueError("unexpected original text projection")
    if old.weight.device.type!="cpu":
        raise ValueError("expand original projection before moving model to GPU")
    # Constructor draws random values, but do not advance global RNG.
    with torch.random.fork_rng(devices=[]):
        new=nn.Conv1d(TEXT_DIM,old.out_channels,1,bias=False,dtype=old.weight.dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:,:BLOCK_DIM,:].copy_(old.weight)
    return new


def make_text_model():
    model=create_model("original")
    model.textf_input=expand_text_projection(model.textf_input)
    return model
