"""Cache validation and fold-local standardization for frozen audio features."""
import numpy as np
import torch
from torch import nn
from scripts.extract_css_wavlm_audio import DIM, MODEL_ID, CSS, sha256, read_json
from scripts.run_v12_author_protocol import create_model, SEED

AUDIO_DIMS={"baseline":1582,"audio_replace":DIM,"audio_fusion":1582+DIM}


def load_cache(root,partition):
    path=root/f"{partition}.npz"
    meta=read_json(root/f"{partition}_manifest.json")
    n=5810 if partition=="train" else 1623
    if (meta["partition"]!=partition or meta["utterances"]!=n or
            meta["encoder"]["model_id"]!=MODEL_ID or meta["encoder"]["dim"]!=DIM or
            meta["encoder"]["pool"]!="last_hidden_mean_std_population" or
            meta["css_sha256"]!=sha256(CSS) or meta["cache_sha256"]!=sha256(path)):
        raise ValueError("cache provenance mismatch")
    with np.load(path,allow_pickle=False) as data:
        ids=data["ids"].tolist()
        x=data["features"]
    if len(ids)!=n or len(set(ids))!=n or x.shape!=(n,DIM) or not np.isfinite(x).all():
        raise ValueError("invalid cached utterance features")
    if partition=="test" and meta["encoder"]!=read_json(root/"train_manifest.json")["encoder"]:
        raise ValueError("TEST encoder mismatch")
    return dict(zip(ids,x)),meta


def ids_for(ds,indices):
    return [str(uid) for i in indices for uid in ds.videoIDs[ds.keys[i]]]


def fit_stats(ds,indices,cache):
    ids=ids_for(ds,indices)
    x=np.stack([cache[uid] for uid in ids]).astype(np.float64)
    return x.mean(0).astype(np.float32),np.maximum(x.std(0),1e-3).astype(np.float32)


def apply_audio(ds,arm,cache,stats):
    if arm=="baseline":
        return
    if set(ids_for(ds,range(len(ds))))!=set(cache):
        raise ValueError("cache/dataset IDs mismatch")
    mean,std=stats
    for key in ds.keys:
        new=(np.stack([cache[str(uid)] for uid in ds.videoIDs[key]])-mean)/std
        old=np.asarray(ds.videoAudio[key],dtype=np.float32)
        if old.shape!=(len(new),1582) or not np.isfinite(new).all():
            raise ValueError("invalid original/new audio shape")
        ds.videoAudio[key]=(new if arm=="audio_replace" else np.concatenate((old,new),axis=1)).astype(np.float32)


def make_audio_model(arm):
    model=create_model("original")
    if arm!="baseline":
        # All shared CSS initial weights remain identical. Only the audio
        # input projection is replaced; private RNG does not affect dropout.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED+691)
            model.acouf_input=nn.Conv1d(AUDIO_DIMS[arm],1024,kernel_size=1,bias=False)
    return model
