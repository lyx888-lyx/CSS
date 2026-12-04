"""CPU-only cross-session linear probes of existing CSS feature sets.

No Session5 traversal, scoring or feature-fitting. The pickle physically
contains both splits; only official TRAIN dialogue keys are used.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from research.v11_test_protocol import test_metrics
from research.css_wavlm_audio import load_cache
from scripts.run_session_confusion_stability import load_train_partition, sha256_file

ROOT=Path("results/css_feature_probe/seed61078")
CACHE=Path("results/css_wavlm_audio")
CSS=Path("data/iemocap_multimodal_features.pkl")
SEED=61078
TEXT=("videoText","roberta2","roberta3","roberta4")
ARMS=TEXT+("text_concat","videoAudio","wavlm_audio")
SESSIONS=("Ses01","Ses02","Ses03","Ses04")
C=1.0
MAX_ITER=2000


def collect(ds,cache):
    keys=sorted(ds.keys)
    ids=[]; y=[]; sessions=[]
    features={a:[] for a in TEXT+("videoAudio","wavlm_audio")}
    for key in keys:
        if str(key)[:5] not in SESSIONS:
            raise ValueError("non-TRAIN dialogue")
        turn_ids=list(map(str,ds.videoIDs[key]))
        n=len(turn_ids)
        labels=np.asarray(ds.videoLabels[key],dtype=int)
        if labels.shape!=(n,) or ((labels<0)|(labels>=6)).any():
            raise ValueError("label alignment mismatch")
        ids.extend(turn_ids); y.extend(labels.tolist()); sessions.extend([str(key)[:5]]*n)
        for a in features:
            dim=1024 if a in TEXT else 1582 if a=="videoAudio" else 1536
            x=np.asarray(getattr(ds,a)[key] if a!="wavlm_audio" else
                         [cache[uid] for uid in turn_ids],dtype=np.float32)
            if x.shape!=(n,dim) or not np.isfinite(x).all():
                raise ValueError(f"bad feature {a}: {key}, {x.shape}")
            features[a].append(x)
    if len(ids)!=5810 or len(set(ids))!=5810 or set(ids)!=set(cache):
        raise ValueError("TRAIN ID coverage mismatch")
    x={a:np.concatenate(rows,axis=0) for a,rows in features.items()}
    x["text_concat"]=np.concatenate([x[a] for a in TEXT],axis=1)
    return x,np.asarray(y),np.asarray(sessions),ids


def probe(x,y,sessions,threads):
    pred=np.full(len(y),-1,dtype=int)
    folds={}
    for held in SESSIONS:
        tr=sessions!=held; va=~tr
        if not tr.any() or not va.any():
            raise ValueError("empty fold")
        # Fit all learned preprocessing only on fitting sessions.
        scale=StandardScaler()
        xt=scale.fit_transform(x[tr]).astype(np.float64)
        xv=scale.transform(x[va]).astype(np.float64)
        model=LogisticRegression(C=C,solver="lbfgs",max_iter=MAX_ITER,
                                 random_state=SEED)
        with threadpool_limits(limits=threads),warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            model.fit(xt,y[tr])
            p=model.predict(xv)
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        pred[va]=p
        folds[held]={"metrics":test_metrics(y[va],p),"train_n":int(tr.sum()),
                     "iterations":int(np.max(model.n_iter_)),"converged":converged}
    if (pred<0).any():
        raise RuntimeError("missing out-of-fold predictions")
    return {"folds":folds,"pooled":test_metrics(y,pred),"predictions":pred.tolist(),
            "all_converged":all(v["converged"] for v in folds.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT)
    p.add_argument("--cache-dir",type=Path,default=CACHE)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.threads<1:
        p.error("--threads must be positive")
    out=args.output_dir/"summary.json"
    if out.exists():
        raise FileExistsError(f"Refusing overwrite {out}")
    ds,_,_=load_train_partition()
    cache,meta=load_cache(args.cache_dir,"train")
    x,y,sessions,ids=collect(ds,cache)
    del ds,cache
    print("TRAIN only:",len(y),{s:int((sessions==s).sum()) for s in SESSIONS},flush=True)
    results={}
    for a in ARMS:
        print("Probing",a,x[a].shape,flush=True)
        results[a]=probe(x[a],y,sessions,args.threads)
        r=results[a]
        print(f"{a:14s} pooled W-F1={r['pooled']['weighted_f1']:.4f}% "
              f"Macro-F1={r['pooled']['macro_f1']:.4f}% converged={r['all_converged']}",flush=True)
    print("\nFeature         Ses01   Ses02   Ses03   Ses04  Pooled   Delta vs text")
    base=results["videoText"]["pooled"]["weighted_f1"]
    for a,r in results.items():
        fold_scores=[r["folds"][s]["metrics"]["weighted_f1"] for s in SESSIONS]
        wf=r["pooled"]["weighted_f1"]
        print(f"{a:14s} "+" ".join(f"{v:7.3f}" for v in fold_scores)+
              f" {wf:7.3f} {wf-base:+10.3f}"+
              ("" if r["all_converged"] else " WARNING nonconverged"))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump({"protocol":{"sessions":list(SESSIONS),"seed":SEED,"C":C,
                     "solver":"lbfgs","max_iter":MAX_ITER,
                     "scaler":"fold_train_only","official_test_scored":False,
                     "feature_provenance":"provided CSS/SDT features; exact text extraction lineage unverified"},
                   "css_sha256":sha256_file(CSS),"wavlm_train_cache_sha256":meta["cache_sha256"],
                   "utterance_ids":ids,"labels":y.tolist(),"sessions":sessions.tolist(),
                   "results":results},f,indent=2)
    print("Saved:",out,"; no official TEST scored.")


if __name__=="__main__":
    main()
