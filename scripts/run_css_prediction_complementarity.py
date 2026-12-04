"""Fixed two-model probability ensemble and transition subgroup audit.

Exploratory diagnostic on already-exposed Session5. No training or search
over weights, checkpoints, or subsets. Ensemble is NOT a single model.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dataloader import IEMOCAPDataset
from scripts.run_css_unified_author_protocol import (
    OUTPUT, SEED, PAPER, arm_model, read_completed, verify_test, checksum,
    data_environment,
)
from research.v11_test_protocol import test_metrics, paired_changes

ARMS=("original","history_margin")
OUT=Path("results/css_prediction_complementarity/seed61078/report.json")


def transition_groups(ds):
    """Use gold history ONLY for retrospective subgroup reporting."""
    groups=[]
    for k in ds.keys:
        last={}
        speakers=ds.videoSpeakers[k]
        labels=ds.videoLabels[k]
        if len(speakers)!=len(labels):
            raise ValueError("speaker/label mismatch")
        for i,(sp,y) in enumerate(zip(speakers,labels)):
            j=last.get(sp)
            if j is None:
                groups.append("first")
            elif labels[j]==y:
                groups.append("stable")
            elif any(other!=sp for other in speakers[j+1:i]):
                groups.append("changed_after_other")
            else:
                groups.append("changed_no_other")
            last[sp]=i
    return np.asarray(groups)


def predict(model,loader,device):
    model.eval()
    ps=[]; ys=[]
    with torch.no_grad():
        for data in loader:
            t,v,a,q,u,y=[d.to(device) for d in data[:-1]]
            lengths=[int(m.sum()) for m in u]
            valid=u.bool()
            p=model(t,v,a,u,q.permute(1,0,2),lengths)[4][valid]
            ps.append(p.float().cpu().numpy())
            ys.append(y[valid].cpu().numpy())
    p=np.concatenate(ps); y=np.concatenate(ys)
    if (p.shape!=(1623,6) or y.shape!=(1623,) or
            not np.isfinite(p).all() or (p<0).any() or
            not np.allclose(p.sum(1),1.,atol=1e-5)):
        raise ValueError("invalid fused probability output")
    return y,p


def analyze(y,p0,p1,groups):
    a=p0.argmax(1); b=p1.argmax(1)
    # Predetermined arithmetic probability average; never use gold to combine.
    c=((p0+p1)*.5).argmax(1)
    result={}
    masks={"all":np.ones(len(y),dtype=bool),"changed":np.char.startswith(groups,"changed")}
    for key in ("first","stable","changed_after_other","changed_no_other"):
        masks[key]=groups==key
    for name,ix in masks.items():
        if not ix.any():
            continue
        yt,at,bt,ct=y[ix],a[ix],b[ix],c[ix]
        result[name]={"n":int(ix.sum()),"original":test_metrics(yt,at),
                      "history_margin":test_metrics(yt,bt),"ensemble":test_metrics(yt,ct),
                      "history_vs_original":paired_changes(yt,bt,at),
                      "ensemble_vs_original":paired_changes(yt,ct,at),
                      "top1_selector_oracle_accuracy":float(100*np.mean((yt==at)|(yt==bt)))}
    return result,c


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir",type=Path,default=OUTPUT)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--no-cuda",action="store_true")
    parser.add_argument("--acknowledge-prior-test-exposure",action="store_true")
    args=parser.parse_args()
    if not args.acknowledge_prior_test_exposure:
        parser.error("explicit acknowledgement of prior TEST selection required")
    if args.output.exists():
        raise FileExistsError(args.output)
    reports={a:read_completed(args.reference_dir,a)[0] for a in ARMS}
    env=data_environment(args)
    ds=IEMOCAPDataset(train=False)
    verify_test(ds)
    loader=torch.utils.data.DataLoader(ds,batch_size=32,collate_fn=ds.collate_fn,num_workers=0)
    expected=np.concatenate([np.asarray(ds.videoLabels[k],dtype=int) for k in ds.keys])
    device=torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    probs={}
    for a in ARMS:
        r=reports[a]
        if r["environment"]!=env or r["dialogue_order"]["test"]!=list(ds.keys):
            raise ValueError("reference environment/order mismatch")
        path=args.reference_dir/"author_test_selected"/a/"best.pt"
        if checksum(path)!=r["checkpoint_sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {a}")
        cp=torch.load(path,map_location="cpu",weights_only=True)
        if cp["epoch"]!=r["epoch"]:
            raise ValueError(f"checkpoint epoch mismatch: {a}")
        model=arm_model(a).to(device)
        model.load_state_dict(cp["model_state_dict"],strict=True)
        del cp
        y,p=predict(model,loader,device)
        if (not np.array_equal(y,expected) or not np.array_equal(y,r["labels"]) or
                not np.array_equal(p.argmax(1),r["predictions"])):
            raise RuntimeError(f"reference predictions not exactly reproduced: {a}")
        probs[a]=p
        del model
    groups=transition_groups(ds)
    result,pred=analyze(expected,probs["original"],probs["history_margin"],groups)
    print("EXPLORATORY TEST-selected ensemble; two forward passes, no retraining")
    for name,r in result.items():
        print(f"{name:22s} n={r['n']:4d} original={r['original']['weighted_f1']:.4f} "
              f"history={r['history_margin']['weighted_f1']:.4f} ensemble={r['ensemble']['weighted_f1']:.4f} "
              f"top1 oracle ACC={r['top1_selector_oracle_accuracy']:.4f}")
        print(" history fixed/broken:",r["history_vs_original"])
    m=result["all"]["ensemble"]
    print(f"Ensemble ACC={m['accuracy']:.4f} W-F1={m['weighted_f1']:.4f} Macro-F1={m['macro_f1']:.4f} "
          f"delta paper (descriptive only)={m['weighted_f1']-PAPER:+.4f} pp")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump({"official_test_previously_used_for_selection":True,
                   "independent_test":False,"ensemble_weights":[.5,.5],
                   "inference_models":2,"checkpoint_sha256":{a:reports[a]["checkpoint_sha256"] for a in ARMS},
                   "subgroup_audit":result,"labels":expected.tolist(),
                   "ensemble_predictions":pred.tolist()},f,indent=2)
    print("Saved:",args.output)


if __name__=="__main__":
    main()
