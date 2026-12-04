"""Frozen TRAIN-only OOF diagnostic of stable/changed fused CE and history margin gradients.

No optimization or official TEST. Eval-mode gradients at fixed epoch 200.
This measures raw gradient geometry, NOT the full PGM/Adam update.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

import train_IEMOCAP as trainer
from scripts.run_session_confusion_stability import (
    load_train_partition, sha256_file, SESSIONS, fold_indices,
)
from scripts.run_v12_author_protocol import create_model, CLASS_WEIGHTS, SEED
from research.css_history_margin import previous_own_indices, transition_margin, WEIGHT

SOURCE=Path("results/css_session_confusion_stability/seed61078")
OUTPUT=Path("results/css_margin_gradient_audit/seed61078/summary.json")
BATCH=8


def subgroup_masks(y,q,u):
    valid=u.bool()
    prev=previous_own_indices(q,u)
    old=y.gather(1,prev.clamp_min(0))
    has=valid & (prev>=0)
    return has & (y==old),has & (y!=old)


def grad_geometry(a,b,indices):
    dot=0.; aa=0.; bb=0.
    for i in indices:
        x,y=a[i],b[i]
        if x is not None:
            xv=x.detach().reshape(-1).float()
            aa+=float(torch.dot(xv,xv))
        if y is not None:
            yv=y.detach().reshape(-1).float()
            bb+=float(torch.dot(yv,yv))
        if x is not None and y is not None:
            dot+=float(torch.dot(xv,yv))
    if not np.isfinite([dot,aa,bb]).all():
        raise RuntimeError("nonfinite gradient geometry")
    if aa<=0 or bb<=0:
        return {"dot":dot,"norm_a":aa**.5,"norm_b":bb**.5,
                "cosine":None,"norm_ratio_b_over_a":None}
    cosine=max(-1.,min(1.,dot/(aa*bb)**.5))
    return {"dot":dot,"norm_a":aa**.5,"norm_b":bb**.5,
            "cosine":cosine,"norm_ratio_b_over_a":(bb/aa)**.5}


def summarize(rows):
    out={}
    for pair in ("stable_vs_margin","changed_vs_margin","stable_vs_changed"):
        out[pair]={}
        for group in ("all","head","spf","upstream"):
            values=[r["geometry"][pair][group] for r in rows if pair in r["geometry"]]
            valid=[v for v in values if v["cosine"] is not None]
            cos=np.asarray([v["cosine"] for v in valid])
            out[pair][group]={"batches":len(values),"nonzero_batches":len(valid),
                              "negative_cosine_batches":int((cos<0).sum()),
                              "negative_cosine_pct":float(100*(cos<0).mean()) if len(cos) else None,
                              "mean_cosine":float(cos.mean()) if len(cos) else None,
                              "median_cosine":float(np.median(cos)) if len(cos) else None,
                              "median_norm_ratio":float(np.median([v["norm_ratio_b_over_a"] for v in valid])) if len(valid) else None}
    return out


def audit_fold(ds,groups,held,args,device):
    _,indices=fold_indices(groups,held)
    path=args.source/f"{held}_epoch200.pt"
    report=json.loads((args.source/f"{held}.json").read_text())
    protocol=report["protocol"]
    training=[s for s in SESSIONS if s!=held]
    if (protocol["official_train_only"] is not True or protocol["official_test_scored"] is not False
            or protocol["held_out_session"]!=held or protocol["seed"]!=SEED
            or protocol["epochs"]!=200 or protocol["training_sessions"]!=training
            or protocol["checkpoint_selection"]!="fixed_epoch_200_no_heldout_selection"
            or sha256_file(path)!=report["checkpoint_sha256"]):
        raise ValueError(f"invalid fold provenance: {held}")
    ids=[str(ds.keys[i]) for i in indices]
    lengths=[len(ds.videoLabels[k]) for k in ids]
    if ids!=report["held_out_dialogue_ids"] or lengths!=report["held_out_dialogue_lengths"]:
        raise ValueError("fold dialogue order mismatch")
    cp=torch.load(path,map_location="cpu",weights_only=True)
    if (cp["held_out_session"]!=held or cp["epoch"]!=200 or cp["seed"]!=SEED
            or cp["training_sessions"]!=training or cp["selection"]!="fixed_epoch_200_no_heldout_selection"):
        raise ValueError("invalid checkpoint metadata")
    model=create_model("original").to(device)
    model.load_state_dict(cp["model_state_dict"],strict=True)
    del cp
    model.eval()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params=tuple(p for n,p in named)
    buckets={"all":list(range(len(named))),
             "head":[i for i,(n,p) in enumerate(named) if n.startswith("all_output_layer.")],
             "spf":[i for i,(n,p) in enumerate(named) if n.startswith("last_gate.")]}
    excluded=set(buckets["head"]+buckets["spf"])
    buckets["upstream"]=[i for i in buckets["all"] if i not in excluded]
    if not buckets["head"] or not buckets["spf"]:
        raise RuntimeError("expected fused head/SPF parameters not found")
    loader=DataLoader(Subset(ds,indices),batch_size=BATCH,shuffle=False,
                      num_workers=0,collate_fn=ds.collate_fn)
    weights=torch.tensor([1./x for x in CLASS_WEIGHTS],device=device)
    rows=[]; all_y=[]; all_pred=[]
    for step,batch in enumerate(loader):
        t,v,a,q,u,y=[d.to(device) for d in batch[:-1]]
        q=q.permute(1,0,2)
        lens=[int(m.sum()) for m in u]
        stable,changed=subgroup_masks(y,q,u)
        holder=[]
        handle=model.all_output_layer.register_forward_hook(lambda m,i,o:holder.append(o))
        try:
            out=model(t,v,a,u,q,lens)
        finally:
            handle.remove()
        if len(holder)!=1:
            raise RuntimeError("unexpected fused classifier calls")
        logits=holder[0]
        all_y.extend(y[u.bool()].cpu().tolist())
        all_pred.extend(out[4].detach().argmax(-1)[u.bool()].cpu().tolist())
        row={"fold":held,"batch":step+1,"dialogues":list(batch[-1]),
             "stable":int(stable.sum()),"changed":int(changed.sum()),"geometry":{}}
        if stable.any() and changed.any():
            ls=F.cross_entropy(logits[stable],y[stable],weight=weights)
            lc=F.cross_entropy(logits[changed],y[changed],weight=weights)
            lm,stats=transition_margin(logits,y,q,u,"history_margin")
            row.update(stable_ce=float(ls.detach()),changed_ce=float(lc.detach()),
                       weighted_margin=float((WEIGHT*lm).detach()),violations=stats["violations"])
            losses=[ls,lc,WEIGHT*lm]
            grads=[torch.autograd.grad(loss,params,retain_graph=i<2,allow_unused=True)
                   for i,loss in enumerate(losses)]
            for name,ia,ib in (("stable_vs_margin",0,2),("changed_vs_margin",1,2),
                               ("stable_vs_changed",0,1)):
                row["geometry"][name]={g:grad_geometry(grads[ia],grads[ib],ix)
                                       for g,ix in buckets.items()}
            del grads,losses,ls,lc,lm
        rows.append(row)
        del out,logits,holder
        print(f"{held} batch={step+1} stable={row['stable']} changed={row['changed']} "
              f"stable-margin cosine={row['geometry'].get('stable_vs_margin',{}).get('all',{}).get('cosine')}",flush=True)
    if all_y!=report["labels"]:
        raise RuntimeError("OOF label alignment mismatch")
    # BATCH=8 is diagnostic, unlike original evaluation BATCH=32.
    # Report agreement rather than assert exact predictions under new padding.
    agreement=float(100*np.mean(np.asarray(all_pred)==np.asarray(report["predictions"])))
    return {"checkpoint_sha256":report["checkpoint_sha256"],"n":len(all_y),
            "prediction_agreement_pct":agreement,"rows":rows,"summary":summarize(rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--no-cuda",action="store_true")
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    trainer.set_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    ds,groups,_=load_train_partition()
    folds={}
    for held in SESSIONS:
        folds[held]=audit_fold(ds,groups,held,args,device)
    if sum(v["n"] for v in folds.values())!=5810:
        raise RuntimeError("OOF coverage mismatch")
    pooled=summarize([r for f in folds.values() for r in f["rows"]])
    print("\nTRAIN-only frozen OOF gradient geometry (not actual PGM/Adam update)")
    for pair,groups in pooled.items():
        for name,v in groups.items():
            print(pair,name,json.dumps(v),flush=True)
    for s,f in folds.items():
        print(s,"prediction agreement:",f["prediction_agreement_pct"],
              "stable-margin/all:",f["summary"]["stable_vs_margin"]["all"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump({"protocol":{"official_test_scored":False,"optimizer_updates":0,
                               "model_mode":"eval","batch_size":BATCH,"seed":SEED,
                               "objective":"weighted_fused_CE_vs_0.1_history_hinge",
                               "checkpoint_epoch":200,"actual_pgm_adam_gradient":False},
                   "folds":folds,"pooled_batch_summary":pooled},f,indent=2)
    print("Saved:",args.output)


if __name__=="__main__":
    main()
