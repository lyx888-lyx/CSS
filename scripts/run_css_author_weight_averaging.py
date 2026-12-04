"""Replay existing author trajectories and score fixed EMA/SWA shadows.

All original train/empty-valid/raw-test calls are preserved. Extra averaged
evaluation uses isolated RNG and restores raw parameters/buffers in place.
No TEST score influences optimizer updates or averaging schedules.
"""
import argparse
import json
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

import train_IEMOCAP as trainer
from dataloader import IEMOCAPDataset
from model import MaskedNLLLoss, MaskedKLDivLoss
from research.css_history_margin import TransitionMarginHook
from research.css_weight_averaging import (
    EpochWeightAverager, frozen_cpu_state, EMA_START, EMA_DECAY, SWA_START,
)
from research.v11_test_protocol import test_metrics
from scripts.run_css_unified_author_protocol import (
    OUTPUT, EPOCHS, SEED, CLASS_WEIGHTS, PAPER, inspect_train, verify_test,
    data_environment, read_completed, checksum, arm_model, is_better,
)

ROOT=Path("results/css_author_weight_averaging/seed61078")
BASES=("original","history_margin")


def averages():
    return {"ema":EpochWeightAverager("ema",EMA_START,EMA_DECAY),
            "swa":EpochWeightAverager("swa",SWA_START)}


@contextmanager
def shadow_state(model,shadow,raw):
    """Do not replace Parameter objects or mutate optimizer state."""
    devices=sorted({p.device.index for p in model.parameters() if p.is_cuda})
    modes=[(m,m.training) for m in model.modules()]
    np_state=np.random.get_state()
    py_state=random.getstate()
    with torch.random.fork_rng(devices=devices):
        try:
            model.load_state_dict(shadow,strict=True)
            model.eval()
            yield
        finally:
            model.load_state_dict(raw,strict=True)
            for m,mode in modes:
                m.training=mode
            np.random.set_state(np_state)
            random.setstate(py_state)


def verify_replay(row,ref):
    for key in ("epoch","train_wf1","train_acc","train_loss","test_wf1","test_acc"):
        if row[key]!=ref[key]:
            raise RuntimeError(f"RAW replay diverged epoch={row['epoch']} {key}: {row[key]} vs {ref[key]}; stop and diagnose")


def score(model,loader):
    acc,y,p,mask,wf=trainer.evaluate_loaded_model(model,loader)
    valid=np.asarray(mask,dtype=bool)
    y,p=np.asarray(y,dtype=int)[valid],np.asarray(p,dtype=int)[valid]
    expected=np.concatenate([np.asarray(loader.dataset.videoLabels[k],dtype=int)
                             for k in loader.dataset.keys])
    if len(y)!=1623 or not np.array_equal(y,expected) or not np.isfinite([acc,wf]).all():
        raise RuntimeError("invalid averaged evaluation alignment/metrics")
    return float(acc),float(wf),y,p


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")


def run(args):
    inspect_train()
    base=args.base
    ref,ref_history=read_completed(args.reference_dir,base)
    if data_environment(args)!=ref["environment"]:
        raise ValueError("environment/source/data differs from reference")
    if not args.smoke and not args.acknowledge_test_based_selection:
        raise ValueError("explicit TEST-selection acknowledgement required")
    out=args.output_dir/("smoke" if args.smoke else "full")/base
    if out.exists():
        raise FileExistsError(f"Refusing overwrite: {out}")
    trainer.set_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    trainer.cuda=device.type=="cuda"
    trainer.args=argparse.Namespace(tensorboard=False)
    model=arm_model(base).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    weights=torch.tensor([1./x for x in CLASS_WEIGHTS],dtype=torch.float32,device=device)
    nll,kl=MaskedNLLLoss(weights),MaskedKLDivLoss()
    if args.smoke:
        ds=IEMOCAPDataset(train=True)
        train_loader=torch.utils.data.DataLoader(
            ds,batch_size=32,sampler=torch.utils.data.SubsetRandomSampler(list(range(len(ds)))),
            collate_fn=ds.collate_fn,num_workers=0)
    else:
        train_loader,valid_loader,test_loader=trainer.get_IEMOCAP_loaders(
            valid=0.0,batch_size=32,num_workers=0)
        verify_test(test_loader.dataset)
        if ref["dialogue_order"]!={"train":list(train_loader.dataset.keys),
                                  "test":list(test_loader.dataset.keys)}:
            raise ValueError("reference dialogue order mismatch")
    out.mkdir(parents=True,exist_ok=False)
    avgs=averages()
    if args.smoke:
        avgs={"ema":EpochWeightAverager("ema",1,EMA_DECAY),
              "swa":EpochWeightAverager("swa",1)}
    history=[]
    best={}
    for e in range(1,2 if args.smoke else EPOCHS+1):
        hook=TransitionMarginHook(model,"history_margin") if base=="history_margin" else None
        try:
            loss,acc,_,_,_,wf=trainer.train_or_eval_model(
                model,nll,kl,train_loader,e-1,optimizer=optimizer,train=True,
                supervised_auxiliary_loss_fn=hook)
        finally:
            if hook is not None:
                hook.close()
        if not np.isfinite([loss,acc,wf]).all():
            raise RuntimeError("nonfinite train metrics")
        for avg in avgs.values():
            avg.update(model,e)
        if args.smoke:
            raw=frozen_cpu_state(model)
            for avg in avgs.values():
                with shadow_state(model,avg.shadow,raw):
                    pass
            print("SMOKE PASS: train and shadow restoration, no TEST.",flush=True)
            write(out/"smoke.json",{"base":base,"official_test_scored":False})
            return
        trainer.train_or_eval_model(model,nll,kl,valid_loader,e-1,train=False)
        _,ta,_,_,_,tw=trainer.train_or_eval_model(model,nll,kl,test_loader,e-1,train=False)
        row={"epoch":e,"train_loss":float(loss),"train_acc":float(acc),
             "train_wf1":float(wf),"test_acc":float(ta),"test_wf1":float(tw),"averages":{}}
        # Check every raw epoch, not only peak. Stop on any deviation.
        verify_replay(row,ref_history[e-1])
        active={k:v for k,v in avgs.items() if v.count}
        if active:
            raw=frozen_cpu_state(model)
            for k,avg in active.items():
                with shadow_state(model,avg.shadow,raw):
                    a,w,_,_=score(model,test_loader)
                row["averages"][k]={"test_acc":a,"test_wf1":w,"updates":avg.count}
                old=best.get(k)
                if old is None or is_better(w,a,old["test_wf1"],old["test_acc"]):
                    best[k]={"epoch":e,"test_wf1":w,"test_acc":a,"averager":avg.summary()}
                    torch.save({"model_state_dict":avg.get_state(),"base":base,"mode":k,
                                "selection":"author_test_selected_average_candidates",
                                **best[k]},out/f"{k}_best.pt")
            del raw
        history.append(row)
        print(f"{base} epoch={e:03d} RAW={tw:.2f} replay=OK " +
              " ".join(f"{k}={v['test_wf1']:.2f} best={best[k]['test_wf1']:.2f}" for k,v in row["averages"].items()),flush=True)
        write(out/"history.json",history)
    results={}
    for k,b in best.items():
        path=out/f"{k}_best.pt"
        cp=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(cp["model_state_dict"],strict=True)
        a,w,y,p=score(model,test_loader)
        if a!=b["test_acc"] or w!=b["test_wf1"]:
            raise RuntimeError("selected average score mismatch")
        rows=[r for r in history if k in r["averages"]]
        scores=[r["averages"][k]["test_wf1"] for r in rows]
        raw_scores=[r["test_wf1"] for r in rows]
        results[k]={**b,"metrics":test_metrics(y,p),"candidate_count":len(rows),
                    "eligible_start":rows[0]["epoch"],"eligible_end":rows[-1]["epoch"],
                    "mean_wf1":float(np.mean(scores)),"matched_raw_mean_wf1":float(np.mean(raw_scores)),
                    "matched_raw_peak_wf1":float(max(raw_scores)),
                    "checkpoint_sha256":checksum(path),"labels":y.tolist(),"predictions":p.tolist(),
                    "confusion_matrix":confusion_matrix(y,p,labels=list(range(6))).tolist()}
    write(out/"report.json",{"base":base,"raw_replay_all_200_verified":True,
                            "reference_history_sha256":ref["history_sha256"],
                            "reference_peak_wf1":ref["metrics"]["weighted_f1"],
                            "environment":ref["environment"],
                            "history_sha256":checksum(out/"history.json"),
                            "official_test_used_for_selection":True,
                            "independent_test":False,"results":results})
    print("Saved:",out/"report.json")


def summary(args):
    print("AUTHOR-style averaged candidates (TEST-selected, exploratory)")
    for base in BASES:
        out=args.output_dir/"full"/base
        path=out/"report.json"
        if not path.is_file():
            continue
        r=json.loads(path.read_text())
        ref,_=read_completed(args.reference_dir,base)
        if (r["reference_history_sha256"]!=ref["history_sha256"] or
                r["history_sha256"]!=checksum(out/"history.json") or
                r["raw_replay_all_200_verified"] is not True):
            raise ValueError("replay provenance mismatch")
        for k,v in r["results"].items():
            m=v["metrics"]; wf=m["weighted_f1"]
            print(f"{base:15s} {k} epoch={v['epoch']:3d} candidates={v['candidate_count']:3d} "
                  f"W-F1={wf:.4f}% ACC={m['accuracy']:.4f}% Macro-F1={m['macro_f1']:.4f}% "
                  f"delta raw peak={wf-ref['metrics']['weighted_f1']:+.4f} pp delta paper={wf-PAPER:+.4f} pp")
            print(f"  eligible {v['eligible_start']}-{v['eligible_end']}: "
                  f"avg mean={v['mean_wf1']:.4f} raw mean={v['matched_raw_mean_wf1']:.4f} "
                  f"raw peak={v['matched_raw_peak_wf1']:.4f}")
    print("Each base has 200 raw candidates; EMA 101 and SWA 50 additional fixed-window candidates.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",choices=BASES,default="original")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--summary",action="store_true")
    p.add_argument("--no-cuda",action="store_true")
    p.add_argument("--acknowledge-test-based-selection",action="store_true")
    p.add_argument("--reference-dir",type=Path,default=OUTPUT)
    p.add_argument("--output-dir",type=Path,default=ROOT)
    args=p.parse_args()
    if args.smoke and (args.summary or args.acknowledge_test_based_selection):
        p.error("smoke must be train-only")
    if args.summary:
        summary(args)
    else:
        run(args)


if __name__=="__main__":
    main()
