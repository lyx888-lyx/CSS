#!/usr/bin/env python3
"""Single-seed frozen WavLM audio upgrade pilot; reuse previous baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import train_IEMOCAP as trainer
from dataloader import IEMOCAPDataset
from model import MaskedNLLLoss, MaskedKLDivLoss
from research.css_wavlm_audio import load_cache, fit_stats, apply_audio, make_audio_model, AUDIO_DIMS
from scripts.run_css_regularization_mixup import protocol as old_protocol
from research.css_weight_averaging import frozen_cpu_state
from research.v11_test_protocol import test_metrics
from scripts.run_v12_author_protocol import create_model, CLASS_WEIGHTS, SEED
from scripts.run_session_confusion_stability import load_train_partition, fold_indices, sha256_file
from scripts.run_css_cosine_swa_performance import write_new, set_device

ROOT = Path("results/css_wavlm_audio/seed61078")
CACHE = ROOT.parent
BASELINE = Path("results/css_regularization_mixup/seed61078/dev/baseline/report.json")
ARMS = ("baseline", "audio_replace", "audio_fusion")
EPOCHS = 200
INTERVAL = 5
BATCH = 32
PAPER_WF1 = 75.66


def protocol(arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "baseline":
        return old_protocol("baseline")
    p = old_protocol("baseline").copy()
    p.update(arm=arm, audio_dim=AUDIO_DIMS[arm], encoder="microsoft/wavlm-base-plus",
             pool="last_hidden_mean_std_population", normalization="training_only_zscore_floor_1e-3",
             audio_projection="private_rng_reinitialized_shared_css_unchanged")
    return p


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_loader(ds, indices, train, smoke=False):
    return DataLoader(Subset(ds,indices),batch_size=2 if smoke else BATCH,
                      shuffle=train,collate_fn=ds.collate_fn,num_workers=0,
                      generator=torch.Generator().manual_seed(SEED+(1000 if train else 2000)))


def setup(args, arm):
    trainer.set_seed(SEED)
    device=set_device(args)
    model=make_audio_model(arm).to(device)
    p=protocol(arm)
    opt_class=torch.optim.AdamW if p["optimizer"]=="AdamW" else torch.optim.Adam
    opt=opt_class(model.parameters(),lr=p["lr"],weight_decay=p["weight_decay"])
    w=torch.tensor([1/x for x in CLASS_WEIGHTS],dtype=torch.float32,device=device)
    return model,opt,MaskedNLLLoss(w),MaskedKLDivLoss(),w


def score(model,ds,indices,loader):
    _,labels,preds,masks,_=trainer.evaluate_loaded_model(model,loader)
    valid=np.asarray(masks,dtype=bool)
    y=np.asarray(labels,dtype=int)[valid]
    pred=np.asarray(preds,dtype=int)[valid]
    expected=np.concatenate([np.asarray(ds.videoLabels[ds.keys[i]],dtype=int) for i in indices])
    if not np.array_equal(y,expected) or pred.shape!=y.shape:
        raise RuntimeError("label alignment mismatch")
    return test_metrics(y,pred),y,pred


def best_row(rows):
    scored=[r for r in rows if r.get("valid_wf1") is not None]
    if not scored:
        raise ValueError("no validation scores")
    # Earliest epoch wins exact ties. No official TEST selection.
    return max(scored,key=lambda r:(r["valid_wf1"],-r["epoch"]))


def run_training(args,ds,train_idx,valid_idx,arm,epochs,mode):
    if arm!="baseline":
        cache,_=load_cache(args.cache_dir,"train")
        stats=fit_stats(ds,train_idx,cache)
        apply_audio(ds,arm,cache,stats)
    model,opt,nll,kl,w=setup(args,arm)
    train_loader=make_loader(ds,train_idx,True,mode=="smoke")
    valid_loader=make_loader(ds,valid_idx,False) if mode=="dev" else None
    history=[]
    for e in range(1,epochs+1):
        loss,acc,_,_,_,wf=trainer.train_or_eval_model(
            model,nll,kl,train_loader,e-1,optimizer=opt,train=True)
        if not np.isfinite([loss,acc,wf]).all():
            raise RuntimeError("nonfinite training metrics")
        row=dict(epoch=e,train_loss=float(loss),train_accuracy=float(acc),
                 train_wf1=float(wf),valid_wf1=None)
        if mode=="dev" and e%INTERVAL==0:
            m,_,_=score(model,ds,valid_idx,valid_loader)
            row.update(valid_wf1=m["weighted_f1"],valid_accuracy=m["accuracy"],
                       valid_macro_f1=m["macro_f1"])
        history.append(row)
        print(f"{mode} {arm} epoch={e:03d}/{epochs} train_WF1={wf:.2f}% "
              f"valid_WF1={row['valid_wf1']}",flush=True)
        if mode!="smoke":
            path=args.output_dir/("dev" if mode=="dev" else "full")/arm/"history.json"
            path.write_text(json.dumps(history,indent=2)+"\n",encoding="utf-8")
    return model,history


def develop(args,ds,groups,arm):
    tr,va=fold_indices(groups,"Ses04")
    out=args.output_dir/"dev"/arm
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    model,history=run_training(args,ds,tr,va,arm,EPOCHS,"dev")
    best=best_row(history)
    # No development weights retained: full refit starts from scratch.
    report=dict(protocol=protocol(arm),train_sessions=[1,2,3],valid_session=4,
                train_utterances=4298,valid_utterances=1512,
                official_test_scored=False,best=best,history=history,
                train_cache_sha256=sha256_file(args.cache_dir/"train.npz"))
    write_new(out/"report.json",report)
    print(f"DEV {arm} BEST epoch={best['epoch']} W-F1={best['valid_wf1']:.4f}%")
    del model


def select(args,save):
    _,cache_meta=load_cache(args.cache_dir,"train")
    reports={}
    for arm in ARMS:
        path=args.baseline_report if arm=="baseline" else args.output_dir/"dev"/arm/"report.json"
        r=read_json(path)
        if (r["protocol"]!=protocol(arm) or r["official_test_scored"] is not False or
                r["train_sessions"]!=[1,2,3] or r["valid_session"]!=4 or
                r["train_utterances"]!=4298 or r["valid_utterances"]!=1512 or
                [x["epoch"] for x in r["history"]]!=list(range(1,EPOCHS+1)) or
                [x["epoch"] for x in r["history"] if x["valid_wf1"] is not None]
                !=list(range(INTERVAL,EPOCHS+1,INTERVAL)) or r["best"]!=best_row(r["history"])):
            raise ValueError(f"incompatible dev report: {arm}")
        if arm!="baseline" and r.get("train_cache_sha256")!=cache_meta["cache_sha256"]:
            raise ValueError("development cache changed")
        reports[arm]={"epoch":r["best"]["epoch"],"wf1":r["best"]["valid_wf1"],
                      "sha256":sha256_file(path)}
    winner=max(ARMS,key=lambda a:reports[a]["wf1"])
    result={"reports":reports,"winner":winner,"seed":SEED,
            "selection":"max_Ses04_WF1_ties_arm_order_earliest_epoch",
            "official_test_used_for_selection":False,"train_cache_sha256":cache_meta["cache_sha256"]}
    for a,r in reports.items():
        print(f"{a:14s} epoch={r['epoch']:3d} VALID W-F1={r['wf1']:.4f}% "
              f"delta={r['wf1']-reports['baseline']['wf1']:+.4f} pp")
    print("Frozen winner:",winner)
    path=args.output_dir/"selection.json"
    if save:
        path.parent.mkdir(parents=True,exist_ok=True)
        write_new(path,result)
    elif read_json(path)!=result:
        raise ValueError("selection no longer matches frozen reports")
    return result


def refit(args,ds):
    sel=select(args,False)
    if sel["winner"]=="baseline":
        raise RuntimeError("No validation gain; stop rather than refit baseline alone")
    arms=list(dict.fromkeys(("baseline",sel["winner"])))
    root=args.output_dir/"full"
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite {root}")
    root.mkdir(parents=True)
    manifest={"selection_sha256":sha256_file(args.output_dir/"selection.json"),
              "train_sessions":[1,2,3,4],"train_dialogues":120,"train_utterances":5810,
              "official_test_scored":False,"primary":sel["winner"],"checkpoints":{},
              "train_cache_sha256":sel["train_cache_sha256"]}
    for arm in arms:
        out=root/arm
        out.mkdir()
        epochs=sel["reports"][arm]["epoch"]
        model,_=run_training(args,ds,list(range(len(ds))),[],arm,epochs,"full")
        state=frozen_cpu_state(model)
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
            raise RuntimeError("nonfinite checkpoint")
        path=out/"selected.pt"
        torch.save({"model_state_dict":state,"protocol":protocol(arm),"epochs":epochs},path)
        manifest["checkpoints"][arm]={"epochs":epochs,"sha256":sha256_file(path)}
        del model,state
    write_new(root/"manifest.json",manifest)
    print("Full TRAIN frozen. NO official TEST yet. Primary:",sel["winner"])


def evaluate(args):
    if not args.acknowledge_prior_test_exposure:
        raise ValueError("explicit prior TEST exposure acknowledgement required")
    sel=select(args,False)
    root=args.output_dir/"full"
    path=root/"official_test_report.json"
    if path.exists():
        raise FileExistsError(f"Already evaluated: {path}")
    manifest=read_json(root/"manifest.json")
    arms=list(dict.fromkeys(("baseline",sel["winner"])))
    if (manifest["selection_sha256"]!=sha256_file(args.output_dir/"selection.json")
            or manifest["train_sessions"]!=[1,2,3,4] or manifest["train_dialogues"]!=120
            or manifest["train_utterances"]!=5810 or manifest["official_test_scored"] is not False
            or manifest["primary"]!=sel["winner"] or set(manifest["checkpoints"])!=set(arms)
            or manifest["train_cache_sha256"]!=sel["train_cache_sha256"]):
        raise ValueError("invalid frozen manifest")
    for arm in arms:
        row=manifest["checkpoints"][arm]
        if row["epochs"]!=sel["reports"][arm]["epoch"] or row["sha256"]!=sha256_file(root/arm/"selected.pt"):
            raise ValueError("checkpoint provenance mismatch")
    train_cache,_=load_cache(args.cache_dir,"train")
    test_cache,test_meta=load_cache(args.cache_dir,"test")
    train_ds,_,_=load_train_partition()
    stats=fit_stats(train_ds,list(range(len(train_ds))),train_cache)
    del train_ds,train_cache
    device=set_device(args)
    ds=IEMOCAPDataset(train=False)
    keys=list(ds.keys)
    if (len(keys)!=31 or len(set(keys))!=31 or any(not str(k).startswith("Ses05") for k in keys)
            or sum(len(ds.videoLabels[k]) for k in keys)!=1623):
        raise ValueError("official TEST mismatch")
    ix=list(range(len(ds)))
    loader=make_loader(ds,ix,False)
    results={}
    for arm in arms:
        cp=torch.load(root/arm/"selected.pt",map_location="cpu",weights_only=True)
        if cp["protocol"]!=protocol(arm) or cp["epochs"]!=manifest["checkpoints"][arm]["epochs"]:
            raise ValueError("checkpoint metadata mismatch")
        apply_audio(ds,arm,test_cache,stats)
        model=make_audio_model(arm).to(device)
        model.load_state_dict(cp["model_state_dict"],strict=True)
        m,y,p=score(model,ds,ix,loader)
        results[arm]={"metrics":m,"predictions":p.tolist()}
        print(f"{arm} TEST ACC={m['accuracy']:.4f}% W-F1={m['weighted_f1']:.4f}% "
              f"Macro-F1={m['macro_f1']:.4f}%",flush=True)
        del model,cp
    delta=results[sel["winner"]]["metrics"]["weighted_f1"]-PAPER_WF1
    write_new(path,{"selection":sel,"manifest_sha256":sha256_file(root/"manifest.json"),
                    "historical_test_previously_exposed":True,"independent_confirmatory_result":False,
                    "paper_wf1":PAPER_WF1,"primary_delta_vs_paper_pp":delta,
                    "test_cache_sha256":test_meta["cache_sha256"],
                    "labels":y.tolist(),"results":results})
    print(f"Primary delta vs paper={delta:+.4f} pp. Saved: {path}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--preflight",action="store_true")
    m.add_argument("--smoke",action="store_true")
    m.add_argument("--dev",choices=ARMS[1:])
    m.add_argument("--select",action="store_true")
    m.add_argument("--refit",action="store_true")
    m.add_argument("--evaluate-test-once",action="store_true")
    p.add_argument("--acknowledge-prior-test-exposure",action="store_true")
    p.add_argument("--no-cuda",action="store_true")
    p.add_argument("--output-dir",type=Path,default=ROOT)
    p.add_argument("--baseline-report",type=Path,default=BASELINE)
    p.add_argument("--cache-dir",type=Path,default=CACHE)
    args=p.parse_args()
    if args.evaluate_test_once:
        evaluate(args)
        return
    if args.select:
        select(args,True)
        return
    ds,groups,meta=load_train_partition()
    if args.preflight:
        print(json.dumps(meta,indent=2))
        r=read_json(args.baseline_report)
        if r["protocol"]!=protocol("baseline") or r["official_test_scored"] is not False:
            raise ValueError("incompatible baseline report")
        print("BASELINE:",r["best"],"SHA256:",sha256_file(args.baseline_report))
        _,cache_meta=load_cache(args.cache_dir,"train")
        print("CACHE:",json.dumps(cache_meta,indent=2))
        print("PRE-FIXED ARMS:",json.dumps([protocol(a) for a in ARMS],indent=2))
    elif args.smoke:
        tr,_=fold_indices(groups,"Ses04")
        for arm in ARMS[1:]:
            ds,_,_=load_train_partition()
            run_training(args,ds,tr[:2],[],arm,1,"smoke")
            print("SMOKE PASS:",arm)
    elif args.dev:
        develop(args,ds,groups,args.dev)
    else:
        refit(args,ds)


if __name__=="__main__":
    main()
