#!/usr/bin/env python3
"""Single-seed performance pilot: CSS late cosine decay + fixed SWA.

One full TRAIN trajectory, no validation/test access during training.
Keep original PGM, SPF, features, seed, sampler, Adam and epoch budget.
Compare the frozen RAW and SWA checkpoints in one exploratory Session5
evaluation; SWA is the primary candidate, RAW is a diagnostic control.
Session5 is historically exposed, NOT an independent holdout.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import train_IEMOCAP as trainer
from dataloader import IEMOCAPDataset
from model import MaskedNLLLoss, MaskedKLDivLoss
from research.css_weight_averaging import EpochWeightAverager, frozen_cpu_state
from research.v11_test_protocol import test_metrics
from scripts.run_v12_author_protocol import CLASS_WEIGHTS, SEED, create_model
from scripts.run_css_weight_averaging import (
    file_hash, verify_preflight, create_train_loader,
)

OUTPUT = Path("results/css_cosine_swa_performance/seed61078")
ARMS = ("raw_final", "swa_final")
PRIMARY = "swa_final"
PAPER_WF1 = 75.66
EPOCHS = 200
SWA_START = 151


def epoch_lr(epoch):
    if not 1 <= epoch <= EPOCHS:
        raise ValueError("epoch must be 1..200")
    if epoch <= 100:
        return 1e-4
    progress = (epoch-100)/100
    return 1e-5 + (1e-4-1e-5)*.5*(1+math.cos(math.pi*progress))


def protocol():
    return {
        "train_sessions":[1,2,3,4],"train_dialogues":120,
        "train_utterances":5810,"seed":SEED,"epochs":EPOCHS,
        "batch_size":32,"optimizer":"Adam","weight_decay":1e-5,
        "lr_first_100":1e-4,"lr_last":1e-5,"lr_schedule":"late_cosine",
        "swa_start":SWA_START,"swa_updates":50,
        "original_PGM_SPF":True,"primary":PRIMARY,
        "official_test_scored_during_training":False,
        "selection":"fixed_final_epoch_not_test",
    }


def write_new(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)
        f.write("\n")


def set_device(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    trainer.cuda = device.type=="cuda"
    trainer.args = argparse.Namespace(tensorboard=False)
    return device


def train(args):
    verify_preflight()
    out = args.output_dir / "full"
    if not args.smoke and out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    trainer.set_seed(SEED)
    device=set_device(args)
    model=create_model("original").to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=epoch_lr(1),weight_decay=1e-5)
    nll=MaskedNLLLoss(torch.tensor([1/w for w in CLASS_WEIGHTS],
                                  dtype=torch.float32,device=device))
    kl=MaskedKLDivLoss()
    ds=IEMOCAPDataset(train=True)
    loader=(DataLoader(Subset(ds,[0,1]),batch_size=2,shuffle=False,
                       collate_fn=ds.collate_fn,num_workers=0)
            if args.smoke else create_train_loader(ds))
    swa=EpochWeightAverager("swa",start_epoch=1 if args.smoke else SWA_START)
    history=[]
    if not args.smoke:
        out.mkdir(parents=True,exist_ok=False)
    for epoch in range(1,2 if args.smoke else EPOCHS+1):
        lr=epoch_lr(epoch)
        for group in optimizer.param_groups:
            group["lr"]=lr
        loss,acc,_,_,_,wf=trainer.train_or_eval_model(
            model,nll,kl,loader,epoch-1,optimizer=optimizer,train=True)
        if not np.isfinite([loss,acc,wf]).all():
            raise RuntimeError("nonfinite training metrics")
        swa.update(model,epoch)
        history.append(dict(epoch=epoch,lr=lr,train_loss=float(loss),
                            train_accuracy=float(acc),train_wf1=float(wf)))
        print(f"epoch={epoch:03d} lr={lr:.8f} train_WF1={wf:.2f}% "
              f"loss={loss:.4f} SWA_updates={swa.count}",flush=True)
        if not args.smoke:
            (out/"history.json").write_text(json.dumps(history,indent=2)+"\n",encoding="utf-8")
    if args.smoke:
        if swa.count!=1:
            raise RuntimeError("smoke averaging failed")
        model.load_state_dict(swa.get_state(),strict=True)
        print("SMOKE PASS: original CSS forward/backward and SWA; no TEST.")
        return
    if swa.count!=50:
        raise RuntimeError("wrong averaging count")
    manifest={"protocol":protocol(),"checkpoints":{}}
    for arm,state in (("raw_final",frozen_cpu_state(model)),("swa_final",swa.get_state())):
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
            raise RuntimeError(f"nonfinite checkpoint {arm}")
        path=out/f"{arm}.pt"
        torch.save({"model_state_dict":state,"arm":arm,"protocol":protocol()},path)
        manifest["checkpoints"][arm]=file_hash(path)
    write_new(out/"manifest.json",manifest)
    print("Frozen 2 checkpoints; NO official TEST. Primary:",PRIMARY)


def evaluate(args):
    if not args.acknowledge_prior_test_exposure:
        raise ValueError("Session5 historically exposed; explicit acknowledgement required")
    out=args.output_dir/"full"
    report=out/"official_test_report.json"
    if report.exists():
        raise FileExistsError(f"Already evaluated: {report}")
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("protocol")!=protocol() or set(manifest.get("checkpoints",{}))!=set(ARMS):
        raise ValueError("invalid frozen training manifest")
    for arm in ARMS:
        path=out/f"{arm}.pt"
        if file_hash(path)!=manifest["checkpoints"][arm]:
            raise ValueError(f"checkpoint hash mismatch: {arm}")
    verify_preflight()
    device=set_device(args)
    ds=IEMOCAPDataset(train=False)
    keys=list(ds.keys)
    if (len(keys)!=31 or len(set(keys))!=31 or
            any(not str(k).startswith("Ses05") for k in keys) or
            sum(len(ds.videoLabels[k]) for k in keys)!=1623):
        raise ValueError("expected official TEST: 31 unique Session5 dialogues, 1623 utterances")
    expected=np.concatenate([np.asarray(ds.videoLabels[k],dtype=int) for k in keys])
    loader=DataLoader(ds,batch_size=32,shuffle=False,collate_fn=ds.collate_fn,num_workers=0)
    results={}
    for arm in ARMS:
        cp=torch.load(out/f"{arm}.pt",map_location="cpu",weights_only=True)
        if cp["arm"]!=arm or cp["protocol"]!=protocol():
            raise ValueError("checkpoint metadata mismatch")
        model=create_model("original").to(device)
        model.load_state_dict(cp["model_state_dict"],strict=True)
        _,labels,preds,masks,_=trainer.evaluate_loaded_model(model,loader)
        valid=np.asarray(masks,dtype=bool)
        y=np.asarray(labels,dtype=int)[valid]
        p=np.asarray(preds,dtype=int)[valid]
        if not np.array_equal(y,expected) or p.shape!=y.shape:
            raise RuntimeError("TEST label/order mismatch")
        metrics=test_metrics(y,p)
        results[arm]={"metrics":metrics,"predictions":p.tolist()}
        print(f"{arm} TEST ACC={metrics['accuracy']:.4f}% "
              f"W-F1={metrics['weighted_f1']:.4f}% "
              f"Macro-F1={metrics['macro_f1']:.4f}%",flush=True)
        del cp,model
    primary=float(results[PRIMARY]["metrics"]["weighted_f1"])
    write_new(report,{"protocol":protocol(),"historical_test_previously_exposed":True,
                      "independent_confirmatory_result":False,"paper_reference_wf1":PAPER_WF1,
                      "primary_above_paper":primary>PAPER_WF1,
                      "primary_delta_vs_paper_pp":primary-PAPER_WF1,
                      "labels":expected.tolist(),"results":results,
                      "manifest_sha256":file_hash(out/"manifest.json")})
    print(f"Primary {PRIMARY}: delta vs paper={primary-PAPER_WF1:+.4f} pp")
    print("Exploratory result, not independent confirmation. Saved:",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight",action="store_true")
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--train",action="store_true")
    modes.add_argument("--evaluate-test-once",action="store_true")
    parser.add_argument("--acknowledge-prior-test-exposure",action="store_true")
    parser.add_argument("--no-cuda",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    args=parser.parse_args()
    if args.preflight:
        print(json.dumps(verify_preflight(),indent=2))
        print("PRE-FIXED PROTOCOL",json.dumps(protocol(),indent=2))
    elif args.smoke or args.train:
        train(args)
    else:
        evaluate(args)


if __name__=="__main__":
    main()
