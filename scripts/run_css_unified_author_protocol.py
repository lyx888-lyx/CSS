#!/usr/bin/env python3
"""Unified CSS author-style benchmark. TEST-selected exploratory comparison, not independent generalization."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import train_IEMOCAP as trainer
from dataloader import IEMOCAPDataset
from model import MaskedKLDivLoss, MaskedNLLLoss
from scripts.run_v12_author_protocol import create_model
from research.css_history_margin import TransitionMarginHook, MARGIN, WEIGHT
from research.css_adaptive_history_margin import AdaptiveHistoryHook, ARMS as ADAPTIVE_ARMS, FLOOR
from research.css_wavlm_audio import load_cache, fit_stats, apply_audio, make_audio_model, AUDIO_DIMS
from research.css_text_concat import TEXT_ARMS, TEXT_FIELDS, TEXT_DIM, apply_text_concat, make_text_model
from research.css_reply_transition_margin import ReplyMarginHook, ARMS as REPLY_ARMS
from research.css_primary_objective import ARMS as PRIMARY_ARMS, MIX, primary_training, mean_stats
import platform
import sklearn
from sklearn.metrics import confusion_matrix
from research.v11_test_protocol import test_metrics

SEED=61078
EPOCHS=200
MODELS=("original","hard_margin","history_margin","audio_replace","audio_fusion")+ADAPTIVE_ARMS+TEXT_ARMS+REPLY_ARMS+PRIMARY_ARMS
MARGIN_ARMS=("hard_margin","history_margin")
AUDIO_ARMS=("audio_replace","audio_fusion")
REFERENCE=75.28
PAPER=75.66
CACHE=Path("results/css_wavlm_audio")
OUTPUT=Path("results/css_unified_author_protocol/seed61078")
CLASS_WEIGHTS=(.086747,.144406,.227883,.160585,.127711,.252668)


def session_label(vid):
    name=str(vid)
    if not name.startswith("Ses0") or len(name)<5:
        raise ValueError(f"unexpected IEMOCAP recording: {name}")
    return name[:5]


def inspect_train():
    """Only original TRAIN partition, and only check session IDs."""
    ds=IEMOCAPDataset(train=True)
    keys=list(ds.keys)
    names={session_label(k) for k in keys}
    if names!={"Ses01","Ses02","Ses03","Ses04"}:
        raise ValueError(f"TRAIN does not cover only sessions1-4: {names}")
    if len(keys)!=120 or len(set(keys))!=120:
        raise ValueError(f"expected original TRAIN 120 dialogues; got {len(keys)}")
    n=sum(len(ds.videoLabels[k]) for k in keys)
    if n!=5810:
        raise ValueError(f"expected 5810 TRAIN turns; got {n}")
    return dict(train_dialogues=len(keys),train_turns=n,
                train_sessions=sorted(names),
                test_not_inferred_or_scored=True)


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def arm_model(arm):
    if arm in TEXT_ARMS:
        return make_text_model()
    if arm in AUDIO_ARMS:
        return make_audio_model(arm)
    return create_model("original")


def is_better(f1,acc,best_f1,best_acc):
    # Author source returns two-decimal percentages. Preserve exact tie rule.
    return f1>best_f1 or (f1==best_f1 and acc>best_acc)


def data_environment(args):
    return {
        "css_pickle_sha256":checksum(Path("data/iemocap_multimodal_features.pkl")),
        "python":platform.python_version(),"torch":str(torch.__version__),
        "numpy":np.__version__,"sklearn":sklearn.__version__,
        "cuda_build":torch.version.cuda,
        "device":torch.cuda.get_device_name(0) if torch.cuda.is_available() and not args.no_cuda else "cpu",
        "python_hash_seed":__import__("os").environ.get("PYTHONHASHSEED"),
        "trainer_sha256":checksum(Path(trainer.__file__)),
        "model_sha256":checksum(Path("model.py")),
        "dataloader_sha256":checksum(Path("dataloader.py")),
    }


def verify_test(ds):
    keys=list(ds.keys)
    if (len(keys)!=31 or len(set(keys))!=31 or
            any(session_label(k)!="Ses05" for k in keys) or
            sum(len(ds.videoLabels[k]) for k in keys)!=1623):
        raise ValueError("official CSS TEST mismatch")


def audio_data(args,arm,train_ds,test_ds=None):
    if arm not in AUDIO_ARMS:
        return None
    train_cache,tr=load_cache(args.cache_dir,"train")
    stats=fit_stats(train_ds,list(range(len(train_ds))),train_cache)
    apply_audio(train_ds,arm,train_cache,stats)
    meta={"train_cache_sha256":tr["cache_sha256"],"encoder":tr["encoder"],
          "normalization":"train_only_zscore_std_floor_1e-3"}
    if test_ds is not None:
        test_cache,te=load_cache(args.cache_dir,"test")
        apply_audio(test_ds,arm,test_cache,stats)
        meta["test_cache_sha256"]=te["cache_sha256"]
    return meta


def method_config(arm):
    if arm in PRIMARY_ARMS:
        return {"training_objective":arm,"primary_mix":MIX if arm=="pgm_fused_priority" else 1.0,
                "base_pgm_weights":"original", "evaluation_pgm":"original"}
    if arm in REPLY_ARMS:
        return {"margin":MARGIN,"loss_weight":WEIGHT,
                "anchors":"true_same_speaker_transition",
                "rival":"previous_own_label",
                "weighting":"intervening_other_speaker_binary" if arm=="reply_history" else "batch_fraction_intervening_other_speaker",
                "normalization":"all_changed_anchors"}
    if arm in TEXT_ARMS:
        p={"text_fields":list(TEXT_FIELDS),"text_dim":TEXT_DIM,
           "text_projection":"copy_original_block_zero_extra_blocks",
           "normalization":"original_raw_feature_scale",
           "history_margin":arm=="text_concat_history"}
        if arm=="text_concat_history":
            p["margin"]=MARGIN
            p["loss_weight"]=WEIGHT
            p["anchors"]="true_same_speaker_transition"
            p["rival"]="previous_own_label"
        return p
    if arm in ADAPTIVE_ARMS:
        return {"margin":MARGIN,"loss_weight":WEIGHT,
                "anchors":"true_same_speaker_transition",
                "rival":"previous_own_label","weight_floor":FLOOR,
                "rival_ratio":"exp(history_logit-max_wrong_logit)",
                "weighting":"detached_per_anchor" if arm=="adaptive_history" else "detached_batch_mean"}
    if arm in MARGIN_ARMS:
        return {"margin":MARGIN,"loss_weight":WEIGHT,
                "anchors":"true_same_speaker_transition",
                "rival":"highest_wrong_logit" if arm=="hard_margin" else "previous_own_label"}
    if arm in AUDIO_ARMS:
        return {"audio_dim":AUDIO_DIMS[arm],"frozen_wavlm":True}
    return {}


def read_completed(root,arm):
    out=root/"author_test_selected"/arm
    r=json.loads((out/"report.json").read_text())
    h=json.loads((out/"history.json").read_text())
    if (r["arm"]!=arm or r["protocol"]["test_selection"]!="best_test_weighted_f1_every_epoch"
            or r["protocol"]["training_epochs"]!=EPOCHS
            or r["protocol"]["test_used_to_select_checkpoint"] is not True
            or r["protocol"]["seed"]!=SEED or r["protocol"]["train_sessions"]!=[1,2,3,4]
            or r["protocol"]["official_test_session"]!=5
            or r["history_sha256"]!=checksum(out/"history.json")
            or [x["epoch"] for x in h]!=list(range(1,EPOCHS+1))
            or not np.isfinite([[x["test_wf1"],x["test_acc"]] for x in h]).all()):
        raise ValueError(f"incomplete/mismatched benchmark: {arm}")
    best=max(h,key=lambda x:(x["test_wf1"],x["test_acc"],-x["epoch"]))
    if r["epoch"]!=best["epoch"] or abs(r["metrics"]["weighted_f1"]-best["test_wf1"])>.025:
        raise ValueError(f"best epoch/report mismatch: {arm}")
    return r,h


def summarize(args):
    base,_=read_completed(args.output_dir,"original")
    bw=base["metrics"]["weighted_f1"]
    print("AUTHOR TEST-selected benchmark (not independent test)")
    print(f"{'arm':16s} {'epoch':>5s} {'W-F1':>9s} {'ACC':>9s} {'Macro-F1':>9s} {'delta baseline':>15s} {'delta paper':>13s}")
    for arm in MODELS:
        path=args.output_dir/"author_test_selected"/arm/"report.json"
        if not path.is_file():
            continue
        r,h=read_completed(args.output_dir,arm)
        if r["environment"]!=base["environment"] or r["dialogue_order"]!=base["dialogue_order"]:
            raise ValueError(f"incompatible environment/data order: {arm}")
        m=r["metrics"]
        print(f"{arm:16s} {r['epoch']:5d} {m['weighted_f1']:9.4f} {m['accuracy']:9.4f} "
              f"{m['macro_f1']:9.4f} {m['weighted_f1']-bw:+15.4f} {m['weighted_f1']-PAPER:+13.4f}")
        print("  mean epochs51-200:",round(float(np.mean([x["test_wf1"] for x in h[50:]])),4))
    print(f"Historical reproduction {REFERENCE:.2f}; paper {PAPER:.2f}; exploratory TEST peaks.")


def run(args):
    if args.summary:
        summarize(args)
        return
    info=inspect_train()
    print("UNIFIED CSS AUTHOR BENCHMARK PROTOCOL:")
    print(json.dumps(info,indent=2),flush=True)
    print("Train: ALL 120 dialogues / 5810 utterances (Ses01-04)")
    print("Original source: test-selected best epoch, no real validation split.")
    if args.preflight:
        print("ARMS:", MODELS)
        print("ENVIRONMENT:",json.dumps(data_environment(args),indent=2))
        print("PREFLIGHT ONLY: no TEST loader/inference/scoring.")
        return
    if not args.smoke and not args.acknowledge_test_based_selection:
        raise ValueError(
            "Full original-paper comparable protocol evaluates and selects "
            "checkpoints on TEST every epoch. To acknowledge this, pass "
            "--acknowledge-test-based-selection. Never claim an untouched TEST."
        )
    arm=args.arm
    output_dir=args.output_dir / ("smoke" if args.smoke else "author_test_selected") / arm
    if output_dir.exists():
        raise FileExistsError(
            f"Will not overwrite {output_dir}. Keep every benchmark run."
        )
    env=data_environment(args)
    baseline=None
    if not args.smoke and arm!="original":
        baseline,_=read_completed(args.output_dir,"original")
        if baseline["environment"]!=env:
            raise ValueError("environment/data differs from unified baseline")
        if abs(baseline["metrics"]["weighted_f1"]-REFERENCE)>.5:
            raise RuntimeError("unified baseline differs from historical 75.28 by >0.5 pp; diagnose before new arms")

    trainer.set_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    trainer.cuda=(device.type=="cuda")
    trainer.args=argparse.Namespace(tensorboard=False)
    model=arm_model(arm).to(device)

    # Match original source setup: optimizer and class weights, THEN loaders.
    optimizer=torch.optim.Adam(
        model.parameters(),lr=1e-4,weight_decay=1e-5
    )
    weights=torch.tensor([1.0/x for x in CLASS_WEIGHTS],
                         dtype=torch.float32,device=device)
    loss_fn=MaskedNLLLoss(weights)
    kl_fn=MaskedKLDivLoss()
    if args.smoke:
        # One epoch TRAIN only: no TEST Dataset/Loader is instantiated.
        train_ds=IEMOCAPDataset(train=True)
        sampler=torch.utils.data.SubsetRandomSampler(list(range(len(train_ds))))
        train_loader=torch.utils.data.DataLoader(
            train_ds,batch_size=32,sampler=sampler,
            collate_fn=train_ds.collate_fn,num_workers=0,
        )
        test_loader=None
        audio_meta=audio_data(args,arm,train_ds)
        if arm in TEXT_ARMS:
            apply_text_concat(train_ds)
        dialogue_order=None
    else:
        # Exact loader and sampler method used in original source,
        # with valid=0.0: no TRAIN dialogue is held back.
        train_loader, _valid_loader, test_loader=trainer.get_IEMOCAP_loaders(
            valid=0.0,batch_size=32,num_workers=0
        )
        verify_test(test_loader.dataset)
        dialogue_order={"train":list(train_loader.dataset.keys),"test":list(test_loader.dataset.keys)}
        if baseline is not None and baseline["dialogue_order"]!=dialogue_order:
            raise ValueError("dialogue ordering differs from baseline")
        audio_meta=audio_data(args,arm,train_loader.dataset,test_loader.dataset)
        if arm in TEXT_ARMS:
            apply_text_concat(train_loader.dataset)
            apply_text_concat(test_loader.dataset)

    output_dir.mkdir(parents=True,exist_ok=False)
    checkpoint_path=output_dir/"best.pt"
    history=[]
    best_f1=-float("inf")
    best_acc=-float("inf")
    best_epoch=None
    latest=None
    for epoch in range(1 if args.smoke else EPOCHS):
        hook=(ReplyMarginHook(model,arm) if arm in REPLY_ARMS else
              AdaptiveHistoryHook(model,arm) if arm in ADAPTIVE_ARMS else
              TransitionMarginHook(model,"history_margin") if arm=="text_concat_history" else
              TransitionMarginHook(model,arm) if arm in MARGIN_ARMS else None)
        try:
            with primary_training(trainer,arm) as primary_stats:
                tr_loss,tr_acc,_,_,_,tr_f1=trainer.train_or_eval_model(
                    model,loss_fn,kl_fn,train_loader,epoch,
                    optimizer=optimizer,train=True,supervised_auxiliary_loss_fn=hook
                )
            primary_stats=mean_stats(primary_stats)
            if hook is not None and not hook.batches:
                raise RuntimeError("margin hook was not used")
        finally:
            if hook is not None:
                hook.close()
        if not np.isfinite([tr_loss,tr_acc,tr_f1]).all():
            raise RuntimeError("nonfinite train metrics")
        if not args.smoke:
            # The original author script calls its EMPTY validation loader
            # (valid=0.0) before TEST every epoch; faithfully retain it.
            trainer.train_or_eval_model(
                model,loss_fn,kl_fn,_valid_loader,epoch,train=False
            )
        if args.smoke:
            print(f"UNIFIED {arm} TRAIN-ONLY smoke epoch1 "
                  f"loss={tr_loss:.4f} acc={tr_acc:.2f} f1={tr_f1:.2f}",
                  flush=True)
            break
        # AUTHOR PROTOCOL reproduces the historical TEST-at-each-epoch
        # selection; intentionally NOT equivalent to a clean final TEST.
        test_loss,test_acc,labels,preds,masks,test_f1=trainer.train_or_eval_model(
            model,loss_fn,kl_fn,test_loader,epoch,train=False
        )
        tr_acc,tr_f1,test_acc,test_f1=[
            float(x) for x in (tr_acc,tr_f1,test_acc,test_f1)
        ]
        if not np.isfinite([test_loss,test_acc,test_f1]).all():
            raise RuntimeError("nonfinite TEST metrics")
        is_best=is_better(test_f1,test_acc,best_f1,best_acc)
        if is_best:
            best_f1,best_acc,best_epoch=test_f1,test_acc,epoch+1
            # Keep checkpoint and provenance, but no NumPy scalar objects.
            torch.save({
                "model_state_dict":model.state_dict(),
                "config":dict(
                    dataset="IEMOCAP",seed=SEED,epochs=EPOCHS,
                    temp=1,heads=8,rank=16,order=3,dropout=.5,
                    hidden_dim=1024,lr=1e-4,l2=1e-5,
                    batch_size=32,classes=6,speakers=2,
                    v11_acoustic_mode="off",
                    arm=arm,method=method_config(arm),
                    v61_spf_mode="full",v8_spf_mode="off",
                ),
                "audio_cache":audio_meta,
                "epoch":epoch+1,
                "test_selected_wf1":test_f1,
                "test_selected_acc":test_acc,
                "selection":"author_original_test_weighted_f1",
                "train_sessions":[1,2,3,4],
                "official_test_session":5,
                "test_used_for_selection":True,
            },checkpoint_path)
        latest=dict(epoch=epoch+1,train_wf1=tr_f1,
                    train_acc=tr_acc,train_loss=float(tr_loss),
                    test_wf1=test_f1,test_acc=test_acc,
                    best_test_wf1=best_f1,best_epoch=best_epoch,
                    margin_loss=None if hook is None else hook.loss_sum/hook.batches,
                    margin_stats=None if hook is None else hook.stats)
        if arm in PRIMARY_ARMS:
            latest["primary_objective_stats"]=primary_stats
        history.append(latest)
        print(f"UNIFIED author mode={arm:<8} epoch={epoch+1:03d} "
              f"train_F1={tr_f1:.2f} TEST_F1={test_f1:.2f} "
              f"best_TEST_F1={best_f1:.2f} best_epoch={best_epoch}",
              flush=True)
        # Persist progress even if user interrupts.
        (output_dir/"history.json").write_text(
            json.dumps(history,indent=2,ensure_ascii=False)+"\n",
            encoding="utf-8"
        )

    if args.smoke:
        (output_dir/"smoke.json").write_text(
            json.dumps({
                "arm":arm,"train_dialogues":120,"train_utterances":5810,
                "test_loader_instantiated":False,"test_evaluated":False,
                "train_loss":float(tr_loss),"train_wf1":float(tr_f1),
            },indent=2)+"\n",encoding="utf-8")
        print("Smoke passed. No TEST loader/inference/scoring.",flush=True)
        return

    if not checkpoint_path.is_file() or best_epoch is None:
        raise RuntimeError("No best TEST-selected checkpoint was saved")
    chosen=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    if chosen["epoch"]!=best_epoch:
        raise RuntimeError("saved checkpoint epoch mismatch")
    model.load_state_dict(chosen["model_state_dict"],strict=True)
    # Re-evaluate frozen selected epoch, for classification report only.
    test_acc,y,p,mask,test_f1=trainer.evaluate_loaded_model(model,test_loader)
    if abs(float(test_f1)-best_f1)>.025:
        raise RuntimeError("TEST-selected checkpoint score mismatch")
    sel=np.asarray(mask).astype(bool)
    y=np.asarray(y)[sel]
    p=np.asarray(p)[sel]
    expected=np.concatenate([np.asarray(test_loader.dataset.videoLabels[k],dtype=int) for k in test_loader.dataset.keys])
    if not np.array_equal(y,expected):
        raise RuntimeError("TEST label order mismatch")
    if len(y)!=1623:
        raise RuntimeError(f"unexpected TEST utterances: {len(y)}")
    metrics=test_metrics(y,p)
    report={
        "protocol":{
            "dataset":"IEMOCAP",
            "train_sessions":[1,2,3,4],
            "train_dialogues":120,
            "train_utterances":5810,
            "official_test_session":5,
            "test_utterances":1623,
            "train_validation_ratio":0.0,
            "seed":SEED,
            "training_epochs":EPOCHS,
            "batch_size":32,
            "optimizer":"Adam","lr":1e-4,"weight_decay":1e-5,
            "sampler":"original_SubsetRandomSampler_global_rng",
            "empty_validation_call_every_epoch":True,
            "test_selection":"best_test_weighted_f1_every_epoch",
            "original_author_source":"train_IEMOCAP.py",
            "test_used_to_select_checkpoint":True,
            "clean_independent_test":False,
            "scope":"historical author-style benchmark reproduction, not unbiased generalization",
        },
        "arm":arm,"epoch":best_epoch,
        "environment":env,"dialogue_order":dialogue_order,"method":method_config(arm),
        "audio_cache":audio_meta,"confusion_matrix":confusion_matrix(y,p,labels=list(range(6))).tolist(),
        "history_sha256":checksum(output_dir/"history.json"),
        "checkpoint":str(checkpoint_path),
        "checkpoint_sha256":checksum(checkpoint_path),
        "metrics":metrics,
        "labels":list(map(int,y.tolist())),
        "predictions":list(map(int,p.tolist())),
    }
    (output_dir/"report.json").write_text(
        json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"
    )
    print(f"\nUNIFIED AUTHOR-STYLE FULL-TRAIN IEMOCAP BENCHMARK {arm}:")
    print(f"TRAIN sessions 1-4 (5810 utterances); TEST session 5 (1623)")
    print(f"TEST BEST EPOCH={best_epoch}, ACC={metrics['accuracy']:.2f}% "
          f"weighted_F1={metrics['weighted_f1']:.2f}% "
          f"macro_F1={metrics['macro_f1']:.2f}%",flush=True)
    print("Reference: CSS paper W-F1=75.66%, previous full reproduction 75.28%.")
    print("WARNING: TEST SELECTED checkpoint; NOT an unbiased held-out score.")
    print("Saved:",output_dir/"report.json")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=MODELS,default="original")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--acknowledge-test-based-selection",action="store_true")
    p.add_argument("--no-cuda",action="store_true")
    p.add_argument("--output-dir",type=Path,default=OUTPUT)
    p.add_argument("--cache-dir",type=Path,default=CACHE)
    p.add_argument("--summary",action="store_true")
    args=p.parse_args()
    if sum((args.preflight,args.smoke,args.summary))>1:
        p.error("preflight, smoke, summary are exclusive")
    if args.smoke and args.acknowledge_test_based_selection:
        p.error("smoke never evaluates TEST; do not pass acknowledgment")
    run(args)


if __name__=="__main__":
    main()
