"""CSS/Divide frozen official test comparison, historical test exposure acknowledged.
Reuses audited DnR implementation, never evaluates test during training.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[2]
DNR = ROOT / "research_scripts/dnr_css_v1"
OUT = ROOT / "results/css_divide_frozen_test_v1"
SEEDS = (61078, 2026)
ARMS = ("A", "B")
DATA = ROOT / "data/iemocap_multimodal_features.pkl"
DATA_SHA = "368c20fa87ea49fe9f068a5755085538e4d5d44ef4f1431794975c7ddbcbcbe2"
SOURCES = {
    "css_original.py": "d5b924cda66f8e67d9febb942ba238d63152bca3ee0ad5ddb5105f64d8875096",
    "data_original.py": "f101d040f791e25ec480f8380aa6f9c138acf7215d037322e5eb3fd575daeedf",
    "dnr_css.py": "0bbbd6574973b85c680a1e8223b2c6fae9a89786eae8530c6cebcc24697a772f",
    "vendor/divide_decomp.py": "f348b4102235f958c40be4c64f44bee1f6ce3be020d1b3172c4222f619691ca5",
    "vendor/info_nce.py": "b71675af005649dd72a4feb64622f461d0c6541229c470b051e31be8d32a3630",
    "train_dnr.py": "d6d6b6d60840c5aa3332ae41851b219601eec66586b89418911942328c31a1bc",
}
PRE = {"epochs":200,"batch_size":18,"optimizer":"Adam","lr":1e-4,"weight_decay":1e-8,"gradient_clip_L2":2.0,"component_dim":256,"output_classes":6,"objective":"CE + 5*corr","selection":"terminal_epoch200","private_seed_offset":300000,"loader_seed_offset":3000}
CONFIG = {"epochs":200,"batch_size":32,"lr":1e-4,"weight_decay":1e-5,"hidden":1024,"heads":8,"rank":16,"order":3,"dropout":0.5,"seeds":list(SEEDS),"arms":list(ARMS),"train_sessions":["Ses01","Ses02","Ses03","Ses04"],"test_session":"Ses05","ensemble_probability_weight":0.5,"selection":"fixed terminal epoch200 only","Divide_pretrain":PRE,"test_exposure":"Ses05 was previously used for author-protocol selection; this is NOT an independent test.","primary":"mean of seed-matched A+B ensembles versus mean of A single models; compare against A+A as capacity-matched ensemble control","no_test_based_selection":True}

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def dump(p,v):
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
    t.replace(p)

def runtime():
    os.chdir(ROOT)
    require(sha(DATA)==DATA_SHA,"Data digest mismatch")
    for p,h in SOURCES.items():
        require(sha(DNR/p)==h,"Reviewed DnR source mismatch: "+p)
    sys.path.insert(0,str(DNR))
    import torch
    torch.set_num_threads(2)
    return torch

def protocol():
    return {"config":CONFIG,"data_sha256":DATA_SHA,"sources":SOURCES,"script_sha256":sha(Path(__file__))}

def frozen():
    require(read(OUT/"PROTOCOL.json")==protocol(),"Frozen protocol mismatch")

def train_data():
    import numpy as np
    from data_original import IEMOCAPDataset
    ds=IEMOCAPDataset(train=True)
    ids=list(map(str,ds.keys))
    require(len(ids)==120 and len(set(ids))==120 and {v[:5] for v in ids}==set(CONFIG["train_sessions"]),"Train split mismatch")
    counts=np.bincount(np.concatenate([np.asarray(ds.videoLabels[k]) for k in ds.keys]),minlength=6)
    require(len(counts)==6 and int(counts.sum())==5810 and (counts>0).all(),"Train label mismatch")
    return ds,ids,counts

def preflight():
    torch=runtime()
    from dnr_css import DnRCSS
    from train_dnr import seed,statehash
    ds,ids,counts=train_data()
    seed(SEEDS[0])
    a=DnRCSS("A",SEEDS[0])
    ha=statehash(a.common_state())
    require(sum(p.numel() for p in a.parameters())==50452563,"Baseline parameter count")
    del a
    seed(SEEDS[0])
    b=DnRCSS("B",SEEDS[0])
    require(ha==statehash(b.common_state()),"A/B common initialization differs")
    require(all(not p.requires_grad for p in b.divider.parameters()),"Divider not frozen")
    del b
    OUT.mkdir(parents=True,exist_ok=False)
    dump(OUT/"PROTOCOL.json",protocol())
    dump(OUT/"PREFLIGHT.json",{"train_dialogue_ids":ids,"train_counts":counts.tolist(),"common_init_verified":True,"torch":str(torch.__version__),"cuda":torch.version.cuda})
    print("PREFLIGHT PASSED; TRAIN ONLY; protocol frozen",flush=True)

def run(sd,arm):
    torch=runtime()
    frozen()
    require(torch.cuda.is_available(),"CUDA required")
    import numpy as np
    from torch.utils.data import DataLoader,Subset
    import train_dnr as d
    from dnr_css import DnRCSS,DnRPGM,shared_params
    from css_original import MaskedNLLLoss,MaskedKLDivLoss
    ds,ids,counts=train_data()
    require(ids==read(OUT/"PREFLIGHT.json")["train_dialogue_ids"],"Train order changed")
    idx=list(range(len(ds)))
    out=OUT/"full"/str(sd)/arm
    out.mkdir(parents=True,exist_ok=False)
    pre=None
    if arm=="B":
        # Original reviewed pretraining function: no evaluation, only train indices.
        d.OUT=OUT
        pre=d.pretrain("full",sd,ds,idx,CONFIG)
        require(pre["epoch"]==200 and d.sha(pre["path"])==pre["sha256"],"Divide checkpoint mismatch")
        pm=read(Path(pre["path"]).parent/"RUN_METADATA.json")
        require(pm["train_dialogues"]==ids and pm["heldout_used"] is False,"Divide fit scope mismatch")
    d.seed(sd)
    m=DnRCSS(arm,sd).cuda()
    initial=d.statehash(m.common_state())
    if arm=="B":
        cp=torch.load(pre["path"],map_location="cpu",weights_only=False)
        m.divider.load_state_dict(cp["model_state_dict"],strict=True)
        del cp
    dh=d.statehash(m.divider) if arm=="B" else None
    gen=torch.Generator().manual_seed(sd+1000)
    loader=DataLoader(Subset(ds,idx),batch_size=32,shuffle=True,collate_fn=ds.collate_fn,num_workers=0,generator=gen)
    require(len(loader)==4,"Expected four updates per epoch")
    w=torch.tensor(counts.sum()/counts,dtype=torch.float32,device="cuda")
    opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-5)
    pgm=DnRPGM(MaskedNLLLoss(w),MaskedKLDivLoss())
    shared=shared_params(m)
    meta={"seed":sd,"arm":arm,"train_dialogue_ids":ids,"train_class_counts":counts.tolist(),"class_weights":w.cpu().tolist(),"initial_css_state_sha256":initial,"pretrained":pre,"divider_state_sha256":dh,"params":sum(p.numel() for p in m.parameters()),"protocol_sha256":sha(OUT/"PROTOCOL.json"),"test_used":False}
    dump(out/"RUN_METADATA.json",meta)
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1,201):
        m.train()
        totals=np.zeros(10)
        n=0
        yy=[]; pp=[]; order=[]
        rng=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
        for data in loader:
            args,y,mask=d.batch_data(data)
            valid=mask.bool()
            k=int(valid.sum())
            order+=list(map(str,data[-1]))
            opt.zero_grad(set_to_none=True)
            r=m(*args)
            loss,a,parts=pgm(r,y.flatten(),mask,shared)
            require(torch.isfinite(loss).item() and torch.isfinite(a).all().item(),"Nonfinite PGM")
            require(abs(float(a.sum())-1)<1e-5 and float(a.min())>=-1e-6,"Invalid PGM weights")
            loss.backward()
            for p in m.parameters():
                if p.grad is not None:
                    require(torch.isfinite(p.grad).all().item(),"Nonfinite gradient")
            opt.step()
            totals+=k*np.array([float(loss.detach()),*[float(x.detach()) for x in parts],*a.detach().cpu().tolist(),*pgm.norms.cpu().tolist()])
            n+=k
            yy+=y[valid].cpu().tolist()
            pp+=r["css_outputs"][3][valid].detach().argmax(-1).cpu().tolist()
        require(n==5810 and sorted(order)==sorted(ids),"Incomplete training epoch")
        require(arm=="A" or d.statehash(m.divider)==dh,"Frozen divider changed")
        cm=np.bincount(np.array(yy)*6+np.array(pp),minlength=36).reshape(6,6)
        den=cm.sum(0)+cm.sum(1)
        f=np.divide(2*np.diag(cm),den,out=np.zeros(6),where=den>0)
        row={"epoch":ep,"steps":len(loader),"n":n,"W_F1":float((f*cm.sum(1)).sum()/n*100),"ACC":float(np.trace(cm)/n*100),"loss":float(totals[0]/n),"L1":float(totals[1]/n),"L2":float(totals[2]/n),"L3":float(totals[3]/n),"PGM_alpha_mean":(totals[4:7]/n).tolist(),"gradient_norms":(totals[7:]/n).tolist(),"dialogue_order_sha256":hashlib.sha256("\n".join(order).encode()).hexdigest(),"CUDA_RNG_before_epoch_sha256":rng}
        with (out/"epochs.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if ep%10==0:
            print(sd,arm,ep,row["W_F1"],flush=True)
    p=out/"epoch200.pt"
    require(not p.exists(),"Checkpoint already exists")
    torch.save({"model_state_dict":m.state_dict(),"epoch":200,"metadata":meta},p)
    dump(out/"LOCKED.json",{"sha256":sha(p),"state_sha256":d.statehash(m),"seconds":time.time()-start,"peak_memory_allocated":torch.cuda.max_memory_allocated(),"epochs_sha256":sha(out/"epochs.jsonl"),"metadata_sha256":sha(out/"RUN_METADATA.json")})
    print("TRAIN_LOCKED",sd,arm,flush=True)

def locked():
    frozen()
    locks={}
    for sd in SEEDS:
        meta={}; curves={}
        for arm in ARMS:
            d=OUT/"full"/str(sd)/arm
            l=read(d/"LOCKED.json")
            require(sha(d/"epoch200.pt")==l["sha256"] and sha(d/"epochs.jsonl")==l["epochs_sha256"] and sha(d/"RUN_METADATA.json")==l["metadata_sha256"],"Checkpoint or provenance changed")
            meta[arm]=read(d/"RUN_METADATA.json")
            require(meta[arm]["seed"]==sd and meta[arm]["arm"]==arm and meta[arm]["test_used"] is False and meta[arm]["protocol_sha256"]==sha(OUT/"PROTOCOL.json"),"Training identity mismatch")
            curves[arm]=[json.loads(x) for x in (d/"epochs.jsonl").read_text().splitlines()]
            require([r["epoch"] for r in curves[arm]]==list(range(1,201)) and all(r["steps"]==4 and r["n"]==5810 for r in curves[arm]),"Incomplete training")
            locks[f"{sd}/{arm}"]=l
        require(meta["A"]["initial_css_state_sha256"]==meta["B"]["initial_css_state_sha256"] and meta["A"]["train_dialogue_ids"]==meta["B"]["train_dialogue_ids"] and meta["A"]["train_class_counts"]==meta["B"]["train_class_counts"],"Unmatched A/B initialization or fold")
        for a,b in zip(curves["A"],curves["B"]):
            require(a["dialogue_order_sha256"]==b["dialogue_order_sha256"] and a["CUDA_RNG_before_epoch_sha256"]==b["CUDA_RNG_before_epoch_sha256"],"A/B sampler or dropout RNG mismatch")
    return locks

def keyrows(rows):
    k={(r["dialogue"],r["t"]):r for r in rows}
    require(len(k)==len(rows),"Duplicate predictions")
    return k

def ensemble(a,b):
    import numpy as np
    x,y=keyrows(a),keyrows(b)
    require(set(x)==set(y),"Unaligned prediction keys")
    output=[]
    for k,r in x.items():
        s=y[k]
        require(all(r[field]==s[field] for field in ("label","stable","changed","changed_after_other","first","prev_label")),"Unaligned prediction metadata")
        p=(np.logaddexp(r["fusion_logp"],s["fusion_logp"])-np.log(2)).tolist()
        output.append(dict(r,fusion_logp=p,corrected_logp=p))
    return output

def metrics(rows):
    import numpy as np
    result={}
    for name in ("overall","stable","changed","changed_after_other"):
        rr=rows if name=="overall" else [r for r in rows if r[name]]
        require(len(rr)>0,"Empty evaluation subgroup")
        y=np.array([r["label"] for r in rr],dtype=int)
        z=np.array([r["fusion_logp"] for r in rr])
        require(z.shape==(len(y),6) and np.isfinite(z).all() and np.allclose(np.exp(z).sum(-1),1,atol=1e-5),"Invalid log probabilities")
        p=z.argmax(-1)
        cm=np.bincount(y*6+p,minlength=36).reshape(6,6)
        den=cm.sum(0)+cm.sum(1)
        f=np.divide(2*np.diag(cm),den,out=np.zeros(6),where=den>0)
        result[name]={"n":len(y),"W_F1":float((f*cm.sum(1)).sum()/len(y)*100),"ACC":float((p==y).mean()*100),"Macro_F1":float(f.mean()*100),"NLL":float(-z[np.arange(len(y)),y].mean()),"confusion":cm.tolist()}
    return result

def self_test():
    import numpy as np
    r={"dialogue":"d","t":0,"label":1,"stable":True,"changed":False,"changed_after_other":False,"first":False,"prev_label":1,"fusion_logp":np.log([.1,.5,.1,.1,.1,.1]).tolist()}
    s=dict(r,fusion_logp=np.log([.2,.2,.2,.2,.1,.1]).tolist())
    p=np.exp(ensemble([r],[s])[0]["fusion_logp"])
    require(np.allclose(p,[.15,.35,.15,.15,.1,.1]),"Probability ensemble test failed")
    require(np.allclose(np.exp(ensemble([r],[r])[0]["fusion_logp"]),np.exp(r["fusion_logp"])),"Identity test failed")
    print("ENSEMBLE MATH PASSED")

def evaluate():
    torch=runtime()
    locks=locked()
    require(torch.cuda.is_available(),"CUDA required")
    self_test()
    import numpy as np
    from torch.utils.data import DataLoader
    from data_original import IEMOCAPDataset
    from dnr_css import DnRCSS
    import train_dnr as d
    # Marker is created before the first test dataset construction.
    marker=OUT/"TEST_STARTED.json"
    require(not marker.exists(),"Test already started; do not rerun or tune")
    dump(marker,{"locks":locks,"protocol_sha256":sha(OUT/"PROTOCOL.json"),"prior_test_exposure_acknowledged":True})
    ds=IEMOCAPDataset(train=False)
    require(len(ds.keys)==31 and len(set(ds.keys))==31 and all(str(v)[:5]=="Ses05" for v in ds.keys),"Official test split mismatch")
    require(sum(len(ds.videoLabels[v]) for v in ds.keys)==1623,"Official test utterance count mismatch")
    loader=DataLoader(ds,batch_size=32,shuffle=False,collate_fn=ds.collate_fn,num_workers=0,generator=torch.Generator().manual_seed(987654))
    rows={}
    for sd in SEEDS:
        for arm in ARMS:
            folder=OUT/"full"/str(sd)/arm
            d.seed(sd)
            m=DnRCSS(arm,sd).cuda()
            cp=torch.load(folder/"epoch200.pt",map_location="cpu",weights_only=False)
            require(cp["epoch"]==200 and cp["metadata"]==read(folder/"RUN_METADATA.json"),"Restore metadata mismatch")
            m.load_state_dict(cp["model_state_dict"],strict=True)
            del cp
            require(d.statehash(m)==locks[f"{sd}/{arm}"]["state_sha256"],"Restore state mismatch")
            r=d.evaluate(m,loader)
            require(len(r)==1623,"Incomplete test predictions")
            rows[sd,arm]=r
            dump(folder/"TEST_predictions.json",r)
            del m
            torch.cuda.empty_cache()
    ctrl=ensemble(rows[SEEDS[0],"A"],rows[SEEDS[1],"A"])
    dump(OUT/"TEST_ensemble_AA.json",ctrl)
    pair=[]
    for sd in SEEDS:
        e=ensemble(rows[sd,"A"],rows[sd,"B"])
        dump(OUT/f"TEST_ensemble_AB_{sd}.json",e)
        pair.append({"seed":sd,"A":metrics(rows[sd,"A"]),"B":metrics(rows[sd,"B"]),"AB":metrics(e)})
    mean={arm:{g:{k:float(np.mean([p[arm][g][k] for p in pair])) for k in ("W_F1","ACC","Macro_F1","NLL")} for g in ("overall","stable","changed","changed_after_other")} for arm in ("A","B","AB")}
    aa=metrics(ctrl)
    delta=[p["AB"]["overall"]["W_F1"]-p["A"]["overall"]["W_F1"] for p in pair]
    result={"protocol":CONFIG,"per_seed":pair,"means":mean,"AA":aa,"AB_minus_A_pp":delta,"mean_AB_minus_A_pp":float(np.mean(delta)),"mean_AB_minus_AA_pp":mean["AB"]["overall"]["W_F1"]-aa["overall"]["W_F1"],"note":"AA is one two-seed ensemble; AB is mean of two matched-seed ensembles. These are dependent estimates on one previously exposed test session. No statistical independence or novelty claim."}
    dump(OUT/"RESULTS.json",result)
    dump(OUT/"TEST_COMPLETED.json",{"results_sha256":sha(OUT/"RESULTS.json"),"test_started_sha256":sha(marker)})
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("self-test")
    sub.add_parser("preflight")
    sub.add_parser("lock-check")
    r=sub.add_parser("train")
    r.add_argument("seed",type=int,choices=SEEDS)
    r.add_argument("arm",choices=ARMS)
    e=sub.add_parser("evaluate")
    e.add_argument("--acknowledge-prior-test-exposure",action="store_true",required=True)
    args=p.parse_args()
    if args.cmd=="self-test":
        self_test()
    elif args.cmd=="preflight":
        preflight()
    elif args.cmd=="train":
        run(args.seed,args.arm)
    elif args.cmd=="lock-check":
        runtime()
        print(json.dumps(locked(),indent=2))
    else:
        evaluate()

if __name__=="__main__":
    main()
