"""Fixed-fold multi-teacher distillation. Run from the existing /code/CSS checkout.
Requires the reviewed DnR/SUEC server artifacts; never loads a TEST dataloader.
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
OUT = ROOT / "results/css_multiteacher_kd_v1"
SEEDS = (61078, 2026)
SESSIONS = ("Ses02", "Ses04")
T = 2.0
LAMBDA = 0.5
SOURCES = {
    "css_original.py": "d5b924cda66f8e67d9febb942ba238d63152bca3ee0ad5ddb5105f64d8875096",
    "data_original.py": "f101d040f791e25ec480f8380aa6f9c138acf7215d037322e5eb3fd575daeedf",
    "dnr_css.py": "0bbbd6574973b85c680a1e8223b2c6fae9a89786eae8530c6cebcc24697a772f",
    "vendor/divide_decomp.py": "f348b4102235f958c40be4c64f44bee1f6ce3be020d1b3172c4222f619691ca5",
    "vendor/info_nce.py": "b71675af005649dd72a4feb64622f461d0c6541229c470b051e31be8d32a3630",
    "train_dnr.py": "d6d6b6d60840c5aa3332ae41851b219601eec66586b89418911942328c31a1bc",
}
HASHES = {
    ("Ses02",61078,"A"): "2df39c4dd4452ae1a40f918de05cec0648368464953a5eed1c6e745df45df3b6",
    ("Ses02",61078,"B"): "6b0b372fc0e07871e3245d8f5a0076bb66325a6e06749508e6debf7edb793b93",
    ("Ses02",2026,"A"): "16c77e75c77a6e81cd6e910302ec3038fa72afe8bf8c4468e9e49b03da4182ba",
    ("Ses02",2026,"B"): "a004486c2aac778c10d99ca1a02f333d9f64e028fa589507a0d96d2ae24ceca7",
    ("Ses04",61078,"A"): "9ea07d0f19979dda3e9f42f3f2a8eedd96aae008ac752f936bdbb4756c5d2cce",
    ("Ses04",61078,"B"): "8a951a4cb58434e1db235baf27676ee019bd5d74306ee33a13416604ecc33df9",
    ("Ses04",2026,"A"): "0b4d88d854ccc9fb25ff69b96025d977790e69d04ef7dddd3b6ea6dc8b45e680",
    ("Ses04",2026,"B"): "08eb9773d4a07e324f67698262aa1dee039f78cdc74e2dd395823d2bf7b68f32",
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)

def teacher_dir(session, seed, arm):
    return ROOT / ("results/suec_v1_stage1" if arm == "A" else "results/dnr_css_v1") / session / str(seed) / ("Baseline" if arm == "A" else "B")

def verify_teacher(session, seed, arm, ids=None):
    d = teacher_dir(session, seed, arm)
    c = [x for x in read(d / "CHECKPOINTS.json") if x["epoch"] == 200]
    require(len(c) == 1, "Expected exactly one terminal checkpoint: " + str(d))
    p = d / "epoch200.pt"
    expected = HASHES[session, seed, arm]
    require(c[0]["sha256"] == expected and sha(p) == expected, "Checkpoint digest mismatch: " + str(p))
    meta = read(d / "RUN_METADATA.json")
    require(meta["session"] == session and meta["seed"] == seed and meta["arm"] == ("Baseline" if arm == "A" else "B"), "Teacher identity mismatch")
    if ids is not None:
        require(meta["train_dialogue_ids"] == ids, "Teacher fold/order mismatch")
    return p, meta

def import_runtime():
    require(sha(ROOT / "data/iemocap_multimodal_features.pkl") == "368c20fa87ea49fe9f068a5755085538e4d5d44ef4f1431794975c7ddbcbcbe2", "IEMOCAP data digest mismatch")
    for path, expected in SOURCES.items():
        require(sha(DNR / path) == expected, "Reviewed dependency mismatch: " + str(DNR / path))
    sys.path.insert(0, str(DNR))
    os.chdir(ROOT)

def kd_loss(student_logp, target, mask):
    import torch.nn.functional as F
    valid = mask.bool()
    # A log-softmax divided by T and renormalized equals logits/T softmax.
    logp = F.log_softmax(student_logp[valid] / T, dim=-1)
    return T*T*F.kl_div(logp, target[valid], reduction="batchmean")

def self_test():
    import torch
    import torch.nn.functional as F
    x = torch.tensor([[[1.,2.,3.],[5.,2.,1.]]], requires_grad=True)
    mask = torch.tensor([[1.,0.]])
    q = F.softmax(x.detach()/T, -1)
    require(abs(float(kd_loss(x.log_softmax(-1), q, mask))) < 1e-5, "identical distributions")
    q = q.flip(-1)
    loss = kd_loss(x.log_softmax(-1), q, mask)
    loss.backward()
    require(float(loss) > 0 and float(x.grad[0,0].norm()) > 0 and torch.count_nonzero(x.grad[0,1]).item() == 0, "KD gradient/mask")
    print("CPU KD arithmetic/mask test passed")

def cache_teacher(session, sd, arm, ds, idx):
    import torch
    from torch.utils.data import DataLoader, Subset
    from train_dnr import batch_data, statehash
    from dnr_css import DnRCSS
    ids = [str(ds.keys[i]) for i in idx]
    p, meta = verify_teacher(session, sd, arm, ids)
    cp = torch.load(p, map_location="cpu", weights_only=False)
    require(cp["epoch"] == 200 and cp["metadata"]["train_dialogue_ids"] == ids, "Checkpoint metadata mismatch")
    model = DnRCSS(arm, sd).cuda()
    model.load_state_dict(cp["model_state_dict"], strict=True)
    del cp
    model.eval().requires_grad_(False)
    before = statehash(model)
    loader = DataLoader(Subset(ds,idx), batch_size=32, shuffle=False, collate_fn=ds.collate_fn, num_workers=0, generator=torch.Generator().manual_seed(sd+6000))
    result = {}
    with torch.no_grad():
        for data in loader:
            args,y,mask = batch_data(data)
            q = (model(*args)["css_outputs"][3]/T).softmax(-1)
            for b, vid in enumerate(data[-1]):
                vid = str(vid)
                require(vid in ids and vid not in result, "Unexpected teacher dialogue")
                result[vid] = q[b,mask[b].bool()].detach().cpu()
    require(set(result) == set(ids) and statehash(model) == before, "Teacher cache/freeze failure")
    for vid,q in result.items():
        require(q.shape == (len(ds.videoLabels[vid]),6) and torch.isfinite(q).all().item() and torch.allclose(q.sum(-1),torch.ones(len(q)),atol=1e-5), "Invalid soft label")
    del model
    torch.cuda.empty_cache()
    return result

def train(session, sd, arm, ds, idx, targets, output):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from train_dnr import seed, batch_data, statehash
    from dnr_css import DnRCSS, shared_params, DnRPGM
    from css_original import MaskedNLLLoss, MaskedKLDivLoss

    class KD(DnRPGM):
        def _compute_task_losses(self, result, labels, mask):
            parts = super()._compute_task_losses(result, labels, mask)
            self.kd = kd_loss(result["css_outputs"][3], result["teacher"], mask)
            parts[0] = parts[0] + LAMBDA*self.kd
            return parts

    output.mkdir(parents=True, exist_ok=False)
    base = teacher_dir(session, sd, "A")
    meta0 = read(base/"RUN_METADATA.json")
    ids = [str(ds.keys[i]) for i in idx]
    require(set(targets)==set(ids), "Target fold mismatch")
    curves = [json.loads(x) for x in (base/"epochs.jsonl").read_text().splitlines()]
    require(len(curves)==200, "Missing baseline curve")
    seed(sd)
    model = DnRCSS("A",sd).cuda()
    initial = statehash(model.common_state())
    require(initial == meta0["initial_css_state_sha256"], "Initial CSS mismatch")
    counts = np.bincount(np.concatenate([np.asarray(ds.videoLabels[ds.keys[i]]) for i in idx]),minlength=6)
    require(counts.tolist()==meta0["train_class_counts"], "Class count mismatch")
    weights = torch.tensor(counts.sum()/counts,dtype=torch.float32,device="cuda")
    gen = torch.Generator().manual_seed(sd+1000)
    loader = DataLoader(Subset(ds,idx),batch_size=32,shuffle=True,collate_fn=ds.collate_fn,num_workers=0,generator=gen)
    opt = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    pgm = KD(MaskedNLLLoss(weights),MaskedKLDivLoss())
    shared = shared_params(model)
    require(sum(p.numel() for p in model.parameters())==50452563, "Student parameter count mismatch")
    meta = {"session":session,"seed":sd,"arm":arm,"train_dialogue_ids":ids,"temperature":T,"lambda":LAMBDA,"epochs":200,"initial_css_state_sha256":initial,"train_class_counts":counts.tolist(), "source_sha256":sha(Path(__file__))}
    # Explicit list because self-control uses two different seeds of the same model.
    meta["teachers"] = [{"seed":sd,"arm":"A","sha256":HASHES[session,sd,"A"]},{"seed":sd if arm=="multi" else next(s for s in SEEDS if s!=sd),"arm":"B" if arm=="multi" else "A","sha256":HASHES[session,sd,"B"] if arm=="multi" else HASHES[session,next(s for s in SEEDS if s!=sd),"A"]}]
    dump(output/"RUN_METADATA.json",meta)
    start=time.time()
    for ep in range(1,201):
        model.train()
        n=0
        totals=np.zeros(8)
        order=[]
        yy=[]
        pp=[]
        rng=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
        require(rng==curves[ep-1]["CUDA_RNG_before_epoch_sha256"], "Baseline dropout RNG mismatch at epoch "+str(ep))
        for data in loader:
            args,y,mask=batch_data(data)
            valid=mask.bool()
            q=torch.zeros((*mask.shape,6),device=mask.device,dtype=torch.float32)
            for b,vid in enumerate(data[-1]):
                vid=str(vid)
                q[b,valid[b]]=targets[vid].to(q.device)
                order.append(vid)
            opt.zero_grad(set_to_none=True)
            r=model(*args)
            r["teacher"]=q
            loss,a,parts=pgm(r,y.flatten(),mask,shared)
            require(torch.isfinite(loss).item() and torch.isfinite(a).all().item(), "Nonfinite PGM")
            require(abs(float(a.sum())-1)<1e-5 and float(a.min())>=-1e-6, "Invalid PGM weights")
            if ep==1 and not yy:
                g=torch.autograd.grad(pgm.kd,model.css.all_output_layer.weight,retain_graph=True)[0]
                require(torch.isfinite(g).all().item() and float(g.norm())>0,"KD gradient does not reach classifier")
                dump(output/"QA.json",{"KD_classifier_gradient_norm":float(g.norm()),"teacher_targets_detached":not q.requires_grad,"initial_hash_matched":True,"first_epoch_rng_matched":True})
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    require(torch.isfinite(p.grad).all().item(), "Nonfinite gradient")
            opt.step()
            k=int(valid.sum())
            totals+=k*np.array([float(loss.detach()),*[float(p.detach()) for p in parts],float(pgm.kd.detach()),*a.detach().cpu().tolist()])
            n+=k
            yy.extend(y[valid].cpu().tolist())
            pp.extend(r["css_outputs"][3][valid].detach().argmax(-1).cpu().tolist())
        orderhash=hashlib.sha256("\n".join(order).encode()).hexdigest()
        require(orderhash==curves[ep-1]["dialogue_order_sha256"], "Baseline data order mismatch")
        cm=np.bincount(np.asarray(yy)*6+np.asarray(pp),minlength=36).reshape(6,6)
        den=cm.sum(0)+cm.sum(1)
        f=np.divide(2*np.diag(cm),den,out=np.zeros(6),where=den>0)
        row={"epoch":ep,"steps":len(loader),"train_n":n,"W_F1":float((f*cm.sum(1)).sum()/n*100),"ACC":float(np.trace(cm)/n*100),"loss":float(totals[0]/n),"L1":float(totals[1]/n),"L2":float(totals[2]/n),"L3":float(totals[3]/n),"KD":float(totals[4]/n),"PGM_alpha_mean":(totals[5:]/n).tolist(),"dialogue_order_sha256":orderhash,"CUDA_RNG_before_epoch_sha256":rng}
        with (output/"epochs.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if ep%10==0:
            print(session,sd,arm,row,flush=True)
    p=output/"epoch200.pt"
    torch.save({"model_state_dict":model.state_dict(),"epoch":200,"metadata":meta},p)
    dump(output/"LOCKED.json",{"sha256":sha(p),"state_sha256":statehash(model),"seconds":time.time()-start})
    del model,opt,pgm
    torch.cuda.empty_cache()

def evaluate_student(session,sd,arm,ds,vidx,output):
    import torch
    from torch.utils.data import DataLoader,Subset
    from train_dnr import evaluate,statehash
    from dnr_css import DnRCSS
    p=output/"epoch200.pt"
    lock=read(output/"LOCKED.json")
    require(sha(p)==lock["sha256"],"Student checkpoint mismatch")
    cp=torch.load(p,map_location="cpu",weights_only=False)
    m=DnRCSS("A",sd).cuda()
    m.load_state_dict(cp["model_state_dict"],strict=True)
    del cp
    require(statehash(m)==lock["state_sha256"],"Strict restore mismatch")
    loader=DataLoader(Subset(ds,vidx),batch_size=32,shuffle=False,collate_fn=ds.collate_fn,num_workers=0,generator=torch.Generator().manual_seed(sd+7000))
    rows=evaluate(m,loader)
    dump(output/"predictions.json",rows)
    del m
    torch.cuda.empty_cache()

def run(session,sd):
    import_runtime()
    import torch
    from train_dnr import dataset,seed
    torch.set_num_threads(2)
    require(torch.cuda.is_available(),"CUDA required")
    self_test()
    ds,idx,vidx=dataset(session)
    ids=[str(ds.keys[i]) for i in idx]
    require(len(ids)==90 and len(vidx)==30 and all(v[:5]!=session and v[:5] in ("Ses01","Ses02","Ses03","Ses04") for v in ids),"Invalid fold")
    other=next(s for s in SEEDS if s!=sd)
    root=OUT/session/str(sd)
    require(not root.exists(),"Output exists; preserve it, inspect failure before rerunning: "+str(root))
    # All teacher inferences precede student initialization. Only train dialogues.
    seed(sd)
    a=cache_teacher(session,sd,"A",ds,idx)
    a2=cache_teacher(session,other,"A",ds,idx)
    b=cache_teacher(session,sd,"B",ds,idx)
    for arm,second in (("self",a2),("multi",b)):
        train(session,sd,arm,ds,idx,{v:(a[v]+second[v])/2 for v in ids},root/arm)
    # No validation prediction until both student checkpoints for this pair are locked.
    for arm in ("self","multi"):
        evaluate_student(session,sd,arm,ds,vidx,root/arm)
    print("PAIR_COMPLETE",session,sd,flush=True)

def metrics(rows):
    import numpy as np
    result={}
    for name in ("overall","stable","changed","changed_after_other"):
        rr=rows if name=="overall" else [r for r in rows if r[name]]
        y=np.array([r["label"] for r in rr],dtype=int)
        z=np.array([r["fusion_logp"] for r in rr])
        pred=z.argmax(-1)
        cm=np.bincount(y*6+pred,minlength=36).reshape(6,6)
        den=cm.sum(0)+cm.sum(1)
        f=np.divide(2*np.diag(cm),den,out=np.zeros(6),where=den>0)
        result[name]={"n":len(y),"W_F1":float((f*cm.sum(1)).sum()/len(y)*100),"ACC":float((y==pred).mean()*100),"Macro_F1":float(f.mean()*100),"NLL":float(-z[np.arange(len(y)),y].mean())}
    return result

def report():
    import numpy as np
    pairs=[]
    for s in SESSIONS:
        for sd in SEEDS:
            d=OUT/s/str(sd)
            paths={"baseline":teacher_dir(s,sd,"A")/"predictions.json","divide":teacher_dir(s,sd,"B")/"predictions.json","self":d/"self/predictions.json","multi":d/"multi/predictions.json"}
            rows={a:read(p) for a,p in paths.items()}
            def keyed(rr):
                k={(r["dialogue"],r["t"]):r for r in rr}
                require(len(k)==len(rr),"Duplicate utterance")
                return k
            keys=keyed(rows["baseline"])
            for a,rr in rows.items():
                k=keyed(rr)
                require(set(k)==set(keys) and all(k[x]["label"]==keys[x]["label"] for x in keys),"Prediction alignment mismatch")
            # Historical equal-weight probability ensemble; no weight fitting.
            b=keyed(rows["divide"])
            rows["ensemble"]=[dict(r,fusion_logp=(np.logaddexp(r["fusion_logp"],b[x]["fusion_logp"])-np.log(2)).tolist()) for x,r in keys.items()]
            pairs.append({"session":s,"seed":sd,"metrics":{a:metrics(rr) for a,rr in rows.items()}})
    arms=list(pairs[0]["metrics"])
    means={a:{g:{k:float(np.mean([p["metrics"][a][g][k] for p in pairs])) for k in ("W_F1","ACC","Macro_F1","NLL")} for g in ("overall","stable","changed","changed_after_other")} for a in arms}
    ds=[p["metrics"]["multi"]["overall"]["W_F1"]-p["metrics"]["baseline"]["overall"]["W_F1"] for p in pairs]
    ctrl=[p["metrics"]["multi"]["overall"]["W_F1"]-p["metrics"]["self"]["overall"]["W_F1"] for p in pairs]
    go=np.mean(ds)>=.5 and sum(x>0 for x in ds)>=3 and np.mean(ctrl)>0 and means["multi"]["changed"]["W_F1"]>=means["baseline"]["changed"]["W_F1"]-.5 and means["multi"]["overall"]["NLL"]<=means["baseline"]["overall"]["NLL"]+.05
    result={"protocol":"TRAIN-only exploratory fixed epoch200; no official TEST inference","pairs":pairs,"means":means,"multi_minus_baseline":ds,"multi_minus_self":ctrl,"decision":"GO_FURTHER_REVIEW" if go else "NO_GO_STOP","note":"Exploratory gate, not independent test or statistical significance."}
    dump(OUT/"RESULTS.json",result)
    print(json.dumps(result,indent=2,allow_nan=False))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("self-test")
    sub.add_parser("preflight")
    sub.add_parser("report")
    r=sub.add_parser("run")
    r.add_argument("session",choices=SESSIONS)
    r.add_argument("seed",type=int,choices=SEEDS)
    args=p.parse_args()
    if args.cmd=="self-test":
        self_test()
    elif args.cmd=="preflight":
        import_runtime()
        self_test()
        for s in SESSIONS:
            for sd in SEEDS:
                for arm in ("A","B"):
                    verify_teacher(s,sd,arm)
        print("PREFLIGHT PASSED: eight frozen teacher checkpoints and reviewed sources")
    elif args.cmd=="run":
        run(args.session,args.seed)
    else:
        report()

if __name__=="__main__":
    main()
