"""Extract frozen WavLM Base+ utterance features, aligned to CSS IDs.

Only official train IDs are extracted by default. Test extraction requires a
frozen full-training manifest and uses identical model/config/revision.
No IEMOCAP fine-tuned encoder or label-conditioned feature computation.
"""
import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np

MODEL_ID="microsoft/wavlm-base-plus"
# Verified official revision and processor configuration:
# https://huggingface.co/microsoft/wavlm-base-plus/blob/4c66d4806a428f2e922ccfa1a962776e232d487b/preprocessor_config.json
PINNED_REVISION="4c66d4806a428f2e922ccfa1a962776e232d487b"
OFFICIAL_PROCESSOR={
    "do_normalize":False,"feature_extractor_type":"Wav2Vec2FeatureExtractor",
    "feature_size":1,"padding_side":"right","padding_value":0.0,
    "return_attention_mask":True,"sampling_rate":16000,
}
DIM=1536
ROOT=Path("results/css_wavlm_audio")
CSS=Path("data/iemocap_multimodal_features.pkl")
EMART=Path("/code/EMART")
LABELS=("hap","sad","neu","ang","exc","fru")


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path,data):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False)
        f.write("\n")


def css_test_audio_rows(css_ids,audio_root):
    """Resolve the exact CSS utterance IDs in official IEMOCAP wav layout.

    EMART can have a different test subset or annotations. Neither its
    membership nor its labels define the CSS benchmark. Fail on missing WAVs;
    never substitute, discard or relabel a CSS utterance.
    """
    rows=[]
    for uid in sorted(css_ids):
        parts=uid.rsplit("_",1)
        if (len(parts)!=2 or not uid.startswith("Ses05") or
                not parts[1] or Path(uid).name!=uid or "\\" in uid):
            raise ValueError(f"invalid CSS test utterance ID: {uid}")
        dialogue=parts[0]
        path=(audio_root/"Session5"/"sentences"/"wav"/dialogue/f"{uid}.wav").resolve()
        if not path.is_file() or path.stem!=uid or path.suffix.lower()!=".wav":
            raise FileNotFoundError(f"missing exact CSS test audio: {uid}: {path}")
        rows.append((uid,path))
    if len({p for _,p in rows})!=len(rows):
        raise ValueError("duplicate resolved test audio paths")
    return rows


def aligned_rows(css_path,emart_root,partition,iemocap_root=None):
    with css_path.open("rb") as f:
        data=pickle.load(f,encoding="latin1")
    if len(data)!=12:
        raise ValueError("unexpected CSS feature pickle")
    ids,_,labels,*_=data
    keys=list(data[10 if partition=="train" else 11])
    expected=(120,5810) if partition=="train" else (31,1623)
    if len(keys)!=expected[0] or len(set(keys))!=len(keys):
        raise ValueError("CSS dialogue coverage mismatch")
    sessions={"Ses01","Ses02","Ses03","Ses04"} if partition=="train" else {"Ses05"}
    css={}
    for k in sorted(keys):
        if str(k)[:5] not in sessions or len(ids[k])!=len(labels[k]):
            raise ValueError("CSS partition or turn alignment mismatch")
        for uid,y in zip(ids[k],labels[k]):
            uid=str(uid)
            if uid in css or not uid.startswith(str(k)+"_") or not 0<=int(y)<6:
                raise ValueError(f"invalid CSS ID or label: {uid}")
            css[uid]=LABELS[int(y)]
    if len(css)!=expected[1]:
        raise ValueError("CSS turn count mismatch")
    if partition=="test":
        audio_root=iemocap_root if iemocap_root is not None else emart_root/"dataset"/"IEMOCAP_full_release"
        rows=css_test_audio_rows(css,audio_root)
        print(f"TEST: {len(rows)} exact CSS IDs resolved from {audio_root.resolve()}; "
              "CSS labels and test membership unchanged; EMART test labels not used.",flush=True)
        return rows
    split=read_json(emart_root/"train_split/train_split_iemocap/iemocap6_fold1.json")
    rows={}
    for name in ("train","dev"):
        for row in split[name]:
            uid=str(row[0])
            path=(emart_root/"inference"/row[3]).resolve()
            if uid in rows or uid not in css or row[-1]!=css[uid]:
                raise ValueError(f"EMART/CSS ID or label mismatch: {uid}")
            if not path.is_file() or path.suffix.lower()!=".wav" or path.stem!=uid:
                raise ValueError(f"missing or mismatched audio: {path}")
            rows[uid]=path
    if set(rows)!=set(css):
        raise ValueError(f"ID coverage mismatch; missing {len(set(css)-set(rows))}")
    return sorted(rows.items())


def load_wave(path):
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    sr,x=wavfile.read(path)
    if sr<=0 or x.ndim not in (1,2) or not x.size:
        raise ValueError(f"invalid waveform: {path}")
    if np.issubdtype(x.dtype,np.signedinteger):
        x=x.astype(np.float32)/float(2**(8*x.dtype.itemsize-1))
    elif x.dtype==np.uint8:
        x=(x.astype(np.float32)-128.)/128.
    elif np.issubdtype(x.dtype,np.floating):
        x=x.astype(np.float32)
    else:
        raise ValueError(f"unsupported PCM type: {x.dtype}")
    if x.ndim==2:
        x=x.mean(axis=1)
    if sr!=16000:
        g=math.gcd(int(sr),16000)
        x=resample_poly(x,16000//g,int(sr)//g).astype(np.float32)
    if len(x)<400 or not np.isfinite(x).all():
        raise ValueError(f"short/nonfinite waveform: {path}")
    return x


def processor_config(snapshot):
    """Use exact official settings for the verified revision even if cache is partial.

    If a processor file exists at the pinned revision, validate its contents.
    Other revisions must supply their own actual configuration; no guessed fallback.
    Hash canonical JSON rather than source whitespace so TRAIN/TEST agree.
    """
    path=snapshot/"preprocessor_config.json"
    if snapshot.name==PINNED_REVISION:
        cfg=dict(OFFICIAL_PROCESSOR)
        if path.is_file() and read_json(path)!=cfg:
            raise ValueError("cached processor differs from verified official revision")
    else:
        if not path.is_file():
            raise FileNotFoundError(f"processor config required for revision {snapshot.name}: {path}")
        cfg=read_json(path)
    digest=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return cfg,digest


def encoder(revision,device):
    import torch
    import transformers
    from huggingface_hub import hf_hub_download,snapshot_download
    from transformers import Wav2Vec2FeatureExtractor,WavLMModel
    # Try exact cached files first, then download any missing required file
    # individually. A partial snapshot is not evidence of complete weights.
    if revision==PINNED_REVISION:
        def required_file(name):
            try:
                return Path(hf_hub_download(repo_id=MODEL_ID,filename=name,
                            revision=revision,local_files_only=True))
            except Exception:
                return Path(hf_hub_download(repo_id=MODEL_ID,filename=name,
                            revision=revision))
        config=required_file("config.json")
        weights=required_file("pytorch_model.bin")
        snap=config.parent
        if weights.parent!=snap or snap.name!=revision:
            raise RuntimeError("model files do not belong to the same pinned snapshot")
    else:
        snap=Path(snapshot_download(repo_id=MODEL_ID,revision=revision,
                    allow_patterns=["config.json","preprocessor_config.json","pytorch_model.bin"]))
        for name in ("config.json","pytorch_model.bin","preprocessor_config.json"):
            if name=="preprocessor_config.json" and snap.name==PINNED_REVISION:
                continue
            if not (snap/name).is_file():
                hf_hub_download(repo_id=MODEL_ID,filename=name,revision=snap.name)
    for name in ("config.json","pytorch_model.bin"):
        if not (snap/name).is_file():
            raise FileNotFoundError(f"incomplete WavLM snapshot: {snap/name}")
    cfg,digest=processor_config(snap)
    extractor=Wav2Vec2FeatureExtractor(**{
        k:v for k,v in cfg.items() if k!="feature_extractor_type"
    })
    print(f"WavLM snapshot={snap.name}; processor config verified; "
          f"cached config file={(snap/'preprocessor_config.json').is_file()}",flush=True)
    model=WavLMModel.from_pretrained(str(snap),local_files_only=True).to(device).eval()
    if model.config.hidden_size!=768:
        raise ValueError("unexpected hidden size")
    model.requires_grad_(False)
    meta={"model_id":MODEL_ID,"revision":snap.name,"weights_sha256":sha256(snap/"pytorch_model.bin"),
          "config_sha256":sha256(snap/"config.json"),
          "processor_sha256":digest,"processor_hash_format":"canonical_json",
          "torch":str(torch.__version__),"transformers":transformers.__version__,
          "sample_rate":16000,"pool":"last_hidden_mean_std_population","dim":DIM}
    return model,extractor,meta

def extract(args,partition):
    import torch
    rows=aligned_rows(args.css,args.emart,partition,args.iemocap_root)
    root=args.output_dir
    target=root/f"{partition}.npz"
    metadata=root/f"{partition}_manifest.json"
    if not args.smoke and (target.exists() or metadata.exists()):
        raise FileExistsError(f"Refusing overwrite: {target}")
    revision=args.revision
    if partition=="test":
        train=read_json(root/"train_manifest.json")
        full=read_json(args.full_manifest)
        if (full["official_test_scored"] is not False or
                full["primary"] not in ("audio_replace","audio_fusion") or
                full["train_cache_sha256"]!=train["cache_sha256"] or
                sha256(root/"train.npz")!=train["cache_sha256"]):
            raise ValueError("freeze full TRAIN before extracting official TEST")
        for arm, row in full["checkpoints"].items():
            if sha256(args.full_manifest.parent/arm/"selected.pt")!=row["sha256"]:
                raise ValueError("frozen checkpoint hash mismatch")
        revision=train["encoder"]["revision"]
    device=torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    model,processor,meta=encoder(revision,device)
    if partition=="test" and meta!=train["encoder"]:
        raise ValueError("TEST encoder differs from TRAIN extraction")
    if args.smoke:
        rows=rows[:3]
    features=[]
    with torch.inference_mode():
        for i,(uid,path) in enumerate(rows,1):
            x=load_wave(path)
            inputs=processor(x,sampling_rate=16000,return_tensors="pt")
            h=model(inputs.input_values.to(device)).last_hidden_state[0].float()
            f=torch.cat((h.mean(0),h.std(0,unbiased=False))).cpu().numpy()
            if f.shape!=(DIM,) or not np.isfinite(f).all():
                raise RuntimeError(f"invalid feature: {uid}")
            features.append(f)
            if i%100==0 or i==len(rows):
                print(f"{partition} WavLM {i}/{len(rows)} {uid}",flush=True)
    matrix=np.stack(features).astype(np.float32)
    if args.smoke:
        print("SMOKE PASS",matrix.shape,meta)
        return
    root.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as f:
        np.savez(f,ids=np.asarray([uid for uid,_ in rows]),features=matrix)
    write_json(metadata,{"partition":partition,"utterances":len(rows),"encoder":meta,
                         "css_sha256":sha256(args.css),"cache_sha256":sha256(target),
                         "audio_source":"css_exact_utterance_id_official_wav" if partition=="test"
                         else "css_emart_train_id_label_match"})
    print("Saved:",target, matrix.shape)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--preflight",action="store_true")
    m.add_argument("--smoke",action="store_true")
    m.add_argument("--extract-train",action="store_true")
    m.add_argument("--extract-test",action="store_true")
    p.add_argument("--css",type=Path,default=CSS)
    p.add_argument("--emart",type=Path,default=EMART)
    p.add_argument("--iemocap-root",type=Path,default=None,
                   help="Official WAV root for CSS TEST (default: EMART/dataset/IEMOCAP_full_release)")
    p.add_argument("--output-dir",type=Path,default=ROOT)
    p.add_argument("--revision",default=PINNED_REVISION)
    p.add_argument("--no-cuda",action="store_true")
    p.add_argument("--full-manifest",type=Path,default=ROOT/"seed61078/full/manifest.json")
    args=p.parse_args()
    if args.preflight:
        rows=aligned_rows(args.css,args.emart,"train")
        print(f"TRAIN aligned IDs/labels/audio: {len(rows)}; example: {rows[0]}")
        print("No encoder loaded; no official TEST extraction.")
    else:
        extract(args,"test" if args.extract_test else "train")


if __name__=="__main__":
    main()
