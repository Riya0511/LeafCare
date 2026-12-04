"""Fetch a reproducible, group-separated subset of original PlantVillage color photos.
The official train/test lists preserve grouped leaves. No generated or altered copies.
This pilot is intentionally not a full dataset or independent field test.
"""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse, json, random, hashlib, requests, os, sys, time
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from backend.disease_database import class_names
from backend.preprocessing import read_image
HF="https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main"
RAW="https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"
def request(url,attempts=3):
    for retry in range(attempts):
        try:
            r=requests.get(url,timeout=(12,35),headers={"User-Agent":"PhytoAIResearch/3.0"}); r.raise_for_status(); return r.content
        except Exception:
            if retry==attempts-1: raise
            time.sleep(1+retry)
def norm(path):
    return Path(path).stem.replace("_final_masked","").split("___")[-1].split("copy")[0].strip().lower()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); p.add_argument("--train-per-class",type=int,default=24); p.add_argument("--val-per-class",type=int,default=6); p.add_argument("--test-per-class",type=int,default=6); p.add_argument("--workers",type=int,default=24); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True); labels=class_names(); rng=random.Random(2026)
    rawmap=json.loads(request(RAW+"leaf_grouping/leaf-map.json"))
    source={s:[x.strip() for x in request(HF+"/splits/color_"+s+".txt").decode().splitlines() if x.strip()] for s in ["train","test"]}
    selected=[]; groups_used=set()
    for label in labels:
        for split,n,pool in [("test",a.test_per_class,source["test"]),("validation",a.val_per_class,source["train"]),("train",a.train_per_class,source["train"])]:
            candidates=[x for x in pool if Path(x).parent.name==label]
            rng.shuffle(candidates); count=0; spare=[]
            for path in candidates:
                match=[x for x in rawmap.get(norm(path),[]) if x.startswith(label+":::")]
                known=len(match)==1
                group=match[0] if known else label+":::fallback_"+norm(path)
                if group in groups_used: continue
                groups_used.add(group); selected.append({"source_path":path,"label":label,"group":group,"known_group":known,"split":split})
                count+=1
                if count>=n: break
            if count<n: print("Small group coverage:",label,split,count,flush=True)
            if count<(4 if split=="train" else 1): raise RuntimeError(f"Too few available groups: {label} {split}")
    print("Selected original photographs from group-aware splits:",len(selected),flush=True)
    def fetch(row):
        raw=request(RAW+quote(row["source_path"],safe="/"))
        read_image(raw); digest=hashlib.sha256(raw).hexdigest()
        filename=digest[:24]+Path(row["source_path"]).suffix.lower()
        target=a.out/row["split"]/row["label"]/filename
        target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw)
        return dict(row,path=str(target.relative_to(a.out)),sha256=digest,source_url=RAW+quote(row["source_path"],safe="/"))
    completed=[]; fails=[]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures={ex.submit(fetch,row):row for row in selected}
        for i,f in enumerate(as_completed(futures),1):
            try: completed.append(f.result())
            except Exception as e: fails.append({"row":futures[f],"error":str(e)})
            if i%100==0 or i==len(selected): print(f"{i}/{len(selected)} fetched; {len(fails)} errors",flush=True)
    # Discard duplicate bytes entirely if crossing partitions; never contaminate holdout.
    by_digest=defaultdict(list)
    for r in completed: by_digest[r["sha256"]].append(r)
    rows=[rr[0] for rr in by_digest.values() if len({r["split"] for r in rr})==1 and len({r["label"] for r in rr})==1]
    rows.sort(key=lambda r:(r["split"],r["label"],r["path"]))
    (a.out/"pilot_manifest.json").write_text(json.dumps({"source":"Original PlantVillage, CC BY-SA 3.0","selection":"Original official train/test lists; validation sampled from original train; recognized leaf groups kept intact; unmatched identifiers use filename fallback, possible same-leaf leakage; seed 2026","rows":rows,"failed":fails},indent=2))
    from collections import Counter
    print("SPLIT TOTALS",Counter(r["split"] for r in rows),flush=True)
    counts=Counter((r["label"],r["split"]) for r in rows)
    if any(counts[l,s]<3 for l in labels for s in ["train","validation","test"]): raise RuntimeError("Incomplete pilot class coverage")
if __name__=="__main__": main()
