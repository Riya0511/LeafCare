"""Evaluate user-provided INDEPENDENT expert-labelled field photos.
CSV image,label,group. Refuse duplicate inputs, known training hashes/groups.
Never supplies synthetic field metrics.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.prediction import load_engine,sha256_file
from backend.preprocessing import read_image,preprocess
def main():
    import numpy as np
    from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    model,labels,meta=load_engine(ROOT/"models")
    rows=list(csv.DictReader(a.manifest.open()));assert rows and all(r["group"] and r["label"] in labels for r in rows)
    pr=json.loads((ROOT/"evaluation/pilot_provenance.json").read_text());known=pr.get("rows",[]) if isinstance(pr,dict) else pr
    known_hash={r.get("sha256") for r in known};known_group={r.get("group") for r in known}
    hashes=set();truth=[];pred=[]
    for r in rows:
        raw=(a.manifest.parent/r["image"]).read_bytes();h=hashlib.sha256(raw).hexdigest()
        if h in hashes or h in known_hash or r["group"] in known_group:raise ValueError("Duplicate or previously used image/recognized group")
        hashes.add(h);scores=np.asarray(model(preprocess(read_image(raw)),training=False))[0]
        truth.append(labels.index(r["label"]));pred.append(int(scores.argmax()))
    payload={"scope":"User-supplied field manifest; study design and labels require independent verification","model_sha256":meta["model_sha256"],"manifest_sha256":sha256_file(a.manifest),"test_count":len(truth),"accuracy":float(accuracy_score(truth,pred)),"class_report":classification_report(truth,pred,labels=list(range(len(labels))),target_names=labels,zero_division=0,output_dict=True),"confusion_matrix":confusion_matrix(truth,pred,labels=list(range(len(labels)))).tolist(),"classes":labels}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(payload,indent=2));print(payload["scope"],payload["accuracy"])
if __name__=="__main__":main()
