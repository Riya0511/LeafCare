"""Download one original RGB reference from each official PlantVillage class.

Network required. Uses the official GitHub repository's public API and
records exact source URLs. Do not mistake these labelled references for
independently tested images.
"""
import concurrent.futures, json, sys, urllib.request, urllib.parse, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.disease_database import class_names
from backend.preprocessing import read_image
BASE="https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color"
DEST=ROOT/"data"/"sample_images"
def get(url):
    req=urllib.request.Request(url,headers={"User-Agent":"PHYTO-AI-reference-import","Accept":"application/vnd.github+json"})
    with urllib.request.urlopen(req,timeout=35) as r: return r.read()
def fetch(label):
    entries=json.loads(get(BASE+"/"+urllib.parse.quote(label,safe="")))
    items=sorted((x for x in entries if x.get("type")=="file" and Path(x["name"]).suffix.lower() in {".jpeg",".jpg",".png"}),key=lambda x:x["name"])
    if not items: raise ValueError("No specimen for "+label)
    entry=items[0]; raw=get(entry["download_url"]); read_image(raw)
    out=DEST/label/("reference_1"+Path(entry["name"]).suffix.lower())
    out.parent.mkdir(exist_ok=True,parents=True); out.write_bytes(raw)
    return str(out.relative_to(DEST)),{"class":label,"original":entry["path"],"source":entry["html_url"],"download_url":entry["download_url"],"split":"reference","credit":"PlantVillage / Hughes & Salathé; Mohanty et al."}
def main():
    provenance={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        tasks={pool.submit(fetch,label):label for label in class_names()}
        for task in concurrent.futures.as_completed(tasks):
            try:
                key,item=task.result(); provenance[key]=item; print("OK",item["class"],flush=True)
            except Exception as e: print("ERROR",tasks[task],e,flush=True)
    (DEST/"provenance.json").write_text(json.dumps(provenance,indent=2))
    print("Retrieved",len(provenance),"original reference photos.")
    if len(provenance)!=38: sys.exit(1)
if __name__=="__main__": main()
