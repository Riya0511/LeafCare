"""Import genuine reference images from an existing PlantVillage RGB dataset."""
import sys, argparse, shutil, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.disease_database import class_names
from backend.preprocessing import read_image

def import_samples(dataset,dest,test_rows=None):
    dest=Path(dest); dataset=Path(dataset)
    provenance={}
    labels=class_names()
    for idx,label in enumerate(labels):
        if test_rows is not None:
            candidates=[Path(row[0]) for row in test_rows if row[1]==idx]
        else:
            candidates=sorted((dataset/label).glob("*"))
        count=0
        for image in candidates:
            if image.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}: continue
            try: read_image(image.read_bytes())
            except ValueError: continue
            out=dest/label/f"reference_{count+1}{image.suffix.lower()}"
            out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(image,out)
            provenance[str(out.relative_to(dest))]={"original":str(image.relative_to(dataset)),"class":label,"source":"https://github.com/spMohanty/PlantVillage-Dataset","split":"test" if test_rows is not None else "reference"}
            count+=1
            if count>=2: break
    if provenance:
        (dest/"provenance.json").write_text(json.dumps(provenance,indent=2))
    print(f"Imported {len(provenance)} real images across {len({p['class'] for p in provenance.values()})} classes.")
    return provenance

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=Path)
    args=p.parse_args()
    if not args.dataset.is_dir(): p.error("Dataset directory does not exist.")
    import_samples(args.dataset,ROOT/"data"/"sample_images")
