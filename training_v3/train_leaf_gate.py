"""Train a separate binary plant-leaf / non-leaf gate from annotated distinct groups.
CSV: image, group, split, label (0=non-leaf, 1=leaf). Include real unrelated objects,
non-green damaged leaves, backgrounds and field scenes; hold out distinct groups.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import numpy as np,tensorflow as tf
    from backend.preprocessing import read_image,preprocess
    from backend.prediction import sha256_file
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--epochs",type=int,default=15);a=p.parse_args()
    rows=list(csv.DictReader(a.manifest.open()));parts={s:[r for r in rows if r["split"]==s] for s in ["train","validation","test"]}
    groups={s:{r["group"] for r in v} for s,v in parts.items()};hashes={s:{hashlib.sha256((a.manifest.parent/r["image"]).read_bytes()).hexdigest() for r in v} for s,v in parts.items()}
    if any(groups[x]&groups[y] or hashes[x]&hashes[y] for x,y in [("train","test"),("train","validation"),("test","validation")]):raise ValueError("Leakage")
    def data(s):
        rows=parts[s];x=np.concatenate([preprocess(read_image((a.manifest.parent/r["image"]).read_bytes())) for r in rows]);y=np.array([int(r["label"]) for r in rows]);assert set(y)=={0,1};return x,y
    base=tf.keras.applications.MobileNetV2(weights="imagenet",include_top=False,input_shape=(224,224,3));base.trainable=False
    model=tf.keras.Model(base.input,tf.keras.layers.Dense(2,activation="softmax")(tf.keras.layers.GlobalAveragePooling2D()(base.output)))
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"]);tr,va,te=(data(s) for s in parts)
    model.fit(*tr,validation_data=va,epochs=a.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
    # Fixed 0.5 benchmark threshold; not a validated real-world rejection rate.
    loss,acc=model.evaluate(*te);path=ROOT/"models"/"leaf_gate.keras";model.save(path)
    (path.parent/"leaf_gate_manifest.json").write_text(json.dumps({"task":"leaf_gate","input_shape":[224,224,3],"output_dim":2,"sha256":sha256_file(path),"reject_below":.5,"test_accuracy":float(acc),"notice":"Group-separated supplied test dataset; unknown detection remains unvalidated"},indent=2))
if __name__=="__main__":main()
