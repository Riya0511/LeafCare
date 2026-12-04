"""Train separate sigmoid multilabel model from truly multilabel annotations.
Manifest JSON rows: image, group, split, labels (list of co-occurring conditions).
No interpretation of the baseline Softmax ranking as simultaneous infection.
"""
import argparse,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import numpy as np,tensorflow as tf
    from sklearn.metrics import classification_report
    from backend.preprocessing import read_image,preprocess
    from backend.prediction import sha256_file
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--epochs",type=int,default=20);a=p.parse_args()
    rows=json.loads(a.manifest.read_text());classes=sorted({label for r in rows if r["split"]=="train" for label in r["labels"]})
    parts={s:[r for r in rows if r["split"]==s] for s in ["train","validation","test"]}
    groups={s:{r["group"] for r in v} for s,v in parts.items()};hashes={s:{hashlib.sha256((a.manifest.parent/r["image"]).read_bytes()).hexdigest() for r in v} for s,v in parts.items()}
    if any(groups[x]&groups[y] or hashes[x]&hashes[y] for x,y in [("train","test"),("train","validation"),("test","validation")]):raise ValueError("Leakage")
    def data(s):
        r=parts[s];x=np.concatenate([preprocess(read_image((a.manifest.parent/t["image"]).read_bytes())) for t in r]);y=np.asarray([[int(k in t["labels"]) for k in classes] for t in r],np.float32);return x,y
    base=tf.keras.applications.MobileNetV2(weights="imagenet",include_top=False,input_shape=(224,224,3));base.trainable=False
    y=tf.keras.layers.GlobalAveragePooling2D()(base.output);model=tf.keras.Model(base.input,tf.keras.layers.Dense(len(classes),activation="sigmoid")(y))
    model.compile(optimizer="adam",loss="binary_crossentropy");tr,va,te=(data(s) for s in parts)
    model.fit(*tr,validation_data=va,epochs=a.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
    probs=model.predict(te[0]);pred=(probs>=.5).astype(int);r=classification_report(te[1],pred,target_names=classes,output_dict=True,zero_division=0)
    path=ROOT/"models"/"multilabel.keras";model.save(path);(path.parent/"multilabel_manifest.json").write_text(json.dumps({"task":"multilabel","classes":classes,"sha256":sha256_file(path),"input_shape":[224,224,3],"output_dim":len(classes),"test_report":r,"notice":"Threshold 0.5 is a benchmark, not a validated field diagnosis"},indent=2))
if __name__=="__main__":main()
