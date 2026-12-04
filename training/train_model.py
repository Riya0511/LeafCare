"""Train a genuine 38-class MobileNetV2 classifier from PlantVillage RGB folders.

Usage: python training/train_model.py --dataset /path/to/raw/color --epochs 15
The dataset root must contain the 38 original class-named folders.
"""
import argparse, hashlib, json, sys, random
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.disease_database import class_names
from backend.prediction import sha256_file
from backend.preprocessing import read_image, resize_rgb

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True,type=Path)
    parser.add_argument("--epochs",type=int,default=15)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--leaf-map",type=Path,help="Official leaf_grouping/leaf-map.json; auto-detected for original repo.")
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<1: parser.error("epochs and batch size must be positive")
    import tensorflow as tf
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tf.keras.utils.set_random_seed(args.seed)
    labels=class_names()
    root=args.dataset.resolve()
    if not root.is_dir(): parser.error(f"Dataset directory not found: {root}")
    missing=[x for x in labels if not (root/x).is_dir()]
    if missing: parser.error("Missing original PlantVillage folders: "+", ".join(missing))
    # Group photographs of the same original leaf using official metadata.
    map_path=args.leaf_map or root.parent.parent/"leaf_grouping"/"leaf-map.json"
    leaf_map=json.loads(map_path.read_text()) if map_path.is_file() else {}
    if not leaf_map: print("WARNING: leaf-grouping metadata unavailable; potential same-leaf leakage.")
    def group_id(path,label):
        identifier=path.stem.replace("_final_masked","").split("___")[-1].split("copy")[0].strip().lower()
        suggestions=leaf_map.get(identifier,[])
        matches=[x for x in suggestions if x.startswith(label+":::")]
        if len(matches)==1: return matches[0],True
        return label+":::fallback_"+identifier,False
    mapped=0; total=0
    # Deterministic, approximate group-stratified 80:10:10. Exact hashes
    # are deduplicated; no recognized leaf group crosses partitions.
    rng=random.Random(args.seed)
    splits={part:[] for part in ("train","validation","test")}
    seen={}
    for i,label in enumerate(labels):
        files=[]
        for p in sorted((root/label).rglob("*")):
            if p.suffix.lower() not in {".jpeg",".jpg",".png",".webp"}: continue
            raw=p.read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            if digest in seen:
                if seen[digest]!=label: raise ValueError(f"Conflicting identical image labels: {p}")
                continue
            try: read_image(raw)
            except ValueError:
                print("Skipping invalid image:",p); continue
            seen[digest]=label
            group,known=group_id(p,label); mapped+=int(known); total+=1
            files.append((str(p),i,digest,group))
        groups=defaultdict(list)
        for row in files: groups[row[3]].append(row)
        n=len(files)
        if n<10 or len(groups)<3: raise ValueError(f"{label}: need at least 10 photos and three distinct groups")
        grouped=list(groups.values()); rng.shuffle(grouped)
        # Reserve one relatively small group for each holdout, then balance
        # remaining groups towards target sample counts without breaking them.
        grouped.sort(key=len)
        local={"train":[], "validation":grouped.pop(0), "test":grouped.pop(0)}
        grouped.sort(key=len,reverse=True)
        targets={"train":n*.8,"validation":n*.1,"test":n*.1}
        for group in grouped:
            part=max(targets,key=lambda k:targets[k]-len(local[k]))
            local[part].extend(group)
        if not all(local.values()): raise ValueError(f"Cannot make nonempty group split for {label}")
        for part,rows in local.items(): splits[part].extend(rows)
    print(f"Leaf metadata coverage: {mapped}/{total} photos; group-based split counts:",{k:len(v) for k,v in splits.items()})
    assert not any({r[3] for r in splits[a]} & {r[3] for r in splits[b]} for a,b in [("train","validation"),("train","test"),("validation","test")])
    def decode(path,label):
        def py_read(x):
            p=Path(x.numpy().decode())
            return resize_rgb(read_image(p.read_bytes()))
        img=tf.py_function(py_read,[path],tf.float32)
        img.set_shape((224,224,3))
        return img,tf.one_hot(label,len(labels))
    augmentation=tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(.08,fill_mode="reflect"),
        tf.keras.layers.RandomZoom(.13,fill_mode="reflect"),
        tf.keras.layers.RandomBrightness(.12,value_range=(0.,255.)),
    ],name="training_augmentation")
    def dataset(part):
        rows=splits[part]
        ds=tf.data.Dataset.from_tensor_slices(([x[0] for x in rows],[x[1] for x in rows]))
        if part=="train": ds=ds.shuffle(min(len(rows),4096),seed=args.seed,reshuffle_each_iteration=True)
        ds=ds.map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size)
        if part=="train":
            ds=ds.map(lambda x,y:(augmentation(x,training=True),y),num_parallel_calls=tf.data.AUTOTUNE)
        ds=ds.map(lambda x,y:(x/127.5-1.,y),num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)
    train,val,test=(dataset(key) for key in ("train","validation","test"))
    base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),weights="imagenet",include_top=False)
    base.trainable=False
    x=tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(base.output)
    x=tf.keras.layers.Dense(128,activation="relu",name="feature_classifier")(x)
    x=tf.keras.layers.Dropout(.25)(x)
    out=tf.keras.layers.Dense(len(labels),activation="softmax",name="disease_probability")(x)
    model=tf.keras.Model(base.input,out,name="phyto_mobilenetv2")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss="categorical_crossentropy",metrics=["accuracy"])
    model.summary()
    models=ROOT/"models"; evaluation=ROOT/"evaluation"
    models.mkdir(exist_ok=True); evaluation.mkdir(exist_ok=True)
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=4,restore_best_weights=True),
               tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=2,factor=.5)]
    fit=model.fit(train,validation_data=val,epochs=args.epochs,callbacks=callbacks)
    model_path=models/"plant_disease_model.keras"
    label_path=models/"class_names.json"
    model.save(model_path)
    label_path.write_text(json.dumps(labels,indent=2))
    model_hash=sha256_file(model_path)
    manifest={"model_sha256":model_hash,"classes_sha256":sha256_file(label_path),
        "input_contract":"rgb224_mobilenetv2_minus1_plus1","architecture":"MobileNetV2/ImageNet + GAP + Dense128 + Softmax38",
        "dataset":"PlantVillage RGB (user-provided original class folders)","seed":args.seed,"epochs_completed":len(fit.history["loss"]),
        "tensorflow_version":tf.__version__,"leaf_metadata_mapped":mapped,"leaf_metadata_total":total,"split_counts":{k:len(v) for k,v in splits.items()}}
    (models/"manifest.json").write_text(json.dumps(manifest,indent=2))
    history=pd.DataFrame(fit.history); history.insert(0,"epoch",range(1,len(history)+1))
    history.to_csv(evaluation/"training_history.csv",index=False)
    # test is not shuffled; predictions and labels are aligned exactly.
    y_true=np.array([x[1] for x in splits["test"]])
    probabilities=model.predict(test,verbose=1)
    y_pred=probabilities.argmax(axis=1)
    test_loss,test_accuracy=model.evaluate(test,verbose=1)
    report=classification_report(y_true,y_pred,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0)
    cm=confusion_matrix(y_true,y_pred,labels=list(range(len(labels))))
    macro=report["macro avg"]
    metrics={"model_sha256":model_hash,"test_accuracy":float(accuracy_score(y_true,y_pred)),
        "test_loss":float(test_loss),"precision_macro":macro["precision"],"recall_macro":macro["recall"],"f1_macro":macro["f1-score"],
        "classes":labels,"class_report":{k:report[k] for k in labels},
        "confusion_matrix":cm.tolist(),"split_counts":manifest["split_counts"],
        "distribution":{label:{part:sum(row[1]==i for row in rows) for part,rows in splits.items()} for i,label in enumerate(labels)},
        "limitations":f"Exact-byte duplicates removed and recognized leaf groups kept intact. Official metadata matched {mapped}/{total} photos; unmapped specimens may still leak. Laboratory test set; not independently field validated."}
    (evaluation/"metrics.json").write_text(json.dumps(metrics,indent=2))
    pd.DataFrame([{"split":part,"class":labels[i],"relative_path":str(Path(path).relative_to(root)),"sha256":digest,"leaf_group":group} for part,rows in splits.items() for path,i,digest,group in rows]).to_csv(evaluation/"split_manifest.csv",index=False)
    fig,ax=plt.subplots(figsize=(13,11)); im=ax.imshow(cm,cmap="Greens")
    ax.set_xticks(range(38),range(1,39),rotation=90); ax.set_yticks(range(38),range(1,39)); ax.set_xlabel("Predicted class index (1 based)"); ax.set_ylabel("Actual class index (1 based)")
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(evaluation/"confusion_matrix.png",dpi=140); plt.close(fig)
    from training.import_samples import import_samples
    import_samples(root,ROOT/"data"/"sample_images",test_rows=splits["test"])
    print("Export complete:",models,evaluation)
if __name__=="__main__": main()
