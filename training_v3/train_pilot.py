"""Train genuine baseline or alternative CNN from a group-aware data manifest.
Frozen ImageNet features are extracted once for efficient CPU training.
No scientific claim beyond the actual labelled laboratory holdout.
"""
import argparse,json,hashlib,sys,time,os,shutil
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.disease_database import class_names
from backend.preprocessing import preprocess,read_image
from backend.prediction import sha256_file
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,required=True);p.add_argument("--epochs",type=int,default=40);p.add_argument("--batch-size",type=int,default=32);p.add_argument("--architecture",choices=["MobileNetV2","MobileNetV3","EfficientNetB0","ResNet50","CustomCNN"],default="MobileNetV2");p.add_argument("--baseline",action="store_true");a=p.parse_args()
    import numpy as np, tensorflow as tf
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
    import pandas as pd
    tf.keras.utils.set_random_seed(2026)
    manifest=json.loads((a.dataset/"pilot_manifest.json").read_text());rows=manifest["rows"];labels=class_names();n=len(labels)
    groups={s:{r["group"] for r in rows if r["split"]==s} for s in ["train","validation","test"]}
    hashes={s:{r["sha256"] for r in rows if r["split"]==s} for s in groups}
    assert not any(groups[x]&groups[y] or hashes[x]&hashes[y] for x,y in [("train","test"),("train","validation"),("test","validation")])
    for s in groups:
        assert set(r["label"] for r in rows if r["split"]==s)==set(labels)
    selected={s:[r for r in rows if r["split"]==s] for s in groups}
    inp=tf.keras.Input((224,224,3),name="rgb_minus1_plus1")
    if a.architecture=="MobileNetV2":
        base=tf.keras.applications.MobileNetV2(weights="imagenet",include_top=False,input_shape=(224,224,3))
        base.trainable=False
        inp=base.input;features=base.output
    else:
        if a.architecture=="MobileNetV3":
            base=tf.keras.applications.MobileNetV3Small(weights="imagenet",include_top=False,input_shape=(224,224,3),include_preprocessing=False);base.trainable=False;features=base(inp,training=False)
        elif a.architecture=="EfficientNetB0":
            base=tf.keras.applications.EfficientNetB0(weights="imagenet",include_top=False,input_shape=(224,224,3));base.trainable=False;features=base(tf.keras.layers.Rescaling(127.5,offset=127.5)(inp),training=False)
        elif a.architecture=="ResNet50":
            base=tf.keras.applications.ResNet50(weights="imagenet",include_top=False,input_shape=(224,224,3));base.trainable=False;features=base(tf.keras.applications.resnet50.preprocess_input(tf.keras.layers.Rescaling(127.5,offset=127.5)(inp)),training=False)
        else:
            # A trainable compact CNN baseline; trained end-to-end below.
            features=inp
            for f in (24,48,96):features=tf.keras.layers.MaxPooling2D()(tf.keras.layers.Conv2D(f,3,padding="same",activation="relu")(features))
    pooled=tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(features)
    feat=tf.keras.Model(inp,pooled)
    head=tf.keras.Sequential([tf.keras.layers.Input((int(pooled.shape[-1]),)),tf.keras.layers.Dense(128,activation="relu",name="feature_classifier"),tf.keras.layers.Dropout(.22),tf.keras.layers.Dense(n,activation="softmax",name="disease_probability")],name="classification_head")
    # Use actual images and one training-only horizontal flip. Input contract matches app.
    def images(sub):
        x=[];y=[]
        for r in selected[sub]:
            raw=(a.dataset/r["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r["sha256"]:raise ValueError("Image hash mismatch")
            x.append(preprocess(read_image(raw))[0]);y.append(labels.index(r["label"]))
        return np.asarray(x,np.float32),np.asarray(y)
    start=time.perf_counter()
    xs={};ys={}
    for s in groups:
        xs[s],ys[s]=images(s);print(s,len(xs[s]),flush=True)
    xtrain=np.concatenate([xs["train"],xs["train"][:,:,::-1,:]],axis=0);ytrain=np.tile(ys["train"],2)
    cb=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=6,restore_best_weights=True)]
    if a.architecture=="CustomCNN":
        out=head(pooled);model=tf.keras.Model(inp,out)
        model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        fit=model.fit(xtrain,ytrain,validation_data=(xs["validation"],ys["validation"]),batch_size=a.batch_size,epochs=a.epochs,callbacks=cb,verbose=2)
    else:
        print("Extracting real frozen CNN features from training and holdouts",flush=True)
        ftrain=feat.predict(xtrain,batch_size=a.batch_size,verbose=2)
        fv=feat.predict(xs["validation"],batch_size=a.batch_size,verbose=2)
        head.compile(optimizer=tf.keras.optimizers.Adam(.001),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        fit=head.fit(ftrain,ytrain,validation_data=(fv,ys["validation"]),batch_size=a.batch_size,epochs=a.epochs,callbacks=cb,verbose=2)
        out=head(pooled);model=tf.keras.Model(inp,out,name="phyto_"+a.architecture.lower())
    baseline=a.baseline or a.architecture=="MobileNetV2"
    if baseline and a.architecture!="MobileNetV2":raise ValueError("Only MobileNetV2 can replace the preserved V2 inference contract")
    modeldir=ROOT/"models" if baseline else ROOT/"models"/"experiments"/a.architecture
    evdir=ROOT/"evaluation";modeldir.mkdir(parents=True,exist_ok=True);evdir.mkdir(exist_ok=True)
    mp=modeldir/"plant_disease_model.keras";lp=modeldir/"class_names.json";model.save(mp);lp.write_text(json.dumps(labels,indent=2))
    sha=sha256_file(mp)
    pv=model.predict(xs["validation"],batch_size=a.batch_size,verbose=2);pt=model.predict(xs["test"],batch_size=a.batch_size,verbose=2)
    def scale(p,t):
        z=np.log(np.clip(p,1e-12,1))/t;z-=z.max(1,keepdims=True);z=np.exp(z);return z/z.sum(1,keepdims=True)
    def nll(p,y):return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean())
    opt=minimize_scalar(lambda t:nll(scale(pv,t),ys["validation"]),bounds=(.1,10),method="bounded")
    t=float(opt.x);q=scale(pt,t);pred=q.argmax(1);true=ys["test"];conf=q.max(1);correct=pred==true
    def ece(p,y):
        c=p.max(1);ok=p.argmax(1)==y;sum_error=0
        for i in range(10):
            m=(c>=i/10)&(c<((i+1)/10) if i<9 else c<=1)
            if m.any():sum_error+=float(m.mean()*abs(ok[m].mean()-c[m].mean()))
        return sum_error
    counts={s:len(selected[s]) for s in groups};known=sum(bool(r.get("known_group")) for r in rows)
    limitation=f"Balanced laboratory pilot subset, not full PlantVillage. Exact hashes and recognized groups disjoint; known group map coverage {known}/{len(rows)}. Filename fallback may miss related leaf photos. No independent field validation. Temperature fitted on small separate validation subset."
    meta={"model_sha256":sha,"classes_sha256":sha256_file(lp),"input_contract":"rgb224_mobilenetv2_minus1_plus1","architecture":a.architecture+" + GAP + Dense128 + Softmax38","scope":"PlantVillage laboratory pilot; not full dataset, not field-validated","dataset":"Original PlantVillage pilot (official splits, see provenance)","temperature":t,"split_counts":counts,"leaf_metadata_mapped":known,"leaf_metadata_total":len(rows),"seed":2026,"tensorflow_version":tf.__version__}
    (modeldir/"manifest.json").write_text(json.dumps(meta,indent=2))
    report=classification_report(true,pred,labels=list(range(n)),target_names=labels,output_dict=True,zero_division=0);macro=report["macro avg"]
    # Warmed single-image latency, measured on actual host; not a mobile benchmark.
    x=xs["test"][:1];model(x,training=False);times=[]
    for _ in range(10):
        k=time.perf_counter();model(x,training=False).numpy();times.append((time.perf_counter()-k)*1000)
    metrics={"architecture":a.architecture,"scope":meta["scope"],"model_sha256":sha,"test_accuracy":float(accuracy_score(true,pred)),"test_loss":nll(q,true),"precision_macro":macro["precision"],"recall_macro":macro["recall"],"f1_macro":macro["f1-score"],"classes":labels,"class_report":{k:report[k] for k in labels},"confusion_matrix":confusion_matrix(true,pred,labels=range(n)).tolist(),"split_counts":counts,"temperature":t,"ece_before":ece(pt,true),"ece_after":ece(q,true),"validation_nll_before":nll(pv,ys["validation"]),"validation_nll_after":nll(scale(pv,t),ys["validation"]),"model_size_bytes":mp.stat().st_size,"inference_latency_ms_median":float(np.median(times)),"benchmark_environment":f"{os.cpu_count()} logical CPUs visible, TensorFlow {tf.__version__}; 10 warm single-image calls; excludes upload/Grad-CAM","limitations":limitation,"distribution":{l:{s:sum(r["label"]==l for r in selected[s]) for s in groups} for l in labels},"duration_seconds":round(time.perf_counter()-start,1)}
    if baseline:
        (evdir/"metrics.json").write_text(json.dumps(metrics,indent=2))
        pd.DataFrame(fit.history).assign(epoch=range(1,len(fit.history["loss"])+1)).to_csv(evdir/"training_history.csv",index=False)
        (evdir/"pilot_provenance.json").write_text(json.dumps(manifest,indent=2))
        td=evdir/"test_images";td.mkdir(exist_ok=True);examples=[]
        for r,p,c,y in zip(selected["test"],pred,conf,true):
            # Original held-out dataset specimen, not a fabricated illustration.
            filename=r["sha256"][:24]+Path(r["path"]).suffix.lower();shutil.copy2(a.dataset/r["path"],td/filename)
            examples.append({"actual":labels[y],"predicted":labels[p],"score":float(c),"image":"/test-images/"+filename,"source":r["source_url"],"model_sha256":sha})
        (evdir/"test_examples.json").write_text(json.dumps(examples,indent=2))
    ed=evdir/"experiments";ed.mkdir(exist_ok=True);(ed/(a.architecture+".json")).write_text(json.dumps(metrics,indent=2))
    print("EXPORT COMPLETE",a.architecture,"actual laboratory pilot test sample count",len(true),flush=True)
if __name__=="__main__":main()
