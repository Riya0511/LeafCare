"""Train genuine U-Net on manually annotated masks. No masks are generated.
CSV: image,mask,group,split (train/validation/test); mask palette PNG values
0=background,1=apparently healthy leaf,2=chlorotic candidate,3=necrotic candidate.
Split grouping must be field/plant/leaf-level. Scientific reviewers must validate labels.
"""
import argparse,csv,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--epochs",type=int,default=40);p.add_argument("--batch-size",type=int,default=8);a=p.parse_args()
    import numpy as np,tensorflow as tf
    from PIL import Image
    from backend.preprocessing import read_image
    from backend.prediction import sha256_file
    tf.keras.utils.set_random_seed(42)
    rows=list(csv.DictReader(a.manifest.open()));parts={s:[r for r in rows if r["split"]==s] for s in ["train","validation","test"]}
    if any(not v for v in parts.values()):raise ValueError("All three splits are required")
    groups={s:{r["group"] for r in v} for s,v in parts.items()};hashes={}
    for s,v in parts.items():hashes[s]={hashlib.sha256((a.manifest.parent/r["image"]).read_bytes()).hexdigest() for r in v}
    if any(groups[x]&groups[y] or hashes[x]&hashes[y] for x,y in [("train","test"),("train","validation"),("test","validation")]):raise ValueError("Group/image leakage")
    def decode(i,m):
        def load(x,y):
            im=read_image((a.manifest.parent/x.numpy().decode()).read_bytes())
            with Image.open(a.manifest.parent/y.numpy().decode()) as mask:
                if im.size!=mask.size:raise ValueError("Mask dimensions must match image")
                values=np.asarray(mask)
                if values.ndim!=2 or not np.isin(values,[0,1,2,3]).all():raise ValueError("Only mask label IDs 0–3 allowed")
                return np.array(im.resize((256,256),Image.Resampling.BILINEAR),np.float32)/255.,np.array(mask.resize((256,256),Image.Resampling.NEAREST),np.int32)
        x,y=tf.py_function(load,[i,m],[tf.float32,tf.int32]);x.set_shape((256,256,3));y.set_shape((256,256));return x,y
    def dataset(s):
        v=parts[s];d=tf.data.Dataset.from_tensor_slices(([r["image"] for r in v],[r["mask"] for r in v]))
        if s=="train":d=d.shuffle(len(v),seed=42)
        return d.map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(a.batch_size).prefetch(tf.data.AUTOTUNE)
    def block(x,f):
        for _ in range(2):x=tf.keras.layers.Conv2D(f,3,padding="same",activation="relu")(x)
        return x
    x=tf.keras.Input((256,256,3));y=x;skips=[]
    for f in (32,64,128):y=block(y,f);skips.append(y);y=tf.keras.layers.MaxPooling2D()(y)
    y=block(y,256)
    for f,skip in zip((128,64,32),reversed(skips)):
        y=tf.keras.layers.Conv2DTranspose(f,2,strides=2)(y);y=tf.keras.layers.Concatenate()([y,skip]);y=block(y,f)
    model=tf.keras.Model(x,tf.keras.layers.Conv2D(4,1,activation="softmax")(y))
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    fit=model.fit(dataset("train"),validation_data=dataset("validation"),epochs=a.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=6,restore_best_weights=True)])
    cm=np.zeros((4,4),np.int64)
    for x,y in dataset("test"):
        pr=np.asarray(model(x,training=False)).argmax(-1);cm+=np.bincount((np.asarray(y)*4+pr).ravel(),minlength=16).reshape(4,4)
    tp=np.diag(cm).astype(float);union=cm.sum(0)+cm.sum(1)-tp;den=cm.sum(0)+cm.sum(1)
    iou=[float(tp[i]/union[i]) if union[i] else None for i in range(4)]
    dice=[float(2*tp[i]/den[i]) if den[i] else None for i in range(4)]
    path=ROOT/"models"/"lesion_segmenter.keras";model.save(path)
    meta={"task":"lesion_segmenter","input_shape":[256,256,3],"output_dim":4,"sha256":sha256_file(path),"validation":"Manually annotated group-separated dataset; independent field/expert validation required","iou_per_class":iou,"dice_per_class":dice,"split_counts":{k:len(v) for k,v in parts.items()}}
    (path.parent/"lesion_segmenter_manifest.json").write_text(json.dumps(meta,indent=2));print(meta)
if __name__=="__main__":main()
