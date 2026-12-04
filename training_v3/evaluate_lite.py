"""Measure shipped native-runtime model on the same held-out pilot set, not a device benchmark."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.preprocessing import read_image,preprocess
from backend.prediction import sha256_file
def main():
    import numpy as np,tensorflow as tf
    from sklearn.metrics import f1_score,accuracy_score
    root=ROOT/"models";m=json.loads((root/"lite_manifest.json").read_text());path=root/"plant_disease.tflite"
    if sha256_file(path)!=m["sha256"]:raise ValueError("Model checksum mismatch")
    it=tf.lite.Interpreter(model_path=str(path),num_threads=2);it.allocate_tensors()
    i=it.get_input_details()[0];o=it.get_output_details()[0]
    entries=json.loads((ROOT/"evaluation/test_examples.json").read_text());y=[];pred=[];ref=[];times=[]
    for e in entries:
        if e["model_sha256"]!=m["base_model_sha256"]:raise ValueError("Evaluation does not match model")
        x=preprocess(read_image((ROOT/"evaluation/test_images"/Path(e["image"]).name).read_bytes()))
        it.set_tensor(i["index"],x.astype(i["dtype"]))
        t=time.perf_counter();it.invoke();times.append(1000*(time.perf_counter()-t));p=it.get_tensor(o["index"])[0]
        pred.append(int(np.argmax(p)));y.append(m["class_names"].index(e["actual"]));ref.append(m["class_names"].index(e["predicted"]))
    result={"scope":"Same PlantVillage laboratory pilot holdout, desktop CPU interpreter, not mobile or field validation","sha256":m["sha256"],"base_model_sha256":m["base_model_sha256"],"test_count":len(y),"test_accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro")),"baseline_top1_agreement":float(accuracy_score(ref,pred)),"median_interpreter_ms":float(np.median(times[1:])),"model_size_bytes":path.stat().st_size,"threads":2}
    (ROOT/"evaluation/lite_metrics.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
