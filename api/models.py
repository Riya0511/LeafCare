"""Artifact-verified model registry. No numerical result from missing models."""
from functools import lru_cache
from pathlib import Path
import json,time,threading
import numpy as np,cv2
from PIL import Image
from backend.prediction import artifact_info,load_engine,rank_probabilities,ModelUnavailable,sha256_file
from backend.preprocessing import preprocess
from backend.disease_database import get_disease
from backend.gradcam import compute_gradcam,visualization
from .config import MODEL_DIR,EVALUATION_DIR
from .imaging import quality,data_uri,scaled

LOCK=threading.RLock()
def read_json(p):
    try:return json.loads(Path(p).read_text(encoding="utf8"))
    except (OSError,ValueError):return None
def signature(path):
    try:return (path.stat().st_mtime_ns,path.stat().st_size)
    except OSError:return (0,0)
@lru_cache(maxsize=2)
def engine_cached(sig):return load_engine(MODEL_DIR)
def engine():
    return engine_cached(tuple(signature(MODEL_DIR/x) for x in ["plant_disease_model.keras","class_names.json","manifest.json"]))
def classifier_status():
    try:
        _,labels,meta=artifact_info(MODEL_DIR)
        return {"available":True,"scope":meta.get("scope","PlantVillage laboratory classifier; field validation not established"),
                "architecture":meta.get("architecture"),"classes":len(labels),"split_counts":meta.get("split_counts"),
                "temperature":meta.get("temperature"),"field_validated":False}
    except ModelUnavailable as e:return {"available":False,"reason":str(e),"field_validated":False}
def calibrated(probs,temperature):
    if temperature is None:return probs
    if not np.isfinite(temperature) or not .05<=temperature<=50:raise ValueError("Invalid calibration temperature.")
    logits=np.log(np.clip(probs,1e-12,1))/temperature
    ex=np.exp(logits-logits.max());return ex/ex.sum()
def optional_model(name,input_shape,output_dim):
    """A user-supplied trained model must be paired with the task's exact contract and checksum."""
    p=MODEL_DIR/f"{name}.keras";m=read_json(MODEL_DIR/f"{name}_manifest.json")
    if not p.exists() or not m or m.get("sha256")!=sha256_file(p):return None,None
    if list(m.get("input_shape",[]))!=list(input_shape) or m.get("output_dim")!=output_dim or m.get("task")!=name:return None,None
    return p,m
@lru_cache(maxsize=4)
def load_optional(path,mtime):
    import tensorflow as tf
    return tf.keras.models.load_model(path,compile=False,safe_mode=True)
def diagnostic(im,expected_crop=None,confirm=False):
    q=quality(im);status=classifier_status()
    result={"status":"model_unavailable","quality":q,"candidates":[],"classifier":status,
            "diagnostic_notice":"Preliminary screening only; no laboratory-confirmed diagnosis. A closed-set model cannot detect every unknown disease.",
            "segmentation":segmentation_status(),"elapsed_ms":None}
    if q["status"]=="retake":
        result["status"]="retake";return result
    if expected_crop=="unsupported":
        result["status"]="unsupported";return result
    # Optional validated leaf/non-leaf gate; otherwise explicit user confirmation
    # is required when the heuristic cannot find a strong candidate.
    gatepath,gatemeta=optional_model("leaf_gate",(224,224,3),2)
    if gatepath:
        try:
            with LOCK: probs=np.asarray(load_optional(str(gatepath),gatepath.stat().st_mtime_ns)(preprocess(im),training=False))[0]
            if len(probs)==2 and np.isfinite(probs).all():
                result["leaf_gate_score"]=float(probs[1])
                if probs[1]<float(gatemeta.get("reject_below",.5)):
                    result["status"]="non_leaf_or_unknown";return result
        except Exception:
            q["issues"].append("Trained leaf gate failed; no reliable leaf identification.")
            q["status"]="review"
    if not gatepath and not confirm:
        result["status"]="needs_review"
        q["issues"].append("No validated leaf/non-leaf gate is installed. Confirm that this is a single supported crop leaf before model screening.")
        return result
    if q["status"]=="review" and not confirm:
        result["status"]="needs_review";return result
    if not status["available"]:return result
    try:
        start=time.perf_counter()
        with LOCK:
            model,labels,meta=engine()
            tensor=preprocess(im)
            probs=np.asarray(model(tensor,training=False))[0]
            probs=calibrated(probs,meta.get("temperature"))
            ranking=rank_probabilities(probs,labels)
            for item in ranking:
                d=get_disease(item["label"]);item.update(crop=d["crop"],disease=d["disease"],category=d["category"],symptoms=d["symptoms"],source=d["source"])
            best=ranking[0]; mismatch=bool(expected_crop and expected_crop!=best["crop"])
            uncertain=best["score"]<.70 or best["score"]-ranking[1]["score"]<.12 or mismatch or q["status"]=="review"
            result.update(status="uncertain" if uncertain else "candidate",candidates=ranking,crop_mismatch=mismatch,
                          score_type="Temperature-scaled on laboratory validation subset; not field probability" if meta.get("temperature") else "Uncalibrated model score",
                          guidance=get_disease(best["label"]),elapsed_ms=round((time.perf_counter()-start)*1000,1))
            if ranking:
                try:
                    heat=compute_gradcam(model,tensor,best["index"]);h,overlay=visualization(im.resize((min(im.width,800),max(1,round(im.height*min(im.width,800)/im.width)))),heat)
                    result["attention"]={"heatmap":data_uri(h),"overlay":data_uri(overlay),"notice":"Grad-CAM shows actual model attention, even for an uncertain candidate; it is not lesion segmentation."}
                except Exception:result["attention"]={"notice":"No informative Grad-CAM could be generated."}
    except (ModelUnavailable,ValueError,RuntimeError,OSError):
        result.update(status="model_error",diagnostic_notice="The model could not be loaded or returned invalid output. Check artifacts.")
    return result
def segmentation_status():
    p,m=optional_model("lesion_segmenter",(256,256,3),4)
    if not p:return {"available":False,"reason":"No compatible trained 4-class segmentation model. Affected-area percentages cannot be estimated. Train with annotated masks."}
    return {"available":True,"validation":m.get("validation","Not independently field validated"),"classes":["background","apparently healthy","candidate chlorosis","candidate necrosis"],"iou_per_class":m.get("iou_per_class"),"dice_per_class":m.get("dice_per_class")}
def segment(im):
    p,m=optional_model("lesion_segmenter",(256,256,3),4)
    if not p:return segmentation_status()
    try:
        x=np.asarray(im.resize((256,256),Image.Resampling.BILINEAR),np.float32)[None]/255.
        with LOCK: probs=np.asarray(load_optional(str(p),p.stat().st_mtime_ns)(x,training=False))
        if probs.shape!=(1,256,256,4) or not np.isfinite(probs).all():raise ValueError("Invalid segmentation output.")
        orig=scaled(im,1000);mask=cv2.resize(probs[0].argmax(-1).astype(np.uint8),(orig.shape[1],orig.shape[0]),interpolation=cv2.INTER_NEAREST)
        leaf=mask>0; affected=(mask==2)|(mask==3);n=int(leaf.sum())
        if not n:return {"available":True,"reason":"Model found no visible leaf; affected area unavailable."}
        colors=np.array([[0,0,0],[64,145,108],[221,161,94],[200,85,61]],np.uint8)
        overlay=orig.copy();overlay[leaf]=np.uint8(.45*orig[leaf]+.55*colors[mask[leaf]])
        count,_=cv2.connectedComponents(affected.astype(np.uint8))
        return {"available":True,"method":"Trained semantic segmentation; estimated visible tissue on resized raster, not pathological confirmation",
                "leaf_pixels":n,"affected_pixels":int(affected.sum()),"affected_percent":round(100*affected.sum()/n,2),
                "chlorotic_percent":round(100*(mask==2).sum()/n,2),"necrotic_percent":round(100*(mask==3).sum()/n,2),
                "candidate_components":int(count-1),"mask":data_uri(colors[mask]),"overlay":data_uri(overlay),
                "severity_class":None,"validation":m.get("validation")}
    except Exception:return {"available":False,"reason":"Segmentation artifact failed validation or inference."}
def research():
    result={"classifier":classifier_status(),"metrics":None,"other_experiments":[],"segmentation":segmentation_status()}
    m=read_json(EVALUATION_DIR/"metrics.json")
    try:
        model,_,_=artifact_info(MODEL_DIR)
        if m and m.get("model_sha256")==sha256_file(model):
            result["metrics"]=m
            import csv
            h=EVALUATION_DIR/"training_history.csv"
            if h.exists():
                with h.open() as f:result["history"]=[{k:float(v) for k,v in row.items() if v} for row in csv.DictReader(f)]
    except ModelUnavailable:pass
    for p in (EVALUATION_DIR/"experiments").glob("*.json"):
        item=read_json(p)
        if item and "architecture" in item and "test_accuracy" in item:
            result["other_experiments"].append(item)
    lite=read_json(EVALUATION_DIR/"lite_metrics.json")
    lm=read_json(MODEL_DIR/"lite_manifest.json")
    if lite and lm and (MODEL_DIR/"plant_disease.tflite").exists() and lite.get("sha256")==lm.get("sha256")==sha256_file(MODEL_DIR/"plant_disease.tflite") and result["metrics"] and lite.get("base_model_sha256")==result["metrics"]["model_sha256"]:
        result["lite_metrics"]=lite
    field=read_json(EVALUATION_DIR/"field_metrics.json")
    if field and result["metrics"] and field.get("model_sha256")==result["metrics"]["model_sha256"]:result["field_metrics"]=field
    result["notice"]="Only exported measured experiments appear. No independent field metrics are implied without a supplied evaluation."
    return result


def multilabel_status():
    meta=read_json(MODEL_DIR/"multilabel_manifest.json")
    classes=(meta or {}).get("classes",[])
    if not isinstance(classes,list) or not classes or not all(isinstance(x,str) for x in classes):
        return {"available":False,"reason":"No trained multi-label model. Requires independently labelled co-occurring conditions."}
    path,m=optional_model("multilabel",(224,224,3),len(classes))
    return {"available":bool(path),"classes":classes if path else [],"notice":"Independent sigmoid outputs; no field-validated thresholds."}
def multilabel(im,confirm):
    status=multilabel_status()
    if not status["available"]:return status
    q=quality(im)
    if q["status"]=="retake" or not confirm:return {**status,"quality":q,"reason":"Confirm a suitable isolated leaf before analysis.","candidates":[]}
    path,meta=optional_model("multilabel",(224,224,3),len(status["classes"]))
    try:
        with LOCK: scores=np.asarray(load_optional(str(path),path.stat().st_mtime_ns)(preprocess(im),training=False))[0]
        if len(scores)!=len(status["classes"]) or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):raise ValueError("Invalid scores")
        return {**status,"quality":q,"candidates":[{"label":name,"score":float(score)} for name,score in zip(status["classes"],scores)],"notice":"Actual independent sigmoid model scores, not confirmed co-infections. No clinically validated thresholds."}
    except Exception:return {"available":False,"reason":"Multilabel artifact failed inference."}
def lite_status():
    m=read_json(MODEL_DIR/"lite_manifest.json");p=MODEL_DIR/"plant_disease.tflite"
    if not m or not p.exists() or m.get("sha256")!=sha256_file(p):return {"available":False}
    return {"available":True,"size_bytes":p.stat().st_size,"sha256":m["sha256"],"download":"/api/model/lite","notice":"Compatible native/runtime model; this web app does not perform offline inference."}
