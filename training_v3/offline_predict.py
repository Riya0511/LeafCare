"""Offline local compatible runtime. Does not send images over a network.
To use on-device, port the same contract to LiteRT native APIs and validate on target device.
"""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.preprocessing import read_image,preprocess
from backend.prediction import sha256_file,rank_probabilities
from api.models import calibrated
from api.imaging import quality
def main():
    p=argparse.ArgumentParser();p.add_argument("image",type=Path);p.add_argument("--confirm-leaf",action="store_true");a=p.parse_args()
    im=read_image(a.image.read_bytes());q=quality(im)
    if q["status"]=="retake" or not a.confirm_leaf:
        print(json.dumps({"status":"retake" if q["status"]=="retake" else "needs_review","quality":q},indent=2));return
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf; Interpreter=tf.lite.Interpreter
    import numpy as np
    path=ROOT/"models/plant_disease.tflite";m=json.loads((path.parent/"lite_manifest.json").read_text())
    if sha256_file(path)!=m["sha256"]:raise ValueError("Corrupt model")
    interpreter=Interpreter(model_path=str(path),num_threads=2);interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0];out=interpreter.get_output_details()[0]
    interpreter.set_tensor(inp["index"],preprocess(im).astype(inp["dtype"]));interpreter.invoke()
    scores=interpreter.get_tensor(out["index"])[0];scores=calibrated(scores,m.get("temperature"))
    print(json.dumps({"status":"preliminary offline laboratory-pilot model scores","quality":q,"candidates":rank_probabilities(scores,m["class_names"]),"notice":"Not validated on mobile or independent field imagery; no confirmed diagnosis."},indent=2))
if __name__=="__main__":main()
