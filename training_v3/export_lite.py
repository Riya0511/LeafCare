"""Export a compatible TFLite model, class mapping and explicit preprocessing contract.
For offline device testing, not a claim of deployed browser inference.
"""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.prediction import load_engine,sha256_file
def main():
    import tensorflow as tf
    model,labels,manifest=load_engine(ROOT/"models")
    converter=tf.lite.TFLiteConverter.from_keras_model(model);converter.optimizations=[tf.lite.Optimize.DEFAULT]
    path=ROOT/"models"/"plant_disease.tflite";path.write_bytes(converter.convert())
    (path.parent/"lite_manifest.json").write_text(json.dumps({"sha256":sha256_file(path),"base_model_sha256":manifest["model_sha256"],"class_names":labels,"input":"float32 RGB 224x224, x/127.5-1","temperature":manifest.get("temperature"),"device_validation":"Required"},indent=2))
    interp=tf.lite.Interpreter(model_path=str(path));interp.allocate_tensors();print("TFLite input/output:",interp.get_input_details()[0]["shape"],interp.get_output_details()[0]["shape"])
if __name__=="__main__":main()
