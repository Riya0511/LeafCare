"""Real Keras inference. Deliberately fails closed without real model artifacts."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .paths import MODELS
from .disease_database import class_names
from .preprocessing import preprocess, quality_warnings

class ModelUnavailable(RuntimeError):
    pass

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def artifact_info(directory=MODELS):
    directory = Path(directory)
    model = directory / "plant_disease_model.keras"
    classes = directory / "class_names.json"
    manifest = directory / "manifest.json"
    if not all(p.is_file() for p in (model, classes, manifest)):
        raise ModelUnavailable("Trained model, class_names.json and manifest.json are required. See Training in README.")
    try:
        labels = json.loads(classes.read_text())
        meta = json.loads(manifest.read_text())
        if not isinstance(labels,list) or len(labels) != 38 or set(labels) != set(class_names()):
            raise ValueError("Class mapping is not the exact 38-class PlantVillage mapping.")
        if meta["input_contract"] != "rgb224_mobilenetv2_minus1_plus1":
            raise ValueError("Unsupported preprocessing contract.")
        if meta["model_sha256"] != sha256_file(model) or meta["classes_sha256"] != sha256_file(classes):
            raise ValueError("Model/class mapping checksum differs from training manifest.")
    except (KeyError,TypeError,ValueError,OSError) as e:
        raise ModelUnavailable(f"Invalid model artifacts: {e}") from e
    return model, labels, meta

def load_engine(directory=MODELS):
    model_path, labels, meta = artifact_info(directory)
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
        if tuple(model.input_shape[1:]) != (224,224,3) or model.output_shape[-1] != 38:
            raise ValueError("Unexpected model input or output dimensions.")
    except (ImportError,OSError,ValueError,TypeError) as exc:
        raise ModelUnavailable(f"Could not load TensorFlow model: {exc}") from exc
    return model, labels, meta

def rank_probabilities(scores, labels):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(labels) or not np.isfinite(scores).all() or (scores<0).any() or not np.isclose(scores.sum(),1,atol=1e-3):
        raise ValueError("Unexpected softmax output; verify the model.")
    return [{"label":labels[i],"score":float(scores[i]),"index":int(i)} for i in np.argsort(scores)[::-1][:3]]

def predict(image, engine, expected_crop=None, threshold=.70):
    from .disease_database import get_disease
    model, labels, _ = engine
    tensor = preprocess(image)
    probs = np.asarray(model(tensor, training=False))[0]
    ranked = rank_probabilities(probs,labels)
    best = ranked[0]
    quality = quality_warnings(image)
    mismatch = expected_crop and get_disease(best["label"])["crop"] != expected_crop
    uncertain = best["score"] < threshold or best["score"] - ranked[1]["score"] < .12 or bool(quality) or bool(mismatch)
    return {"ranked":ranked,"quality":quality,"mismatch":bool(mismatch),"uncertain":uncertain,
            "threshold":threshold,"tensor":tensor}
