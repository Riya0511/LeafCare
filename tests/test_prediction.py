import json
import numpy as np
from PIL import Image
import pytest
from backend.prediction import ModelUnavailable,load_engine,rank_probabilities,sha256_file,predict
from backend.disease_database import class_names
from backend.preprocessing import preprocess
from backend.gradcam import compute_gradcam,visualization

def test_missing_weights(tmp_path):
    with pytest.raises(ModelUnavailable): load_engine(tmp_path)

def test_invalid_probability():
    with pytest.raises(ValueError): rank_probabilities([.3,.4],["x","y"])
def test_rank():
    assert rank_probabilities([.1,.2,.7],["a","b","c"])[0]["label"]=="c"

def test_real_tensorflow_io(tmp_path):
    # Untrained fixture solely for testing real TensorFlow serialization,
    # Grad-CAM and inference code. Never exported or used for diagnoses.
    tf=pytest.importorskip("tensorflow")
    base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),weights=None,include_top=False)
    base.trainable=False
    h=tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(base.output)
    output=tf.keras.layers.Dense(38,activation="softmax")(h)
    model=tf.keras.Model(base.input,output)
    weights=tmp_path/"plant_disease_model.keras"; model.save(weights)
    classes=tmp_path/"class_names.json"; classes.write_text(json.dumps(class_names()))
    (tmp_path/"manifest.json").write_text(json.dumps({"model_sha256":sha256_file(weights),"classes_sha256":sha256_file(classes),"input_contract":"rgb224_mobilenetv2_minus1_plus1"}))
    engine=load_engine(tmp_path)
    image=Image.fromarray(np.random.default_rng(12).integers(0,256,(256,256,3),dtype=np.uint8))
    result=predict(image,engine)
    assert len(result["ranked"])==3 and result["uncertain"]
    # Test gradients on a separate simple convolutional fixture with a known
    # positive feature signal, so random untrained activations cannot cause flakes.
    x=tf.keras.Input((224,224,3)); c=tf.keras.layers.Conv2D(2,3,strides=16,activation="relu",kernel_initializer="ones",bias_initializer="ones",name="out_relu")(x)
    y=tf.keras.layers.GlobalAveragePooling2D()(c)
    y=tf.keras.layers.Dense(38,activation="softmax",kernel_initializer="zeros")(y)
    gm=tf.keras.Model(x,y)
    kernel,bias=gm.layers[-1].get_weights(); kernel[:,0]=.01; gm.layers[-1].set_weights([kernel,bias])
    heat=compute_gradcam(gm,preprocess(image),0)
    assert heat.ndim==2 and 0 <= heat.min() <= heat.max() <= 1
    hm,overlay=visualization(image,heat)
    assert hm.size==overlay.size==image.size
