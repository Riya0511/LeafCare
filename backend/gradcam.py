"""Gradient-based class attention, not a disease severity or lesion map."""
import numpy as np
from PIL import Image

def compute_gradcam(model, tensor, class_index):
    import tensorflow as tf
    # Training creates a flat MobileNetV2 graph with named final activation.
    layer = model.get_layer("out_relu")
    grad_model = tf.keras.Model(model.inputs, [layer.output, model.output])
    with tf.GradientTape() as tape:
        inputs = tf.convert_to_tensor(tensor)
        tape.watch(inputs)
        features, predictions = grad_model(inputs, training=False)
        score = predictions[:, class_index]
    grads = tape.gradient(score, features)
    if grads is None:
        raise ValueError("No connected gradients for the selected class.")
    heat = tf.reduce_sum(features[0] * tf.reduce_mean(grads, axis=(0,1,2)),axis=-1)
    heat = tf.maximum(heat, 0).numpy()
    max_value = float(np.max(heat))
    if not np.isfinite(heat).all() or max_value <= 1e-12:
        raise ValueError("No informative positive Grad-CAM signal.")
    return heat / max_value

def visualization(image, heat, alpha=.42):
    x = np.array(Image.fromarray((heat*255).clip(0,255).astype(np.uint8)).resize(image.size, Image.Resampling.BILINEAR))/255.
    # A fixed interpretive colour ramp; opacity follows actual heatmap intensity.
    colors = np.array([[13,25,45],[32,94,124],[64,145,108],[221,161,94],[200,85,61]], float)
    t = x * (len(colors)-1)
    base = np.floor(t).astype(int)
    color = colors[base] * (1-(t-base))[...,None] + colors[np.minimum(base+1,len(colors)-1)]*(t-base)[...,None]
    overlay = np.asarray(image,dtype=float)*(1-alpha*x[...,None]) + color*alpha*x[...,None]
    return Image.fromarray(color.astype(np.uint8)), Image.fromarray(overlay.clip(0,255).astype(np.uint8))
