# Verification record

## Executed checks

- Python source compilation: passed.
- Streamlit AppTest: all seven routes load; sample selection, genuine
  preprocessing, demo/no-model diagnostic guard, and reset pass.
- pytest: **10 passed** (RGB scaling, invalid image, quality flags, 38 genuine
  class references, missing artifacts, softmax validation, ranking, TensorFlow
  serialization/inference/Grad-CAM, PDF and SQLite ownership/deletion).
- Full training script smoke test: **passed** in a separate temporary copy.
  ImageNet weights loaded, one epoch ran, validation/test evaluated, and all
  expected model, metrics and reference-export artifacts were produced.
  The smoke test used deliberately small altered-reference fixtures to verify
  code paths only. Its scores have NO scientific value.
- Separate temporary Streamlit run with those test-only artifacts:
  inference report, actual Grad-CAM, saved history and evaluation dashboard
  loaded successfully.
- Streamlit HTTP server started successfully on localhost.

## Scientific review

The classifier uses the proper pretrained MobileNetV2 input range and consistent
RGB resizing. Training augmentation is restricted to the training partition.
Exact file duplicates and recognized leaf groups are kept out of other splits.
Uncertainty is a heuristic, not an OOD guarantee. A real holdout evaluation
and independent field test are mandatory before claiming clinical/agricultural
performance. Grad-CAM and tissue illustrations are distinctly labeled.

The disease library covers the exact 38 original class folder labels.
38 original dataset photographs and credits are included. Recommendations
are educational and use plant-pathology extension/IPM sources.

## Remaining work / not claimed

- Train on the full original dataset using the included notebook or script.
  No final trained weights or scientific evaluation are shipped.
- Verify actual webcam permissions on Riya's device and test mobile/desktop
  layouts interactively. Automated Streamlit route/widget checks passed, but
  a headless Chromium render could not be run in the build environment because
  the required browser binary was unavailable and download was blocked.
- The hero is a photo-real generated image with CSS parallax (not a 3D mesh).
  The tissue illustration is a rotatable projected Canvas schematic, rather
  than photorealistic anatomy or specimen reconstruction.
- For public internet deployment use authenticated storage, a Python-capable
  host, and independent field validation. This research prototype is local by
  default and is not published.

No test-only weights, fixture dataset, fabricated score, or test report
numbers are included in the deliverable.
