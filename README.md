> **PHYTO AI 3.0:** Start with [README_V3.md](README_V3.md) and the new start_windows_v3.bat. This document preserves the original Streamlit project instructions.

# PHYTO AI · Intelligent Plant Disease Detection Laboratory

**See the symptoms. Discover the disease. Protect the plant.**

A modular Python/Streamlit major-project application implementing Riya Jain's
*Plant Disease Detection Using Deep Learning* presentation (GGITS, CSE AIML).
A real 38-class MobileNetV2 transfer-learning pipeline is included.

## 1. Start here (Windows)

1. Extract the ZIP into a normal folder, e.g. Documents. Do not run from within the ZIP.
2. Install Python **3.11 or 3.12** (64-bit recommended) from https://python.org/downloads/.
   Select the option to add Python to PATH during installation.
3. Open a terminal inside the extracted **PHYTO_AI** folder.
4. Execute these commands in Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

A browser opens at http://localhost:8501. If the browser does not open automatically,
copy that address into your browser. Camera use requires permission and a secure
context (localhost or HTTPS). On a later run, activate the environment and only
run the last command; dependencies need not be reinstalled.

**Shortcut:** double-click `start_windows.bat` after installing Python. On macOS/Linux,
use `bash start_mac_linux.sh` or activate with `source .venv/bin/activate`.

### First-run mode: genuine demo, not AI diagnosis

The interface, camera/upload, cropping, preprocessing, 38 dataset references,
interactive reference comparisons, disease guidance, education, and navigation
are immediately available. The home hero is decorative generated botanical art.
The app intentionally does **not** ship random or untrained weights and does not
invent metrics. The diagnostic scanner prepares actual image tensors but refuses
to generate a disease prediction until the trained model is installed.

## 2. Train the actual model (recommended: Colab GPU)

The full training run is not bundled; no trained accuracy is claimed. Google
Colab GPU availability and runtime limits are subject to its service conditions.

1. Go to https://colab.research.google.com/ and choose **Upload notebook**.
2. Upload `training/model_training.ipynb` from this project.
3. Choose **Runtime > Change runtime type > GPU** (if available).
4. Run the cells in order. Upload the supplied project ZIP when prompted.
5. The notebook installs dependencies and retrieves the original PlantVillage
   color images plus leaf grouping metadata. This is a large download.
6. The script trains for up to 15 epochs by default, evaluates the held-out
   test partition, and exports the model and metrics.
7. Download `phyto_trained_artifacts.zip`. Extract its folders **into the local
   PHYTO_AI folder**, merging models/, evaluation/, and data/sample_images/.
8. Restart Streamlit.

Required model artifacts:

- `models/plant_disease_model.keras`
- `models/class_names.json` (ordered training output)
- `models/manifest.json` (preprocessing contract, hashes, training provenance)

The model loader rejects incompatible or missing artifacts. Do not rename a
random downloaded model or change its class mapping to make it appear compatible.

### Local training (optional)

First download original RGB class folders and the official leaf group map:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git PlantVillage
git -C PlantVillage sparse-checkout set raw/color leaf_grouping
python training/train_model.py --dataset PlantVillage/raw/color --epochs 15 --batch-size 32
```

The folder must contain the original 38 class directory names. Training can take
hours on a CPU. The split is approximately 80/10/10 by image count per class,
keeping identified same-leaf groups together and removing exact duplicate files.
If the original `leaf_grouping/leaf-map.json` is unavailable, specify
`--leaf-map /path/to/leaf-map.json` or accept the weaker filename fallback.
Coverage and counts are saved. Unmapped cases may still cause leakage;
field validation is still required.

The initial reference photos come from PlantVillage's real original RGB files.
They have not been asserted to belong to the held-out split. The training script
imports reference photos from its actual test set instead. A reference's displayed
dataset label is not presented as a model prediction.

## 3. Scientific implementation

- RGB decode, EXIF correction, 224×224 bilinear resize (same Pillow function
  in training and inference); normalize `x / 127.5 - 1`. The presentation
  mentions [0,1], but the ImageNet MobileNetV2 contract is [-1,+1].
- Random rotation, horizontal flip, zoom and brightness applied only during training.
- Class-stratified approximate 80:10:10 split with exact file deduplication and
  official leaf-grouping information when available.
- Pretrained MobileNetV2 / ImageNet, frozen base, global average pooling,
  Dense 128 ReLU, dropout, 38-class softmax. Adam and categorical cross-entropy.
- Batch size 32; configurable epochs; early stopping and validation-loss scheduling.
- Metrics: test loss/accuracy, class-wise precision/recall/F1, macro averages,
  confusion matrix, training/validation epoch curves, split manifest and distribution.
- Inference: genuine top-3 scores; quality and crop-mismatch heuristics;
  real gradient-based class activation from final MobileNetV2 feature layer.
- SQLite history with metadata-only persistence and a private recovery key;
  PDF and CSV exports. User-uploaded images stay in session memory, not in
  history or the dataset folders.
- Disease guidance cites public university extension/IPM resources per profile.
  No chemical doses are guessed.

## 4. Features

Seven pages: Home, Scan a Leaf, Disease Encyclopedia, How AI Works, Model
Performance, Diagnosis History, About the Project. The sidebar includes
presentation and lightweight modes. Drag/select files, use a camera, pick
a labelled actual sample, crop, inspect RGB channels, and reset.

With trained model artifacts, the scanner reveals actual model scores,
alternative predictions, confidence/uncertainty labels, real Grad-CAM when
positive gradients exist, original/zoom/heatmap/overlay modes, management
information, schematic rotatable tissue visualization, PDF export and history.

The healthy/diseased slider compares independent labelled photographs, not the
same leaf before and after. Orange and Squash lack healthy labels in the
original 38-class taxonomy, so no healthy reference is invented. Tissue
graphics are simplified projected 3D educational diagrams (Canvas, not a
microscopy reconstruction or real disease progression). The decorative
home hero uses CSS 3D parallax and scanner animation, not a 3D mesh.

## 5. Deployment and presentation

Streamlit requires a Python server. A static host like Netlify alone cannot run
the TensorFlow/SQLite backend. Run on your laptop for the viva, or deploy the
whole repository and trained artifacts to a Python-compatible Streamlit host.
Use a persistent SQLite volume if history must survive a hosted server restart.
For a public deployment add real authentication, HTTPS, rate limits, dedicated
persistent user storage and a privacy policy. The included access token design
is for a local/research prototype, not authenticated production multi-tenancy.

## 6. Tests and limitations

Run `pip install -r requirements-dev.txt` then `python -m pytest -q tests`.
Automated tests cover preprocessing, all class references, missing weights,
TensorFlow serialization and inference on temporary **test-only** fixture models,
Grad-CAM, report creation, SQLite ownership/deletion, navigation and the labelled
demo scan. Fixture model scores do not establish any plant disease performance.

PlantVillage has controlled photo backgrounds and does not represent every
field condition. The classifier is closed-set: unfamiliar plants, mixed disease,
nutrient disorders, blur, or out-of-distribution images can receive confident
incorrect scores. Heuristics do not solve unknown detection or calibration.
Always view predictions as hypotheses, not laboratory diagnosis. Grad-CAM
localizes model influence, not confirmed symptoms or severity. Apply only
locally approved treatments and seek a qualified agriculture professional.

A full dataset training/independent field evaluation is still needed; camera
testing on a physical device is also needed. No performance values are bundled.

## 7. Sources

- PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
- Dataset license and grouping: https://huggingface.co/datasets/mohanty/PlantVillage
- Mohanty, Hughes & Salathé, 2016: https://doi.org/10.3389/fpls.2016.01419
- TensorFlow preprocessing: https://www.tensorflow.org/api_docs/python/tf/keras/applications/mobilenet_v2/preprocess_input
- TensorFlow transfer learning: https://www.tensorflow.org/tutorials/images/transfer_learning
- University of Minnesota Extension, Penn State Extension, UC IPM, and UF/IFAS:
  actual per-disease links in data/disease_information.json.
- See data/sample_images/LICENSE_AND_CREDITS.md and provenance.json for original
  reference photographs.
