# PHYTO AI 3.0 — reproducible model training and validation

## Packaged model
The actual trained 38-class MobileNetV2 laboratory pilot uses the original PlantVillage colour photos, selected by a deterministic script. 904 training, 228 validation, 228 held-out test photos, total 1,360. The held-out test sets contain six images for each of the 38 classes. The frozen ImageNet backbone extracts 7×7×1280 features; global average pooling and Dense128 + Softmax38 are trained. Horizontal flips augment training only. Temperature is fitted on the separate validation subset. SHA-256 ties the model to the class mapping and exported metrics.

The group metadata recognized 961/1,360 source photos; filename fallback for remaining photos reduces but cannot eliminate related-leaf leakage. Exact byte hashes and recognized group IDs are disjoint across the three splits. This is a limited laboratory benchmark, NOT proof of clinical, field, or all-species performance. See evaluation/pilot_provenance.json and test_examples.json for original source URLs, splits and identities. PlantVillage original repository https://github.com/spMohanty/PlantVillage-Dataset; dataset card https://huggingface.co/datasets/mohanty/PlantVillage (CC BY-SA 3.0). Source photographs retain their attribution/licence. The report and derived source photograph collection are offered under the applicable dataset licence; code remains separate.

## Reproduce pilot
From project root in an installed environment:
```shell
python training_v3/fetch_pilot.py --help
python training_v3/fetch_pilot.py --out data/pilot
python training_v3/train_pilot.py --dataset data/pilot --epochs 35 --baseline
python training_v3/export_lite.py
```
Read --help for exact options. The fetcher uses public original colour images; internet and download availability required. Freeze the dataset manifest before training; preserve its SHA entries. Hardware/software differences can change scores. Back up existing models/evaluation before replacing. The original full-dataset baseline training script and Colab notebook are retained in training/. Use plant-level split groups or independently sourced field IDs rather than random individual pictures when available. The original full-dataset workflow requires rigorous group/near-duplicate screening before treating results as independent. For alternative architectures, use `train_pilot.py --architecture MobileNetV3`, `EfficientNetB0`, `ResNet50` or `CustomCNN` without --baseline. Actual metrics only; these models have not been trained here.

## Segmentation
U-Net uses four per-pixel annotation classes: 0 background, 1 apparently unaffected tissue, 2 candidate chlorosis, 3 candidate necrosis. Prepare PNG masks with exactly these integer IDs and same dimensions as images. CSV columns image,mask,group,split with relative paths and train/validation/test values. Keep each plant/field group disjoint; exact duplicate check also runs. 
```shell
python training_v3/train_segmentation.py --manifest /path/to/masks.csv
```
The script outputs actual test per-class IoU and Dice and model contract. API measures affected visible tissue as (class2 + class3) / (classes1–3) ×100 ONLY when compatible model exists. These pixel estimates do not establish pathology or field severity. Expert annotation protocol, independent field validation, class-specific thresholds and camera-scale validation remain necessary. Grad-CAM is not segmentation.

## Leaf gate and multi-label model
```shell
python training_v3/train_leaf_gate.py --help
python training_v3/train_multilabel.py --help
```
Use group-separated image lists with actual annotations for non-leaves and co-occurring conditions; include healthy leaves, unsupported crops, objects, cluttered scenes, non-green foliage and out-of-distribution photos. Independent field calibration and rejection testing are mandatory. This package does not contain trained versions of these tasks. Confirmation is required before closed-set screening until a validated gate is installed. Confident predictions can still be incorrect.

## Independent field evaluation
Keep field images entirely separate from training, threshold selection and model development. Obtain labels from qualified pathologists, collect varied cultivars, backgrounds, cameras, lighting and regions. Include unsupported objects and other disorders. Record plant/field IDs to avoid group overlap. Inspect errors and classwise results. 
```shell
python training_v3/evaluate_field.py --manifest /path/to/field.csv --output evaluation/field_metrics.json
```
Do not label these outcomes field-validated without expert verification of study design, labels, dataset provenance, and uncertainty. No independent field dataset was available during this build.

## Mobile export
`models/plant_disease.tflite` is a dynamic-range-quantized export, with hash/class/preprocessing contract in lite_manifest.json. `python training_v3/offline_predict.py PATH --confirm-leaf` runs genuine local inference without a network after installation. This is not a deployed Android or browser inference engine; quantify parity, latency, memory, battery and acceptance on representative target devices. To deploy in a native mobile app, integrate LiteRT and match RGB 224×224, float32, x/127.5−1; apply the same temperature. PWA caches public information and opted-in record metadata, not a TensorFlow runtime.

Benchmark the actual exported interpreter against packaged held-out images: `python training_v3/evaluate_lite.py`. This records real accuracy, macro F1, Keras agreement and desktop interpreter latency. Device performance requires separate testing.
