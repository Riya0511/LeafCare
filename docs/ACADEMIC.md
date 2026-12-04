# Academic project — Riya Jain
Original presentation: Plant Disease Detection Using Deep Learning / submitted by Riya Jain, enrollment 0206AL231108, Gyan Ganga Institute of Technology and Sciences, Jabalpur; Department CSE (AIML), B.Tech CSE (AIML), 7th semester, 2023–2027; guide Prof. Amit Sahu. 
Original scope: MobileNetV2 transfer learning on 38 PlantVillage classes, RGB 224×224 image preprocessing, stratified 80/10/10 proposed train/validation/test split, global pooling and Dense 38-way output. The original proposed plan does not establish experimental metrics. This upgrade uses ImageNet-compatible [-1,1] normalization (rather than generic 0–1), and a group-aware balanced pilot split for CPU feasibility. The delivered pilot includes Dense128 head. 
## Research question
How can image classification, quality checks, explainability and contextual plant-health reasoning support preliminary assessments while preserving scientific uncertainty?
## Method
Capture → image quality screen → explicit leaf confirmation when validated detector absent → 224×224 RGB preprocessing → closed-set CNN with temperature scaling → candidate ranking (uncertain if weak/mismatched) → Grad-CAM → phased segmentation (not trained) → 38-class catalogue → contextual assistant → environment factors → private journal + PDF.
## Results and interpretation
Use PHYTO Research to show real held-out test outcomes and misclassified specimens. Experimental numbers are limited to the actual pilot; full-scale/dataset and independent field trials remain future work. Ground truth from the source dataset does not guarantee expert-confirmed labels in novel settings.
## Viva topics
MobileNetV2 inverted residual and depthwise conv, transfer learning, global pooling, cross-entropy, class imbalance, group-aware testing, confusion matrix and macro metrics, calibration, Grad-CAM vs segmentation, U-Net, data privacy, FastAPI JSON/form APIs, ORM, offline native TFLite export, educational vs measured biological models. The web Viva page contains interactive diagram and question/answers.
## Ethics
No forced disease result for missing artifacts or severe bad images, no fabricated lesion percentages, no pesticide dosage guidance, no unwarranted confidence or surveillance claims. User-controlled photos, coarse voluntary observation reports. Escalate ambiguous cases to a local qualified agricultural expert.
