# PHYTO AI — Botanical Intelligence System 3.0
**Observe. Understand. Predict. Protect.**

This is an executable extension of Riya Jain's existing Streamlit project, with genuine Python science, React/TypeScript website, WebGL educational visualisations, a real 38-class trained **laboratory pilot**, and a persistent local journal. The original application and notebook remain in this package. This is a research prototype providing preliminary plant-health decision support, not laboratory-confirmed diagnosis or a field-validated commercial product.

## Start on Windows (beginner friendly)
1. Install 64-bit Python 3.12 or 3.11 from https://www.python.org/downloads/ (select Add Python to PATH). If using the earlier Streamlit app, stop its terminal with Ctrl+C.
2. Extract this entire ZIP to a normal folder. Do not try to run from the compressed ZIP.
3. Double-click **start_windows_v3.bat**. First setup downloads Python packages (TensorFlow is large).
4. When Uvicorn says it is running, open **http://localhost:8501**. Refresh if the browser opened too early. Keep the terminal open; Ctrl+C stops the server.
5. Start Diagnosis → Load a real reference or upload a leaf → confirm it is an isolated supported leaf → Begin scientific assessment. On desktop browsers camera requires HTTPS or localhost and permission. 
No Node.js or manual model training is needed to use the prebuilt frontend and supplied pilot weights.

### Manual Windows commands
Open Command Prompt in the extracted project's root:
```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-api.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8501
```
macOS/Linux: `bash start_mac_linux_v3.sh`. If port 8501 is busy use --port 8502 and open that port. Legacy fallback: install requirements.txt and run `python -m streamlit run app.py` on a separate port. The old project is retained, not recommended as public production.

## Five systems
- **Vision:** image upload, crop/rotate/zoom, camera quality/tracking, batches, genuine trained 38-class classification, uncertainty, real Grad-CAM, PDF, optional compatible trained segmentation/multi-label adapters.
- **Lab:** actual RGB, HSV, contrast, Canny, colour mask, contour, histogram, magnification, thresholding, calibrated scale-pair measurement, comparisons; live WebGL tissue explainer and educational progression.
- **Intelligence:** contextual rule-based evidence-linked assistant, English/Hindi contextual prompts, browser voice input/read-out where supported; disease atlas and expert referral.
- **Guardian:** authentication, fields/plants, photograph-retention opt-in, notes, follow-up dates, actual diagnosis records, reports, QR identifier, feedback review and voluntarily reported approximate coordinate grid, recorded (not simulated) sensor readings, offline manual snapshot.
- **Research:** actual metrics, learning curves, 38×38 confusion matrix with clickable test examples, classwise performance, honest comparison queue, viva and architecture walkthrough.

## Measured baseline
904 train; 228 validation; 228 test; 38 classes, 1,360 actual PlantVillage photos. Test accuracy 83.33% (190/228); macro F1 82.89%; precision 84.83%; recall 83.33%. Group recognition incomplete (961/1,360), exact duplicate hashes prevented, partial fallback grouping; no independent field dataset or validated segmentation. Shipped Keras hash and matched measurements in models/manifest.json and evaluation/metrics.json. The research page reads measurements only from the matching model. A 2.69 MB TFLite export is included for native/offline development and tested local CLI use, not a deployed mobile inference runtime.

## Important scientific restrictions
No trained independent non-leaf/OOD model, lesion segmentation weights or multi-disease weights were available. Until trained/validated, no lesion percentages or co-infection claims are fabricated. Require user confirmation for classification. Grad-CAM is attention, NOT lesion area. No quantitative disease-specific forecast or management efficacy claimed. Weather factors are descriptive only. WebGL anatomy is procedural educational geometry, not an actual microscope or photoreal reconstruction. Browser speech and camera are device-dependent; weather is connectivity-dependent. Hindi disease catalogue narratives are partially English. No external service is required for the rule-based assistant or manual risk screen.

## Repository structure
- api/: FastAPI, SQLAlchemy and actual scientific functions.
- web/: React/TypeScript/Vite source + lockfile + prebuilt dist, Three.js and GSAP.
- models/: trained pilot and manifests, TFLite export.
- training_v3/: reproducible fetch/training, alternate architecture, annotated U-Net, leaf gate, multi-label, native runtime export, field evaluation.
- evaluation/: real metrics, confusion example images, split/source provenance.
- training/, backend/, app.py, frontend/: original training notebook and Streamlit project.
- data/, assets/: disease reference records/photos and previous botanical visual.
- docs/: deployment, training, project audit and validation report.
- tests_v3/, tests/: API, scientific calculation, security, original tests, browser smoke script.

## Developer
```shell
python -m pip install -r requirements-v3-dev.txt
python -m pytest -q tests_v3 tests
cd web
npm ci
npm run build
cd ..
python -m uvicorn api.main:app --port 8501
```
Browser test against live server: `python tests_v3/browser_smoke.py` (set CHROMIUM_PATH to real Chromium executable; adjust if using Playwright-managed Chromium). Open /docs for interactive API. Full training and deployment: docs/TRAINING.md, docs/DEPLOYMENT.md. Academic: docs/ACADEMIC.md. For measured quality status and limits, see docs/VALIDATION_REPORT.md.
