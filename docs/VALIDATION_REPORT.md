# PHYTO AI 3.0 — implementation and validation report
## Scope
A working research prototype, not a fully scientifically validated agricultural diagnostic instrument. Features distinguish measured computation, provisional research, educational visuals and unavailable model/data dependencies. No fake metrics, severity or prediction output.

## Actual build/test results
- Python 3.12 / TensorFlow CPU 2.21: **21 pytest tests passed**, including original tests and new API/scientific/security tests. 264 deprecation warnings from dependencies; no failing tests.
- TypeScript type-check + Vite production build succeeded. Main code and separate WebGL/lab chunks; 581 kB uncompressed WebGL chunk build warning; frontend source and compiled output included.
- Chromium + Playwright automated browser workflow: **7 groups passed**: WebGL home, true inference/Grad-CAM/unavailable segmentation, 3D anatomy manipulation, model metrics and test-image drill-down, private journal create/save/delete, mobile navigation/layout, offline cached 38-entry atlas. No uncaught page errors during tested workflows.
- Manually reviewed desktop screenshots of home and anatomy, plus diagnosis captured. Actual 3D scene rendered in software-backed Chromium. Real device camera/microphone permissions, actual phones, native OS installation, field integration and assistive-tech accessibility not independently verified.
- TFLite export loaded with correct input/output and local offline CLI invoked successfully. The native model has not been integrated into the web PWA or deployed to Android/iOS; see lite_metrics.json if present for actual local interpreter benchmark, not target device speed.

## Scientific pilot
38 classes; 1,360 original PlantVillage images: train = 904, validation = 228, held-out test = 228. Test accuracy 190/228 = 83.33%; macro precision 84.83%, recall 83.33%, F1 82.89%. Temperature 1.01427 fitted on validation only; ECE before 5.62%, after 4.79% (held-out scores as exported). Median model inference 134.4 ms (10 warm image calls, CPU, excludes upload and Grad-CAM); Keras 11,655,512 bytes. Field accuracy **unmeasured**. 961 recognized leaf groups out of 1,360 images, fallback IDs for remainder; exact byte duplicates prevented, related photos can remain; small sample and domain shift restrict conclusions. See evaluation/metrics.json and source provenance. The existing proposed 80/10/10 full-scale training is not the subset's actual split.

## Feature implementation registry
| Capability | Status / limits |
|---|---|
| 38-class real trained inference; class mapping/checksum; matching RGB preprocessing | Implemented and tested — limited pilot only |
| Camera, upload, batch, crop/rotate/zoom, request quality | Implemented; upload/inference tested; camera real permission/frame throughput not device-tested; color region is heuristic |
| Severe blur/exposure/resolution; user confirmation; candidate confidence and crop mismatch | Implemented/tested; no validated non-leaf/OOD detector; can still misclassify unrelated photos if inaccurately confirmed |
| Grad-CAM | Genuine gradients, browser and Python tested, attention is not lesion area |
| Quantitative lesion segmentation / severity | Annotated U-Net pipeline, compatible inference and mask overlays, explicit no-number fallback; missing trained and validated lesion weights/masks; no severity grades |
| Multi-disease/stress | Optional trained multi-label adapter and training script; contextual deficiency guidance; requires annotated co-infections and calibrated validation; no multi-label model bundled |
| Scientific lab | Genuine 12 OpenCV operations/histograms/candidate mask pixel counts and optional scale; tested channels and measurements; no physically calibrated microscopy |
| WebGL anatomy and disease processes | Educational interactive meshes, layers, orbit/zoom, procedural veins/droplets, animations; simplified generic mechanisms, not species-specific photoreal reconstruction or quantitative disease simulation |
| Environmental conditions and progression | Manual input tested; Open-Meteo integration with fallback, factor descriptions not a validated disease-risk model; weather-provider live connection not verified here |
| Contextual assistant | English and partial Hindi, structured rule-based context and sourced references, voice support via browser; no generative AI, catalogue text not fully translated, voice not device-tested |
| Plant/field journal, timeline, PDF, QR, consent, deletion | Implemented and SQLite-tested, documented PostgreSQL support; not a fully audited secure production system |
| Follow-up | Dates visible in observation records; no automated callback/push/email notification system |
| Public map and sensors | Coarse optional coordinate grid; no fabricated reports or hardware, sensor endpoint tested; no geospatial basemap or validated outbreak data |
| Admin | CLI account provisioning, feedback review; source-level catalog/model maintenance; full model/config CRUD web console not included |
| Research | Actual training/validation curves, confusion matrix, classwise measures and original heldout photos, model comparison queue; full alternative architecture experiments unrun; field evaluator supplied; segmentation metrics produced by mask training when data available, memory unmeasured |
| PWA | Offline public reference cache tested; optional local private record snapshot; no automatic bidirectional offline record sync, no browser offline AI runtime |
| Offline inference | Shipped real .tflite export + manifest and tested local compatible interpreter; mobile SDK integration and device validation remain separate |
| Academic viva | Presentation metadata, methodology, component diagram, technical Q&A provided |
| Docker / hosting | Configuration and operational instructions included; Docker build and public production deployment not executed; verify account settings, TLS and infrastructure |
| Security | Local authentication, owner-isolation/CSRF tests and consent; production penetration test, robust recovery/email verification, distributed rate limit, policy and long-term operations still required |

## Six-perspective gate review
1. AI research: trained baseline and exact metrics reproducible; better grouping, full training, independent field tests, OOD and annotated tissue datasets needed.
2. Plant pathology: uncertainty and evidence-linked qualitative factors; no guaranteed disease identification, no dose or efficacy claims; expert review of all recommendations and mechanisms required.
3. Software architecture: modular API/types, SQLite and PostgreSQL configuration, reproducible frontend build, preserved original; production audit needed.
4. Graphics: actual Three.js leaf and anatomy and interactive browser test; procedural artistic visuals rather than photorealistic scanned tissue, no full volumetric microscope reconstruction.
5. Farmer: clear upload, sample, contextual guidance, journals, PDF, partial bilingual prompts, low-bandwidth fallback; real field/mobile usability and complete localisation need testing.
6. Examiner: actual trained AI, measurable results, networked software, real CV, WebGL and secure local data materially extend original presentation. The demonstration should be honest about research scope.

## Next validation dependencies
Expert-labelled independent field photos; non-leaf/unsupported data; manually annotated lesion tissue masks with inter-reviewer protocol; labelled multi-condition data; disease-specific locally applicable epidemiological methods; target-device hardware testing, expert plant-pathology review and security audit before commercial deployment.

### Actual TFLite benchmark
The final native runtime export was evaluated on all 228 held-out laboratory pilot specimens using a 2-thread CPU interpreter: accuracy **81.14%**, macro F1 **80.66%**, Keras top-1 agreement **94.30%**, median interpreter invocation **9.67 ms** (excluding decode/preprocessing; local CPU only), size 2,689,744 bytes. These measurements do not establish mobile-device speed or independent field accuracy. Reproduce with training_v3/evaluate_lite.py.
