# Original-project audit and architectural decisions
**Source:** existing PHYTO AI Complete Project ZIP and Riya Jain's original six-slide presentation. This version is an extension, not a replacement.

| Original component | Finding | 3.0 action |
|---|---|---|
| Presentation | Academic MobileNetV2/PlantVillage plan, 38 classes; proposed 80/10/10 split, not evidence of measured results | Identity and design retained; viva metadata preserved; ImageNet preprocessing contract corrected |
| Streamlit app.py & dashboard | Existing upload/demo, reference atlas, AI explanation, reports, history, research page | Preserved as fallback, wired to new genuine compatible artifacts |
| backend modules | Python preprocessing, artifact checks, Grad-CAM, disease records, SQLite/report functions | Reused in FastAPI where appropriate; new imaging and owner-scoped ORM persistence |
| Training script & Colab notebook | Existing full-dataset workflow intact, no supplied disease-trained weights at audit | Retain scripts; train deterministic balanced 38-class laboratory pilot; export model, manifest, real metrics and examples |
| Dataset/sample images | 38 real class reference photos, disease catalogue; full corpus absent locally | Reuse atlas; downloaded 1,360 actual source images from official source/splits; exact byte dedup and known group split. Remaining group metadata incomplete |
| Visual layer | Original custom Streamlit visuals and botanical hero artwork | Retained artwork fallback; new React + Three.js real geometry and GSAP transitions; anatomical models are simplified |
| Deployment | Original local start scripts, no production resources provisioned | New precompiled React + FastAPI one-origin Windows/macOS/Linux startup, Docker and hosting sample config |
| Security | Legacy local metadata history recovery key, not robust public authentication | New private authenticated journal; salted hashes, expiring sessions, owner-bound queries; legacy fallback local only |
| Tests | Original API/model/maintenance tests and Streamlit navigation tests | Kept and extended with 11 new Python tests and Playwright smoke coverage |

Design choices: React/Vite rather than Next's additional server runtime, since Python owns all inference and data services; use SQLite for local testing and PostgreSQL via SQLAlchemy for production; avoid paid generative assistant APIs, no invented weather or diagnostic metrics. Source assets, original notebook/training scripts and original Streamlit features retained. Built frontend packaged so non-developers can start using Python only. No remote production changes or publication.
