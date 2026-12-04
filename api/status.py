def registry(classifier,segmentation):
    return [
    {"feature":"MobileNetV2 38-class inference","status":"Implemented and tested; laboratory pilot only, field validation pending" if classifier["available"] else "Requires trained model artifacts"},
    {"feature":"Image quality, OpenCV imaging and camera tracking","status":"Implemented and tested; tracking is a colour-candidate heuristic, real camera permission needs device test"},
    {"feature":"Lesion segmentation and affected-area estimation","status":"Implemented; additional validation required" if segmentation["available"] else "Training pipeline supplied; annotated tissue masks required"},
    {"feature":"Leaf/non-leaf, out-of-distribution and multi-label detection","status":"Training/integration contracts; validated datasets and models required"},
    {"feature":"Three.js anatomy and disease mechanisms","status":"Educational simulation, not microscopy"},
    {"feature":"Environmental assessment","status":"Evidence-linked suitability factors; not validated epidemiological forecast"},
    {"feature":"Plant profiles, field management, reports, feedback and consent","status":"Implemented and tested with local SQLite; PostgreSQL deployment requires validation"},
    {"feature":"Offline PWA and disease references","status":"Implemented public asset/reference cache and opt-in metadata snapshot; native TFLite export and local runtime included; offline browser/mobile integration pending"},
    {"feature":"Research and viva","status":"Implemented and tested; metrics shown only from actual exported experiments"},
    {"feature":"Real-field diagnosis, expert validation and production security","status":"Requires independent field data, expert review and deployment audit"}]
