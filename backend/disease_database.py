import json
from functools import lru_cache
from .paths import DATA

@lru_cache
def records():
    with (DATA / "disease_information.json").open(encoding="utf-8") as f:
        return json.load(f)

def get_disease(label):
    return records()[label]

def class_names():
    return sorted(records())

def samples(label):
    folder = DATA / "sample_images" / label
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"})

def healthy_class(crop):
    return next((label for label, item in records().items()
                 if item["crop"] == crop and item["category"] == "Healthy"), None)
