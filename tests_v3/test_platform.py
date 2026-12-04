import io,json,base64
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient
from api.main import app
from api import models
from backend.prediction import artifact_info
ROOT=Path(__file__).resolve().parents[1]
SAMPLE=next((ROOT/"evaluation/test_images").glob("*.jpg"))
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:yield c
def file(path=SAMPLE):return {"image":(path.name,path.read_bytes(),"image/jpeg")}
def png(a):
    b=io.BytesIO();Image.fromarray(a).save(b,format="PNG");return {"image":("image.png",b.getvalue(),"image/png")}
def register(c,email):
    return c.post("/api/auth/register",json={"email":email,"password":"a-secure-password"}).json()
def test_catalog(client):
    data=client.get("/api/catalog").json();assert len(data)==38
    assert client.get(data[0]["image"]).status_code==200
def test_missing_and_incorrect_artifacts(tmp_path,monkeypatch):
    monkeypatch.setattr(models,"MODEL_DIR",tmp_path)
    assert not models.classifier_status()["available"]
    assert not models.segmentation_status()["available"]
def test_quality_and_confirm(client):
    r=client.post("/api/diagnose",files=png(np.zeros((256,256,3),np.uint8))).json();assert r["status"]=="retake" and not r["candidates"]
    r=client.post("/api/diagnose",files=file()).json();assert r["status"]=="needs_review" and not r["candidates"]
    assert client.post("/api/validate",files={"image":("bad.jpg",b"not an image","image/jpeg")}).status_code==400
    assert client.post("/api/diagnose",files=file(),data={"crop":"unsupported"}).json()["status"] in ("unsupported","retake")
def test_actual_inference_and_attention(client):
    path,labels,meta=artifact_info(ROOT/"models")
    # Search actual held-out examples in case some images fail quality checks.
    for p in list((ROOT/"evaluation/test_images").glob("*.jpg"))[:6]:
        r=client.post("/api/diagnose",files=file(p),data={"confirm":"true"}).json()
        if r["status"] in ("candidate","uncertain") and r.get("attention",{}).get("heatmap"):
            assert len(r["candidates"])==3
            assert all(x["label"] in labels and 0<=x["score"]<=1 for x in r["candidates"])
            assert r["attention"]["overlay"].startswith("data:image/png;base64,")
            rep=client.post("/api/diagnostic-report",files=file(p),data={"confirm":"true"})
            assert rep.status_code==200 and rep.content.startswith(b"%PDF")
            return
    pytest.fail("No actual informative Grad-CAM returned")
def test_imaging(client):
    a=np.zeros((256,256,3),np.uint8);a[30:200,30:200]=(12,180,40)
    result=client.post("/api/imaging",files=png(a),data={"operation":"green"}).json()
    im=np.asarray(Image.open(io.BytesIO(base64.b64decode(result["image"].split(",")[1]))))
    assert im[100,100].tolist()==[0,180,0]
    assert sum(result["histogram"][0])==256*256
    r=client.post("/api/imaging",files=png(a),data={"operation":"leaf","scale_px":100,"scale_mm":10}).json()
    assert r["candidate_pixels"]>10000 and r["candidate_mm2"]>0
    assert client.post("/api/imaging",files=file(),data={"operation":"nope"}).status_code==400
def test_segmentation_unavailable(client):
    r=client.post("/api/segment",files=file()).json()
    assert r["available"] is False and "affected_percent" not in r
def test_research(client):
    r=client.get("/api/research").json();m=r["metrics"]
    assert m["split_counts"]=={"train":904,"validation":228,"test":228}
    cm=np.asarray(m["confusion_matrix"]);assert cm.shape==(38,38)
    assert np.isclose(cm.trace()/cm.sum(),m["test_accuracy"])
    assert cm.sum()==228 and r["history"]
    i,j=np.argwhere(cm>0)[0];ex=client.get("/api/research/examples",params={"actual":m["classes"][i],"predicted":m["classes"][j]}).json()
    assert ex and client.get(ex[0]["image"]).status_code==200
def test_assistant_and_risk(client):
    r=client.post("/api/risk",json={"temperature":21,"humidity":95,"rain":2,"wet_hours":5}).json()
    assert "not a disease forecast" in r["method"]
    assert len(r["factors"])==2
    assert client.post("/api/risk",json={"temperature":30,"humidity":101,"rain":2}).status_code==422
    r=client.post("/api/assistant",json={"crop":"Tomato","leaf_age":"young","symptoms":"yellow","language":"hi"}).json()
    assert any("Iron" in x["title"] for x in r["possibilities"]) and len(r["heading"])>0
def test_private_records_and_delete(client):
    assert client.get("/api/plants").status_code==401
    assert register(client,"testone@example.test")["role"]=="user"
    assert client.get("/api/admin/feedback").status_code==403
    field=client.post("/api/fields",json={"name":"Plot 1"}).json()
    p=client.post("/api/plants",json={"name":"T1","species":"Tomato","field_id":field["id"]}).json()
    path=f'/api/plants/{p["id"]}'
    obs=client.post(path+"/observations",files=file(),data={"notes":"Leaf spots","retain_photo":"false"}).json()
    assert not obs["has_photo"] and client.get("/api/observations/"+str(obs["id"])+"/photo").status_code==404
    obs2=client.post(path+"/observations",files=file(),data={"notes":"Retained","retain_photo":"true"}).json()
    assert obs2["has_photo"] and client.get("/api/observations/"+str(obs2["id"])+"/photo").status_code==200
    assert client.get(path+"/report").content.startswith(b"%PDF")
    assert client.get(path+"/qr").content.startswith(b"\x89PNG")
    assert client.post(path+"/sensors",json={"humidity":73,"source":"manual"}).status_code==200
    assert client.get(path+"/sensors").json()[0]["humidity"]==73
    with TestClient(app) as other:
        register(other,"testtwo@example.test")
        assert other.get(path+"/observations").status_code==404
        assert other.get("/api/observations/"+str(obs2["id"])+"/photo").status_code==404
        assert other.delete(path).status_code==404
        assert other.post("/api/plants",json={"name":"other","species":"Tomato","field_id":field["id"]}).status_code==404
        assert other.delete("/api/auth/account").status_code==200
    assert client.delete("/api/fields/"+str(field["id"])).status_code==200
    assert client.get("/api/plants").json()[0]["field_id"] is None
    assert client.delete("/api/auth/account").status_code==200
    assert client.get("/api/plants").status_code==401
def test_map_and_csrf(client):
    register(client,"testmap@example.test")
    obj={"lat":23.223,"lon":77.451,"crop":"Tomato","symptom":"Leaf spots","consent":False}
    assert client.post("/api/observations/map",json=obj).status_code==400
    obj["consent"]=True
    assert client.post("/api/observations/map",json=obj,headers={"Origin":"https://evil.example"}).status_code==403
    assert client.post("/api/observations/map",json=obj).status_code==200
    cells=client.get("/api/observations/map").json()["cells"];assert cells[0]["lat"]==23 and cells[0]["lon"]==77.5
    assert "email" not in cells[0] and "symptom" not in cells[0]
    assert client.delete("/api/auth/account").status_code==200
def test_optional_multilabel_and_lite(client):
    status=client.get("/api/status").json()
    assert status["multilabel"]["available"] is False
    r=client.post("/api/multilabel",files=file(),data={"confirm":"true"}).json()
    assert not r["available"] and "candidates" not in r
    assert status["lite"]["available"]
    m=client.get("/api/model/lite-manifest").json()
    import hashlib
    res=client.get("/api/model/lite")
    assert hashlib.sha256(res.content).hexdigest()==m["sha256"]
