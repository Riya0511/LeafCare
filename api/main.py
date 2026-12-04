from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime,timezone
import io,json,re,time,threading,math
from urllib.parse import quote,urlsplit
from collections import defaultdict,deque
from fastapi import FastAPI,Request,Response,UploadFile,File,Form,HTTPException,Depends,Query
from fastapi.responses import FileResponse,StreamingResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field as F, field_validator
from sqlalchemy.orm import Session
from sqlalchemy import select,delete,func
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool
from .config import ROOT,MAX_UPLOAD,COOKIE_SECURE,SESSION_HOURS,EVALUATION_DIR,MODEL_DIR
from . import db,imaging,models,intelligence
from .status import registry
from backend.disease_database import records,samples,healthy_class
from backend.history import report_pdf

@asynccontextmanager
async def lifespan(app):
    db.migrate();yield
app=FastAPI(title="PHYTO AI 3.0 · Botanical Intelligence API",version="3.0",lifespan=lifespan)
rates=defaultdict(deque);rate_lock=threading.Lock()
@app.middleware("http")
async def guard(request:Request,call_next):
    route=request.url.path
    if route.startswith("/api/"):
        try:
            if int(request.headers.get("content-length","0"))>MAX_UPLOAD+1024*1024:
                return JSONResponse({"detail":"Request is too large."},413)
        except ValueError:return JSONResponse({"detail":"Invalid content length."},400)
        if request.method in {"POST","PATCH","DELETE","PUT"}:
            origin=request.headers.get("origin")
            if origin:
                u=urlsplit(origin)
                # Same origin including host/port; do not trust arbitrary proxy header.
                if u.netloc!=request.headers.get("host") or u.scheme not in {"http","https"}:
                    return JSONResponse({"detail":"Cross-origin writes are not permitted."},403)
        ip=request.client.host if request.client else "unknown"
        bucket="auth" if route in {"/api/auth/login","/api/auth/register"} else "upload" if route in {"/api/diagnose","/api/validate","/api/imaging","/api/segment","/api/multilabel"} else "api"
        limit={"auth":20,"upload":120,"api":240}[bucket]
        now=time.monotonic()
        with rate_lock:
            if len(rates)>10000:
                for key in list(rates):
                    if not rates[key] or rates[key][-1]<now-60:rates.pop(key,None)
                if len(rates)>10000: return JSONResponse({"detail":"Server rate limit capacity exceeded."},503)
            queue=rates[ip,bucket]
            while queue and queue[0]<now-60:queue.popleft()
            if len(queue)>=limit:return JSONResponse({"detail":"Rate limit. Try again shortly."},429)
            queue.append(now)
    response=await call_next(request)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Referrer-Policy"]="strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"]="DENY"
    response.headers["Permissions-Policy"]="camera=(self), microphone=(self), geolocation=(self)"
    if route.startswith("/api/") and not route.startswith("/api/catalog"):response.headers["Cache-Control"]="no-store"
    return response

def database():
    with Session(db.engine) as session:yield session
def require_user(request:Request,s:Session=Depends(database)):
    u=db.session_user(s,request.cookies.get("phyto_session"))
    if not u:raise HTTPException(401,"Sign in to access private plant records.")
    return u
def require_admin(u=Depends(require_user)):
    if u.role!="admin":raise HTTPException(403,"Administrator access required.")
    return u
def owned(s,cls,id,user):
    row=s.get(cls,id)
    if not row or row.user_id!=user.id:raise HTTPException(404,"Record not found.")
    return row
async def image_file(upload):
    try:
        content=await upload.read(MAX_UPLOAD+1)
        return await run_in_threadpool(imaging.decode,content)
    except ValueError as exc:raise HTTPException(400,str(exc))
    finally:await upload.close()

@app.get("/api/status")
def status():
    c=models.classifier_status();s=models.segmentation_status()
    return {"version":"3.0","classifier":c,"segmentation":s,"features":registry(c,s),"crops":sorted({v["crop"] for v in records().values()}),"classes":len(records()),"multilabel":models.multilabel_status(),"lite":models.lite_status()}
@app.get("/api/catalog")
def catalog():
    out=[]
    for label,d in records().items():
        ref=samples(label);healthy=healthy_class(d["crop"]);h=samples(healthy) if healthy else []
        item={"label":label,**d,"image":f"/samples/{quote(label)}/{quote(ref[0].name)}" if ref else None,
          "healthy_image":f"/samples/{quote(healthy)}/{quote(h[0].name)}" if h else None}
        out.append(item)
    return out
@app.post("/api/validate")
async def validate(image:UploadFile=File(...)):
    im=await image_file(image);return await run_in_threadpool(imaging.quality,im)
@app.post("/api/diagnose")
async def diagnose(image:UploadFile=File(...),crop:str|None=Form(None),confirm:bool=Form(False)):
    if crop and crop!="unsupported" and crop not in {v["crop"] for v in records().values()}:raise HTTPException(400,"Unsupported crop.")
    im=await image_file(image);return await run_in_threadpool(models.diagnostic,im,crop,confirm)
@app.post("/api/imaging")
async def scientific_image(image:UploadFile=File(...),operation:str=Form("original"),threshold:int=Form(50),contrast:float=Form(1.0),zoom:float=Form(1.0),channel:str=Form("hue"),scale_px:float|None=Form(None),scale_mm:float|None=Form(None)):
    if operation not in {"original","red","green","blue","hsv","contrast","edges","threshold","leaf","contours","magnify","histogram"}:raise HTTPException(400,"Unknown imaging operation.")
    if not math.isfinite(contrast) or not .1<=contrast<=4 or not 1<=zoom<=6 or not 0<=threshold<=255 or channel not in {"hue","saturation","value"}:raise HTTPException(400,"Invalid parameters.")
    if (scale_px is None)!=(scale_mm is None) or scale_px is not None and not (0<scale_px<=12000 and 0<scale_mm<=10000):raise HTTPException(400,"Provide a valid physical scale pair.")
    im=await image_file(image);return await run_in_threadpool(imaging.lab,im,operation,threshold,contrast,zoom,channel,scale_px,scale_mm)
@app.post("/api/segment")
async def segmentation(image:UploadFile=File(...)):
    im=await image_file(image);return await run_in_threadpool(models.segment,im)
@app.post("/api/multilabel")
async def multilabel(image:UploadFile=File(...),confirm:bool=Form(False)):
    im=await image_file(image);return await run_in_threadpool(models.multilabel,im,confirm)
@app.get("/api/model/lite")
def lite_download():
    if not models.lite_status()["available"]:raise HTTPException(404,"Compatible lite model unavailable.")
    return FileResponse(MODEL_DIR/"plant_disease.tflite",media_type="application/octet-stream",filename="plant_disease.tflite")
@app.get("/api/model/lite-manifest")
def lite_manifest():
    if not models.lite_status()["available"]:raise HTTPException(404,"Compatible lite model unavailable.")
    return models.read_json(MODEL_DIR/"lite_manifest.json")
@app.get("/api/research")
def research():return models.research()
@app.get("/api/research/examples")
def examples(actual:str,predicted:str):
    payload=models.read_json(EVALUATION_DIR/"test_examples.json") or []
    r=models.research()
    if not r["metrics"]:return []
    # Only exact matched artifact evaluation entries and packaged examples.
    if actual not in records() or predicted not in records():raise HTTPException(400,"Unknown class.")
    return [x for x in payload if x.get("actual")==actual and x.get("predicted")==predicted and x.get("model_sha256")==r["metrics"]["model_sha256"]][:12]
@app.get("/api/weather")
def weather(lat:float=Query(ge=-90,le=90),lon:float=Query(ge=-180,le=180)):
    try:return intelligence.weather(lat,lon)
    except Exception:raise HTTPException(503,"Weather provider unavailable. Use manual environmental inputs.")
class Environment(BaseModel):
    temperature:float=F(ge=-30,le=65);humidity:float=F(ge=0,le=100);rain:float=F(ge=0,le=1000);wet_hours:float|None=F(None,ge=0,le=24)
@app.post("/api/risk")
def risk(body:Environment):return intelligence.risk(body.temperature,body.humidity,body.rain,body.wet_hours)
class Context(BaseModel):
    crop:str=F("",max_length=100);leaf_age:str=F("unknown",max_length=20);symptoms:str=F("unknown",max_length=20);water:str=F("unknown",max_length=20);spread:str=F("unknown",max_length=20);language:str=F("en",max_length=2);label:str|None=F(None,max_length=150)
@app.post("/api/assistant")
def assistant(body:Context):return intelligence.assistant(**body.model_dump())

class Credentials(BaseModel):
    email:str=F(min_length=5,max_length=254);password:str=F(min_length=10,max_length=128)
    @field_validator("email")
    @classmethod
    def clean(cls,v):
        v=v.strip().lower()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",v):raise ValueError("Invalid email address")
        return v
def set_session(response,s,user):
    token=db.new_session(s,user)
    response.set_cookie("phyto_session",token,httponly=True,secure=COOKIE_SECURE,samesite="strict",max_age=SESSION_HOURS*3600,path="/")
@app.post("/api/auth/register")
def register(body:Credentials,response:Response,s:Session=Depends(database)):
    user=db.User(email=body.email,password=db.password_hash(body.password))
    try:s.add(user);s.commit();s.refresh(user)
    except IntegrityError:s.rollback();raise HTTPException(409,"Account already exists.")
    set_session(response,s,user);return {"email":user.email,"role":user.role}
@app.post("/api/auth/login")
def login(body:Credentials,response:Response,s:Session=Depends(database)):
    user=s.scalar(select(db.User).where(db.User.email==body.email))
    if not user or not db.password_ok(body.password,user.password):raise HTTPException(401,"Invalid credentials.")
    set_session(response,s,user);return {"email":user.email,"role":user.role}
@app.get("/api/auth/me")
def me(user=Depends(require_user)):return {"email":user.email,"role":user.role}
@app.post("/api/auth/logout")
def logout(request:Request,response:Response,s:Session=Depends(database)):
    token=request.cookies.get("phyto_session")
    if token:s.execute(delete(db.LoginSession).where(db.LoginSession.token_hash==db.token_hash(token)));s.commit()
    response.delete_cookie("phyto_session",path="/");return {"ok":True}
@app.delete("/api/auth/account")
def delete_account(response:Response,user=Depends(require_user),s:Session=Depends(database)):
    s.delete(user);s.commit();response.delete_cookie("phyto_session",path="/");return {"ok":True}

class FieldInput(BaseModel):
    name:str=F(min_length=1,max_length=120);region:str=F("",max_length=120);notes:str=F("",max_length=2000)
class PlantInput(BaseModel):
    name:str=F(min_length=1,max_length=120);species:str=F(min_length=1,max_length=120);date_planted:str=F("",max_length=10);growth_stage:str=F("",max_length=80);region:str=F("",max_length=120);field_id:int|None=None
@app.get("/api/fields")
def fields(user=Depends(require_user),s:Session=Depends(database)):
    return [db.serial(x,"id name region notes") for x in s.scalars(select(db.Field).where(db.Field.user_id==user.id)).all()]
@app.post("/api/fields",status_code=201)
def create_field(body:FieldInput,user=Depends(require_user),s:Session=Depends(database)):
    x=db.Field(user_id=user.id,**body.model_dump());s.add(x);s.commit();return db.serial(x,"id name region notes")
@app.delete("/api/fields/{id}")
def remove_field(id:int,user=Depends(require_user),s:Session=Depends(database)):
    s.delete(owned(s,db.Field,id,user));s.commit();return {"ok":True}
@app.get("/api/plants")
def plants(user=Depends(require_user),s:Session=Depends(database)):
    return [db.serial(x,"id name species date_planted growth_stage region field_id created") for x in s.scalars(select(db.Plant).where(db.Plant.user_id==user.id).order_by(db.Plant.id.desc())).all()]
@app.post("/api/plants",status_code=201)
def create_plant(body:PlantInput,user=Depends(require_user),s:Session=Depends(database)):
    if body.field_id:owned(s,db.Field,body.field_id,user)
    if body.date_planted:
        try:datetime.strptime(body.date_planted,"%Y-%m-%d")
        except ValueError:raise HTTPException(400,"Planting date must be YYYY-MM-DD.")
    x=db.Plant(user_id=user.id,**body.model_dump());s.add(x);s.commit();return db.serial(x,"id name species date_planted growth_stage region field_id created")
@app.delete("/api/plants/{id}")
def remove_plant(id:int,user=Depends(require_user),s:Session=Depends(database)):
    s.delete(owned(s,db.Plant,id,user));s.commit();return {"ok":True}
def observation_row(x):
    return {**db.serial(x,"id plant_id recorded_at notes management followup area_percent area_method"),"has_photo":bool(x.photo),"diagnosis":json.loads(x.diagnosis_json)}
@app.get("/api/plants/{id}/observations")
def observations(id:int,user=Depends(require_user),s:Session=Depends(database)):
    owned(s,db.Plant,id,user);return [observation_row(x) for x in s.scalars(select(db.Observation).where(db.Observation.plant_id==id,db.Observation.user_id==user.id).order_by(db.Observation.recorded_at.desc())).all()]
@app.post("/api/plants/{id}/observations",status_code=201)
async def add_observation(id:int,notes:str=Form("",max_length=3000),management:str=Form("",max_length=3000),followup:str=Form("",max_length=10),retain_photo:bool=Form(False),diagnose_photo:bool=Form(False),image:UploadFile|None=File(None),user=Depends(require_user),s:Session=Depends(database)):
    plant=owned(s,db.Plant,id,user);photo=None;diagnosis={};area=None;method=""
    if followup:
        try:datetime.strptime(followup,"%Y-%m-%d")
        except ValueError:raise HTTPException(400,"Follow-up date must be YYYY-MM-DD.")
    if image:
        im=await image_file(image)
        if retain_photo:
            im.thumbnail((1100,1100));buf=io.BytesIO();im.save(buf,"JPEG",quality=82);photo=buf.getvalue()
        if diagnose_photo:
            crop=plant.species if plant.species in {v["crop"] for v in records().values()} else "unsupported"
            r=await run_in_threadpool(models.diagnostic,im,crop,True)
            diagnosis={k:v for k,v in r.items() if k not in ("attention",)}
            if r["status"] in {"candidate","uncertain"}:
                seg=await run_in_threadpool(models.segment,im)
                if seg.get("affected_percent") is not None:area=seg["affected_percent"];method=seg["method"][:100]
    x=db.Observation(user_id=user.id,plant_id=id,notes=notes,management=management,followup=followup,photo=photo,diagnosis_json=json.dumps(diagnosis),area_percent=area,area_method=method)
    s.add(x);s.commit();return observation_row(x)
@app.get("/api/observations/{id}/photo")
def observation_photo(id:int,user=Depends(require_user),s:Session=Depends(database)):
    x=owned(s,db.Observation,id,user)
    if not x.photo:raise HTTPException(404,"No retained photograph.")
    return Response(x.photo,media_type="image/jpeg")
@app.delete("/api/observations/{id}")
def remove_observation(id:int,user=Depends(require_user),s:Session=Depends(database)):
    s.delete(owned(s,db.Observation,id,user));s.commit();return {"ok":True}
@app.get("/api/plants/{id}/report")
def plant_report(id:int,user=Depends(require_user),s:Session=Depends(database)):
    p=owned(s,db.Plant,id,user);rows=s.scalars(select(db.Observation).where(db.Observation.plant_id==id,db.Observation.user_id==user.id).order_by(db.Observation.recorded_at)).all()
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from xml.sax.saxutils import escape
    output=io.BytesIO();styles=getSampleStyleSheet()
    story=[Paragraph("PHYTO AI | Plant health observation report",styles["Title"]),Paragraph(escape(p.name+" — "+p.species),styles["Heading2"])]
    for x in rows:
        story.extend([Spacer(1,12),Paragraph(escape(x.recorded_at.isoformat()+" UTC"),styles["Heading3"]),Paragraph(escape(x.notes or "No notes"),styles["BodyText"]),Paragraph("Management: "+escape(x.management),styles["BodyText"])])
        r=json.loads(x.diagnosis_json);best=(r.get("candidates") or [{}])[0]
        if best.get("disease"):story.append(Paragraph(escape("Preliminary candidate: "+best["disease"]+"; "+r.get("status","")),styles["BodyText"]))
        if x.area_percent is not None:story.append(Paragraph(f"Estimated affected image area: {x.area_percent:.2f}%",styles["BodyText"]))
    story.append(Paragraph("Preliminary decision support only; not a laboratory-confirmed diagnosis.",styles["BodyText"]))
    SimpleDocTemplate(output).build(story);return Response(output.getvalue(),media_type="application/pdf",headers={"Content-Disposition":f'attachment; filename="phyto-plant-{id}.pdf"'})
@app.post("/api/diagnostic-report")
async def diagnostic_report(image:UploadFile=File(...),crop:str|None=Form(None),confirm:bool=Form(False)):
    if crop and crop!="unsupported" and crop not in {v["crop"] for v in records().values()}:raise HTTPException(400,"Unsupported crop.")
    im=await image_file(image);r=await run_in_threadpool(models.diagnostic,im,crop,confirm)
    b=(r["candidates"] or [{}])[0]
    if not b: raise HTTPException(409,"Diagnostic report requires a genuine model candidate; use plant record report for observations.")
    buf=report_pdf({"date":datetime.now(timezone.utc).isoformat(),"crop":b.get("crop",crop or "Unknown"),"disease":b.get("disease","No supported prediction"),"confidence":b.get("score",0),"status":r["status"],"detail":r["diagnostic_notice"]})
    return Response(buf,media_type="application/pdf",headers={"Content-Disposition":'attachment; filename="phyto-diagnosis.pdf"'})
@app.get("/api/plants/{id}/qr")
def qr(id:int,user=Depends(require_user),s:Session=Depends(database)):
    p=owned(s,db.Plant,id,user)
    import qrcode
    im=qrcode.make(f"PHYTO AI plant identifier {p.id}");buf=io.BytesIO();im.save(buf,format="PNG")
    return Response(buf.getvalue(),media_type="image/png")
class FeedbackInput(BaseModel):message:str=F(min_length=3,max_length=2000)
@app.post("/api/feedback")
def feedback(body:FeedbackInput,user=Depends(require_user),s:Session=Depends(database)):
    s.add(db.Feedback(user_id=user.id,message=body.message));s.commit();return {"ok":True}
@app.get("/api/admin/feedback")
def review(user=Depends(require_admin),s:Session=Depends(database)):
    return [db.serial(x,"id message status created") for x in s.scalars(select(db.Feedback).order_by(db.Feedback.created.desc())).all()]
@app.patch("/api/admin/feedback/{id}")
def review_state(id:int,state:str=Query(pattern="^(pending|reviewed|resolved)$"),user=Depends(require_admin),s:Session=Depends(database)):
    x=s.get(db.Feedback,id)
    if not x:raise HTTPException(404,"Feedback not found.")
    x.status=state;s.commit();return {"ok":True}
class PublicReport(BaseModel):
    lat:float=F(ge=-90,le=90);lon:float=F(ge=-180,le=180);crop:str=F(min_length=1,max_length=120);symptom:str=F(min_length=1,max_length=160);consent:bool
@app.post("/api/observations/map")
def map_post(body:PublicReport,user=Depends(require_user),s:Session=Depends(database)):
    if not body.consent:raise HTTPException(400,"Explicit consent required.")
    # 0.5 degree cells instead of exact locations; user id is never returned publicly.
    s.add(db.ReportedObservation(user_id=user.id,lat=round(body.lat*2)/2,lon=round(body.lon*2)/2,crop=body.crop,symptom=body.symptom));s.commit();return {"ok":True}
@app.get("/api/observations/map")
def map_data(s:Session=Depends(database)):
    rows=s.scalars(select(db.ReportedObservation).order_by(db.ReportedObservation.created.desc()).limit(500)).all()
    # No underlying notes, email, individual time values or free-form symptom strings in public output.
    from collections import Counter
    groups=Counter((x.lat,x.lon,x.crop if x.crop in {v["crop"] for v in records().values()} else "Other") for x in rows)
    return {"notice":"Voluntary, unverified observations; approximate grid cells, not outbreak confirmation.","cells":[{"lat":a,"lon":b,"crop":c,"count":n} for (a,b,c),n in groups.items()]}
class SensorInput(BaseModel):
    temperature:float|None=F(None,ge=-40,le=80);humidity:float|None=F(None,ge=0,le=100);soil_moisture:float|None=F(None,ge=0,le=100);source:str=F(min_length=1,max_length=100)
@app.post("/api/plants/{id}/sensors")
def sensor_create(id:int,body:SensorInput,user=Depends(require_user),s:Session=Depends(database)):
    owned(s,db.Plant,id,user)
    if all(getattr(body,k) is None for k in ["temperature","humidity","soil_moisture"]):raise HTTPException(400,"Supply a measurement.")
    s.add(db.SensorReading(user_id=user.id,plant_id=id,**body.model_dump()));s.commit();return {"ok":True}
@app.get("/api/plants/{id}/sensors")
def sensor_list(id:int,user=Depends(require_user),s:Session=Depends(database)):
    owned(s,db.Plant,id,user)
    return [db.serial(x,"recorded_at temperature humidity soil_moisture source") for x in s.scalars(select(db.SensorReading).where(db.SensorReading.plant_id==id,db.SensorReading.user_id==user.id).order_by(db.SensorReading.recorded_at.desc()).limit(100)).all()]

app.mount("/samples",StaticFiles(directory=ROOT/"data"/"sample_images"),name="samples")
app.mount("/botanical",StaticFiles(directory=ROOT/"assets"/"images"),name="botanical")
if (EVALUATION_DIR/"test_images").exists():app.mount("/test-images",StaticFiles(directory=EVALUATION_DIR/"test_images"),name="test_images")
DIST=ROOT/"web"/"dist"
if (DIST/"assets").exists():app.mount("/assets",StaticFiles(directory=DIST/"assets"),name="frontend_assets")
@app.get("/{path:path}",include_in_schema=False)
def frontend(path:str):
    if path.startswith("api/"):raise HTTPException(404,"API route not found.")
    files={"manifest.webmanifest","sw.js","icon.svg"}
    if path in files and (DIST/path).is_file():return FileResponse(DIST/path)
    if (DIST/"index.html").is_file():return FileResponse(DIST/"index.html")
    return JSONResponse({"message":"PHYTO AI API online. Build the web frontend (npm ci && npm run build).","docs":"/docs"})
