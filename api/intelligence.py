"""Evidence-linked contextual advice and environmental factor screening."""
from datetime import datetime,timezone
import json, urllib.parse, urllib.request
from functools import lru_cache
from backend.disease_database import records

SOURCES={
"late":"https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/late-blight",
"early":"https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/early-blight-in-tomato-and-potato",
"powdery":"https://extension.umn.edu/plant-diseases/powdery-mildew-flower-garden",
"nutrition":"https://www.extension.purdue.edu/extmedia/HO/HO-155-W.pdf",
"weather":"https://open-meteo.com/en/docs",
}
def risk(temp,humidity,rain,wet_hours=None):
    # Descriptive factor screen only, no epidemiological probabilities/threshold classes.
    return {"method":"Environmental factor screening — not a disease forecast or confirmed infection.",
            "input":{"temperature_c":temp,"humidity_percent":humidity,"rain_mm":rain,"leaf_wetness_hours":wet_hours},
            "factors":[
              {"disease":"Early blight (tomato/potato)","finding":"Wet weather, heavy dew or relative humidity ≥90% described as conducive." if humidity>=90 or rain>0 or (wet_hours or 0)>0 else "No rain/leaf wetness indicated and humidity below 90%; infection cannot be ruled out.",
              "source":SOURCES["early"],"action":"Scout lower/older leaves, use crop-appropriate sanitation; confirm symptoms with extension."},
              {"disease":"Late blight (tomato/potato)","finding":"Rain or reported leaf wetness is relevant; cool wet conditions favour spread." if rain>0 or (wet_hours or 0)>0 else "No wetness supplied; cool/wet weather and local pathogen presence still need assessment.",
              "source":SOURCES["late"],"action":"Inspect foliage, especially where dew persists. Seek local guidance promptly if suspected."}],
            "limitation":"Weather represents air/grid conditions; leaf wetness, host susceptibility, pathogen presence and local disease history are essential. No validated locally calibrated risk model is supplied."}
@lru_cache(maxsize=64)
def _weather(lat,lon,slot):
    url="https://api.open-meteo.com/v1/forecast?"+urllib.parse.urlencode({
      "latitude":lat,"longitude":lon,"current":"temperature_2m,relative_humidity_2m,precipitation",
      "hourly":"temperature_2m,relative_humidity_2m,precipitation","past_days":1,"forecast_days":2,"timezone":"auto"})
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"PHYTO AI 3.0"}),timeout=8) as r:
        j=json.loads(r.read(600000))
    cur=j["current"];return {"source":"Open-Meteo forecast API", "source_url":SOURCES["weather"],"fetched_at":datetime.now(timezone.utc).isoformat(),
      "timezone":j.get("timezone"),"current":cur,"hourly":j.get("hourly",{}),
      "screen":risk(float(cur["temperature_2m"]),float(cur["relative_humidity_2m"]),float(cur["precipitation"]))}
def weather(lat,lon):
    # Round voluntarily supplied coordinates; never infer precise location.
    return _weather(round(lat,2),round(lon,2),int(datetime.now(timezone.utc).timestamp()//900))
DEFICIENCIES=[
 ("Nitrogen","Older leaves often become generally pale/yellow; growth may be reduced.","पुरानी पत्तियों में सामान्य पीलापन और कम वृद्धि हो सकती है।"),
 ("Phosphorus","Stunted growth; sometimes dark green or purple coloration, depending on crop.","वृद्धि धीमी और कुछ फसलों में बैंगनी रंग हो सकता है।"),
 ("Potassium","Older leaf margins may yellow or scorch.","पुरानी पत्तियों के किनारे पीले या सूखे हो सकते हैं।"),
 ("Magnesium","Interveinal yellowing often starts on older leaves.","पुरानी पत्तियों की शिराओं के बीच पीलापन हो सकता है।"),
 ("Iron","Interveinal yellowing commonly starts on young leaves.","नई पत्तियों की शिराओं के बीच पीलापन हो सकता है।"),
 ("Calcium","Young tissues may be distorted or damaged; distribution differs by crop.","नई पत्तियों में विकृति या क्षति हो सकती है।")]
def assistant(crop,leaf_age,symptoms,water,spread,language="en",label=None):
    hindi=language=="hi"; observations=[]
    relevant=[]
    if label and label in records():
        item=records()[label]; relevant.append({"title":item["disease"],"detail":item["symptoms"],"management":item["management"],"source":item["source"],"origin":"Model candidate supplied by user; unconfirmed"})
    symptom_terms={"spots":["spot","lesion","blight","rust"],"yellow":["yellow","chlorosis"],"curl":["curl","distort"],"powder":["powder","white"],"wilting":["wilt","dieback"]}
    terms=symptom_terms.get(symptoms,[])
    if crop and terms:
        for key,item in records().items():
            if item["crop"]==crop and item["category"]!="Healthy" and any(t in (item["disease"]+" "+item["symptoms"]).lower() for t in terms):
                if key!=label:relevant.append({"title":item["disease"],"detail":item["symptoms"],"management":item["management"],"source":item["source"],"origin":"Symptom overlap, not a prediction"})
    if symptoms=="yellow":
        for name,description,translation in DEFICIENCIES:
            if (leaf_age=="young" and name in {"Iron","Calcium"}) or (leaf_age=="old" and name in {"Nitrogen","Magnesium","Potassium"}) or leaf_age=="unknown":
                relevant.append({"title":name+" deficiency","detail":translation if hindi else description,"source":SOURCES["nutrition"],"origin":"Possible noninfectious disorder; needs soil/tissue/context testing"})
    if water=="excess" or water=="dry":
        observations.append("सिंचाई, जल निकास और मिट्टी की नमी जाँचें।" if hindi else "Inspect watering, drainage and soil moisture; symptoms may also reflect water stress.")
    if spread=="rapid": observations.append("तेजी से फैलते लक्षणों पर स्थानीय कृषि विशेषज्ञ से संपर्क करें।" if hindi else "Rapidly spreading symptoms warrant timely agricultural expert review.")
    if not relevant:observations.append("अलग-अलग कोणों से फोटो लें और पत्ती की उम्र व परिस्थितियाँ दर्ज करें।" if hindi else "Document both sides of affected leaves and record age, conditions and spread before narrowing causes.")
    return {"heading":"प्रारंभिक पौध स्वास्थ्य सहायता" if hindi else "Preliminary plant health guidance",
      "questions":["पुरानी या नई पत्तियाँ?","सिंचाई कितनी है?","क्या लक्षण फैल रहे हैं?"] if hindi else ["Older or younger leaves?","How often is the plant watered?","Are symptoms spreading or present on neighboring plants?"],
      "possibilities":relevant[:8],"actions":observations+["सटीक पहचान के लिए स्थानीय विशेषज्ञ से पुष्टि करें। बिना पुष्टि कोई रसायन न डालें।" if hindi else "Confirm the cause with local extension or a plant clinic before treatment. Do not apply chemicals based solely on image screening."],
      "notice":"यह नियम-आधारित सहायता है, निश्चित निदान नहीं।" if hindi else "This is an evidence-linked rule-based assistant, not a diagnosis or a generative AI clinician."}
