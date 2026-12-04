"""PHYTO AI — real diagnostic inference and botanical education."""
import hashlib, json, uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from backend.paths import ROOT, MODELS, EVALUATION, DATA
from backend.preprocessing import read_image, resize_rgb, preprocess, quality_warnings, channels
from backend.disease_database import records, get_disease, healthy_class, samples
from backend import history
from backend.prediction import load_engine, ModelUnavailable, predict, artifact_info
from backend.gradcam import compute_gradcam, visualization
from frontend import hero, tissue, compare, scan_preview

st.set_page_config(page_title="PHYTO AI | Botanical Intelligence",page_icon="🌿",layout="wide",initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT/'frontend'/'styles.css').read_text()}</style>",unsafe_allow_html=True)
catalog=records()
crops=sorted({info["crop"] for info in catalog.values()})
PAGES=["Home","Scan a Leaf","Disease Encyclopedia","How AI Works","Model Performance","Diagnosis History","About the Project"]
if "page" not in st.session_state: st.session_state.page="Home"
if "owner" not in st.session_state: st.session_state.owner=uuid.uuid4().hex
if "input_revision" not in st.session_state: st.session_state.input_revision=0
if "result" not in st.session_state: st.session_state.result=None

def go(page): st.session_state.page=page
def reset_scan():
    st.session_state.input_revision+=1
    st.session_state.result=None
def title(kicker,heading,subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>',unsafe_allow_html=True)
    st.title(heading); st.caption(subtitle)
def display_label(label):
    d=catalog[label]; return f"{d['crop']} · {d['disease']}"
def page_footer():
    st.markdown('<div class="footerline">PHYTO AI &nbsp; / &nbsp; RESEARCH PROTOTYPE &nbsp; / &nbsp; GYAN GANGA INSTITUTE OF TECHNOLOGY AND SCIENCES</div>',unsafe_allow_html=True)
def signature():
    return tuple((p.name,p.stat().st_size,p.stat().st_mtime_ns) if p.exists() else (p.name,0,0) for p in [MODELS/"plant_disease_model.keras",MODELS/"class_names.json",MODELS/"manifest.json"])
@st.cache_resource(show_spinner=False)
def engine_cached(sig):
    return load_engine()
@st.cache_data(show_spinner=False)
def metadata_cached(sig):
    _,labels,meta=artifact_info()
    return labels,meta
def model_status():
    try:
        labels,meta=metadata_cached(signature())
        return meta,None
    except ModelUnavailable as exc:
        return None,str(exc)
def info_sections(d):
    st.markdown(f"**Category:** {d['category']} · **Causal agent:** {d['cause']}")
    tabs=st.tabs(["Symptoms","Conditions & spread","Impact","Management"])
    with tabs[0]: st.write(d["symptoms"])
    with tabs[1]:
        st.write("**Favouring conditions:**",d["conditions"])
        st.write("**Spread:**",d["spread"])
    with tabs[2]: st.write(d["impact"])
    with tabs[3]:
        st.write(d["management"]); st.write("**Prevention:**",d["prevention"])
    st.markdown(f"[Reference / further guidance]({d['source']})")
def recovery(d,uncertain=False):
    st.subheader("Your Plant's Recovery Plan")
    if uncertain:
        st.warning("Treat the predictions as hypotheses only. Retake the photo or seek confirmation before acting.")
    immediate="Continue normal care and inspect for changing symptoms." if d["category"]=="Healthy" else "Inspect other leaves and both surfaces; photograph changes; contact a local plant-health professional before treatment."
    cols=st.columns(3)
    for col,label,body in zip(cols,["01 · Immediate actions","02 · Disease management","03 · Prevention"],[immediate,d["management"],d["prevention"]]):
        with col:
            with st.container(border=True): st.markdown(f"**{label}**"); st.write(body)
    st.caption("Use chemical or biological controls only after confirming the problem, according to locally registered labels and qualified agricultural advice. No pesticide dosage is inferred from a photograph.")

# Persistent UI and navigation.
st.markdown('<div class="brand"><span class="mark">◈</span><div><div class="brandname">PHYTO AI</div><small>BOTANICAL INTELLIGENCE LABORATORY</small></div></div>',unsafe_allow_html=True)
with st.sidebar:
    st.markdown("### Display settings")
    light=st.toggle("Lightweight rendering",value=False,key="lightweight")
    presentation=st.toggle("Presentation mode",value=False,key="presentation")
    st.caption("Presentation mode enlarges key content. Lightweight mode disables decorative hero motion.")
    meta,error=model_status()
    if meta: st.success("Model artifacts verified")
    else: st.info("Demonstration mode · no trained weights")
    st.write("A preliminary research tool, not laboratory confirmation.")
if presentation:
    st.markdown("<style>[data-testid='stMainBlockContainer']{max-width:1480px}h1{font-size:3.5rem!important}p,li{font-size:1.12rem}.stCaption{font-size:1rem!important}.footerline{display:none}</style>",unsafe_allow_html=True)
st.radio("Navigation",PAGES,horizontal=True,key="page",label_visibility="collapsed")
st.divider()
page=st.session_state.page

if page=="Home":
    left,right=st.columns([1.05,1.15],vertical_alignment="center")
    with left:
        st.markdown('<span class="pill">PLANTVILLAGE × DEEP LEARNING</span>',unsafe_allow_html=True)
        st.markdown('<div class="herotext">Every leaf<br>tells a story.<br><span>Learn to read it.</span></div><div class="subtitle">See the symptoms. Discover the disease. Protect the plant.</div>',unsafe_allow_html=True)
        st.write("Capture. Analyse. Diagnose. Protect.")
        c1,c2=st.columns(2)
        c1.button("Scan a Leaf",type="primary",use_container_width=True,on_click=go,args=("Scan a Leaf",))
        c2.button("Explore the Science",use_container_width=True,on_click=go,args=("How AI Works",))
        if not meta: st.caption("Research demo ready · install trained artifacts to enable predictions.")
        else: st.caption("Trained model package detected and verified.")
    with right: hero(light)
    st.markdown('<div class="eyebrow">THE WORKFLOW</div>',unsafe_allow_html=True)
    for col,(n,heading,desc) in zip(st.columns(4),[
        ("01","Capture","Take or upload a clear photograph."),
        ("02","Analyse","Prepare RGB pixels for MobileNetV2."),
        ("03","Diagnose","Rank the 38 trained target classes."),
        ("04","Protect","Review guidance, limitations and next steps.")]):
        with col: st.markdown(f'<div class="step"><small>{n} / LAB PROCESS</small><br><b>{heading}</b><p>{desc}</p></div>',unsafe_allow_html=True)
    for col,label,value in zip(st.columns(4),["PlantVillage images","Target classes","Crops","Network"],["54,000+","38","14","MobileNetV2"]):
        col.metric(label,value)
    st.caption("Dataset scale is from the original PlantVillage project; it is not this application's measured accuracy.")
    st.link_button("PlantVillage dataset and paper","https://github.com/spMohanty/PlantVillage-Dataset")
elif page=="Scan a Leaf":
    title("01 / Diagnostic laboratory","Intelligent Leaf Diagnostic Laboratory","Acquire a specimen image, examine its pixels, and generate a preliminary AI assessment.")
    if not meta: st.warning("DEMONSTRATION MODE · no trained model installed. Image acquisition and preprocessing operate normally; real diagnosis and model attention are disabled.")
    elif meta: st.success("Model package verified. Inference runs locally on this server.")
    key=st.session_state.input_revision
    left,right=st.columns([1,1.08])
    im=None; file_data=None
    with left:
        with st.container(border=True):
            st.markdown("#### 01 · Acquire specimen")
            method=st.radio("Image source",["Upload image","Capture photo","Try sample"],horizontal=True,key=f"method_{key}")
            if method=="Upload image":
                f=st.file_uploader("Drop a leaf image or browse",type=["jpg","jpeg","png","webp"],key=f"upload_{key}")
                if f: file_data=f.getvalue()
            elif method=="Capture photo":
                f=st.camera_input("Take a sharp photo of the leaf",key=f"cam_{key}")
                if f: file_data=f.getvalue()
            else:
                available=[label for label in catalog if samples(label)]
                if available:
                    sample_label=st.selectbox("Genuine labelled specimen",available,format_func=display_label,key=f"sample_{key}")
                    refs=samples(sample_label)
                    sample=st.selectbox("Reference image",refs,format_func=lambda p:p.name,key=f"sample_file_{key}")
                    file_data=sample.read_bytes()
                    st.caption("Ground-truth dataset label shown for learning, not a model prediction.")
                else: st.info("No references installed. Run training/import_samples.py with a PlantVillage RGB directory.")
            if file_data:
                try: im=read_image(file_data)
                except ValueError as exc: st.error(str(exc))
            if im:
                st.write(f"Original: {im.width} × {im.height} pixels · RGB")
                if st.checkbox("Crop affected area",key=f"crop_on_{key}"):
                    x=st.slider("Horizontal crop (%)",0,100,(0,100),key=f"cx_{key}")
                    y=st.slider("Vertical crop (%)",0,100,(0,100),key=f"cy_{key}")
                    if x[1]-x[0]<5 or y[1]-y[0]<5:
                        st.warning("Crop is too small; enlarge it."); im=None
                    else: im=im.crop((int(im.width*x[0]/100),int(im.height*y[0]/100),max(1,int(im.width*x[1]/100)),max(1,int(im.height*y[1]/100))))
            expected=st.selectbox("Known crop (optional)",["Unknown / not sure"]+crops+["Other / unsupported"],key=f"expected_{key}")
            st.caption("Select the crop if known. A 38-class closed-set model cannot reliably recognize all other plants.")
            st.button("Reset laboratory",on_click=reset_scan,use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("#### 02 · Optical viewport")
            if im:
                st.image(im,caption="Selected image (not retained)",use_container_width=True)
                for issue in quality_warnings(im): st.warning(issue)
            else:
                st.markdown("<div style='height:220px;display:grid;place-items:center;border:1px dashed #40916c;border-radius:14px;color:#95d5b2;text-align:center'>AWAITING SPECIMEN<br>Upload, capture, or choose a sample.</div>",unsafe_allow_html=True)
            st.markdown("**Photograph guidance** · focus on one leaf, avoid glare, use adequate light, and minimize background clutter.")
    fingerprint=None
    if im:
        fingerprint=hashlib.sha256(im.tobytes()+str(im.size).encode()+expected.encode()+str(signature()).encode()).hexdigest()
    if st.session_state.result and st.session_state.result["fingerprint"]!=fingerprint:
        st.session_state.result=None
    threshold=st.slider("Uncertainty screening threshold (heuristic, not calibrated)",.50,.95,.70,.05,key=f"threshold_{key}")
    if st.button("Initiate AI Diagnosis",type="primary",disabled=im is None,use_container_width=True):
        result={"fingerprint":fingerprint,"image":im.copy(),"tensor":preprocess(im),"mode":"demo","quality":quality_warnings(im)}
        with st.status("Image acquisition",expanded=True) as status:
            st.write("01 · Validated image and converted to RGB.")
            scan_preview(im.resize((224,224)))
            st.write("02 · Resized to 224 × 224; scaled RGB to [-1, +1].")
            st.write("03 · Input tensor prepared:",result["tensor"].shape)
            if expected=="Other / unsupported":
                result["reason"]="Selected crop is outside the 38 target classes. Prediction withheld."
            elif not meta:
                result["reason"]="No trained model installed. No prediction or attention map generated."
            else:
                try:
                    engine=engine_cached(signature())
                    diag=predict(im,engine,None if expected=="Unknown / not sure" else expected,threshold)
                    result.update(diag); result["mode"]="real"
                    st.write("04 · MobileNetV2 feature extraction, global pooling, dense classification and softmax completed.")
                    try:
                        result["heat"]=compute_gradcam(engine[0],diag["tensor"],diag["ranked"][0]["index"])
                        st.write("05 · Actual positive Grad-CAM attention computed.")
                    except Exception as exc:
                        result["heat_error"]=str(exc)
                        st.write("05 · Grad-CAM unavailable for this prediction.")
                except Exception as exc:
                    result["reason"]="Inference failed: "+str(exc)
                    st.error(result["reason"])
            status.update(label="Acquisition and preprocessing complete" if result["mode"]=="demo" else "AI processing complete",state="complete",expanded=True)
        st.session_state.result=result
    result=st.session_state.result
    if result:
        st.divider()
        with st.expander("Inspect the actual preprocessing output",expanded=(result["mode"]=="demo")):
            st.markdown("#### RGB channels and tensor")
            for col,img,label in zip(st.columns(4),[resize_rgb(result["image"]).astype(np.uint8)]+channels(result["image"]),["Resized image","Red channel","Green channel","Blue channel"]):
                col.image(img,caption=label,use_container_width=True)
            t=result["tensor"]
            st.caption(f"Tensor shape {t.shape} · scaled min {t.min():.3f} · max {t.max():.3f} · float32")
        if result["mode"]=="demo":
            st.info(result["reason"])
            st.button("View labelled disease references",on_click=go,args=("Disease Encyclopedia",))
        else:
            best=result["ranked"][0]; d=get_disease(best["label"])
            # Re-evaluate the user-selected heuristic threshold on render.
            margin=best["score"]-result["ranked"][1]["score"]
            uncertain=best["score"]<threshold or margin<.12 or bool(result["quality"]) or result["mismatch"]
            title("03 / Preliminary report","Specimen assessment","Model scores reflect a closed-set classifier, not lab-confirmed disease probability.")
            l,r=st.columns([1.1,1])
            with l:
                modes=["Original image","Magnified view"]
                if "heat" in result: modes += ["AI attention heatmap","Heatmap overlay"]
                mode=st.radio("Visualisation",modes,horizontal=True)
                disp=result["image"]
                if mode=="Magnified view":
                    zoom=st.slider("Zoom",1.0,5.,2.,.25)
                    cx=st.slider("Horizontal position",0.,1.,.5,.05)
                    cy=st.slider("Vertical position",0.,1.,.5,.05)
                    w,h=disp.size; ww=max(1,int(w/zoom)); hh=max(1,int(h/zoom)); xx=int((w-ww)*cx); yy=int((h-hh)*cy)
                    disp=disp.crop((xx,yy,xx+ww,yy+hh))
                elif mode in ["AI attention heatmap","Heatmap overlay"]:
                    opacity=st.slider("Overlay intensity",0.1,.9,.45,.05) if mode=="Heatmap overlay" else .45
                    heatmap,overlay=visualization(disp,result["heat"],opacity)
                    disp=heatmap if mode=="AI attention heatmap" else overlay
                st.image(disp,use_container_width=True)
                st.caption("Grad-CAM highlights regions influencing the selected class; it does not prove lesions, pathogen identity, or severity.")
                if "heat_error" in result: st.caption("Attention map unavailable for this input.")
            with r:
                if uncertain: st.warning("UNCERTAIN SCREENING · Retake or seek expert confirmation.")
                elif d["category"]=="Healthy": st.success("HEALTHY TARGET CLASS")
                else: st.warning("POTENTIALLY AFFECTED TARGET CLASS")
                st.subheader(d["crop"]); st.markdown("### "+d["disease"])
                st.metric("Top model score",f"{best['score']:.1%}")
                # SVG circular score is derived only from real results.
                score=best["score"]; ring="#DDA15E" if uncertain or d["category"]!="Healthy" else "#95D5B2"
                st.markdown(f"""<svg width="122" height="122" viewBox="0 0 120 120" role="img" aria-label="Model score {score:.1%}"><circle cx="60" cy="60" r="49" fill="none" stroke="#244c37" stroke-width="11"/><circle cx="60" cy="60" r="49" fill="none" stroke="{ring}" stroke-width="11" stroke-linecap="round" stroke-dasharray="{score*307.876:.2f} 307.876" transform="rotate(-90 60 60)"/><text x="60" y="64" text-anchor="middle" fill="#f5f3e7" font-size="18" font-weight="bold">{score:.0%}</text></svg>""",unsafe_allow_html=True)
                if result["mismatch"]: st.error("Top result does not match your selected crop.")
                for issue in result["quality"]: st.caption(issue)
                st.markdown("**Top three hypotheses**")
                for rank in result["ranked"]:
                    st.write(f"{display_label(rank['label'])} · {rank['score']:.1%}")
                    st.progress(rank["score"])
            info_sections(d)
            st.subheader("Inside a leaf · educational illustration")
            st.caption("Rotatable 3D-projected schematic of generic leaf layers. It does not reconstruct the specimen or measure actual damage.")
            tissue(d["category"])
            recovery(d,uncertain)
            record={"date":datetime.now(timezone.utc).isoformat(timespec="seconds"),"crop":d["crop"],"disease":d["disease"],"confidence":best["score"],"status":"Uncertain" if uncertain else "Preliminary healthy" if d["category"]=="Healthy" else "Potential disease","detail":d["management"]+" | "+d["prevention"]}
            a,b=st.columns(2)
            if a.button("Save diagnosis metadata",use_container_width=True):
                rid=history.save(st.session_state.owner,record["crop"],record["disease"],record["confidence"],record["status"],record["detail"])
                st.success(f"Record #{rid} saved. The image was not retained.")
            b.download_button("Download PDF report",history.report_pdf(record),file_name="phyto_diagnosis.pdf",mime="application/pdf",use_container_width=True)
elif page=="Disease Encyclopedia":
    title("02 / Specimen library","Plant Disease Encyclopedia","Explore all 38 PlantVillage target classes by crop and condition.")
    a,b,c=st.columns([1.2,1,1])
    query=a.text_input("Search symptoms or diseases",placeholder="e.g. blight, yellow, mite")
    crop=b.selectbox("Crop",["All crops"]+crops)
    category=c.selectbox("Type",["All categories"]+sorted({d["category"] for d in catalog.values()}))
    matches=[label for label,d in catalog.items() if (crop=="All crops" or d["crop"]==crop) and (category=="All categories" or d["category"]==category) and query.casefold() in " ".join(d.values()).casefold()]
    st.caption(f"{len(matches)} target classes match")
    if matches:
        chosen=st.selectbox("Open a reference profile",matches,format_func=display_label)
        d=catalog[chosen]; a,b=st.columns([1,1.15])
        with a:
            st.markdown(f"### {d['crop']} · {d['disease']}")
            refs=samples(chosen); h=healthy_class(d["crop"]); h_refs=samples(h) if h else []
            if refs and h_refs and chosen!=h:
                compare(h_refs[0],refs[0])
            elif refs:
                st.image(str(refs[0]),caption="Genuine PlantVillage reference",use_container_width=True)
                if not h: st.caption("This crop has no healthy class in the original 38-class dataset.")
            else: st.warning("Reference images not installed. See the README to import genuine PlantVillage samples.")
            st.caption("Image credit: PlantVillage / Hughes & Salathé; Mohanty et al. See data/sample_images/provenance.json.")
        with b:
            st.markdown("#### Disease intelligence"); info_sections(d); recovery(d)
        if st.checkbox("Explore the educational tissue model",value=False):
            tissue(d["category"])
        st.divider()
        st.markdown("#### Matching class catalogue")
        for i in range(0,len(matches),3):
            for col,label in zip(st.columns(3),matches[i:i+3]):
                item=catalog[label]
                with col:
                    with st.container(border=True):
                        if samples(label): st.image(str(samples(label)[0]),use_container_width=True)
                        st.markdown(f"**{item['crop']}** · {item['disease']}")
                        st.caption(item["category"])
    else: st.info("No matching classes. Try a different filter.")
elif page=="How AI Works":
    title("03 / Behind the intelligence","How AI reads a leaf","Interact with each stage of the classification pipeline.")
    steps=["Image","RGB pixels","Convolution","MobileNetV2","Global pooling","Dense & softmax"]
    step=st.radio("Computational stage",steps,horizontal=True)
    explanations={
        "Image":"A photograph is decoded, EXIF orientation is corrected, and the RGB image is resized to 224 × 224.",
        "RGB pixels":"Each pixel contains red, green and blue intensities. The shared training and inference pipeline maps [0,255] to [-1,1].",
        "Convolution":"A kernel slides over a local neighborhood to compute weighted sums. Early layers can respond to edges and textures; deeper layers learn richer patterns.",
        "MobileNetV2":"Depthwise separable convolution and inverted residual blocks reduce computation. ImageNet weights supply transferable visual features.",
        "Global pooling":"Average each spatial feature map into a single feature; the final 7 × 7 × 1280 feature map becomes a 1280-value vector.",
        "Dense & softmax":"A 128-unit dense head classifies features; softmax produces nonnegative scores summing to one over the 38 classes. They are not guaranteed calibrated."
    }
    st.markdown(f"### {step}")
    st.write(explanations[step])
    available=[x for x in catalog if samples(x)]
    if available:
        ref=st.selectbox("Choose a genuine reference to inspect",available,format_func=display_label,index=next((i for i,x in enumerate(available) if x=="Tomato___Early_blight"),0))
        im=read_image(samples(ref)[0].read_bytes())
    else:
        f=st.file_uploader("Upload a leaf for the pixel demonstration",type=["jpg","jpeg","png","webp"])
        im=None
        if f:
            try: im=read_image(f.getvalue())
            except ValueError as exc: st.error(str(exc))
    if im:
        if step=="Image": st.image(im,width=320)
        elif step=="RGB pixels":
            for col,img,lab in zip(st.columns(4),[resize_rgb(im).astype(np.uint8)]+channels(im),["RGB","R","G","B"]):
                col.image(img,caption=lab,use_container_width=True)
            st.write("Real tensor values (first five pixels, RGB):",preprocess(im)[0,0,:5,:])
        elif step=="Convolution":
            gray=resize_rgb(im).mean(axis=2)
            kernel_name=st.radio("Example kernel",["Horizontal edges","Vertical edges","Sharpen"],horizontal=True)
            kernel={"Horizontal edges":[[-1,-2,-1],[0,0,0],[1,2,1]],"Vertical edges":[[-1,0,1],[-2,0,2],[-1,0,1]],"Sharpen":[[0,-1,0],[-1,5,-1],[0,-1,0]]}[kernel_name]
            import cv2
            out=cv2.filter2D(gray,-1,np.asarray(kernel,dtype=np.float32))
            out=(out-out.min())/(out.max()-out.min()+1e-6)
            l,r=st.columns(2); l.image(gray.clip(0,255).astype(np.uint8),caption="Grayscale input",use_container_width=True); r.image((out*255).astype(np.uint8),caption="Calculated convolution output",use_container_width=True)
            st.write("Kernel weights:",np.asarray(kernel)); st.caption("Educational hand-selected kernel; not claimed as a trained CNN feature map.")
        elif step in ["MobileNetV2","Global pooling","Dense & softmax"]:
            if meta:
                try:
                    import tensorflow as tf
                    model,labels,_=engine_cached(signature())
                    if step=="MobileNetV2":
                        m=tf.keras.Model(model.inputs,model.get_layer("out_relu").output)
                        fm=np.asarray(m(preprocess(im),training=False))[0]
                        idx=st.slider("Feature map channel",0,fm.shape[-1]-1,0)
                        x=fm[:,:,idx]; x=(x-x.min())/(x.max()-x.min()+1e-6)
                        st.image(x,width=280,caption=f"Actual 7×7 activation, channel {idx}",clamp=True)
                    elif step=="Global pooling":
                        m=tf.keras.Model(model.inputs,model.get_layer("global_average_pool").output)
                        v=np.asarray(m(preprocess(im),training=False))[0]
                        st.bar_chart(pd.DataFrame({"Feature values":v[:40]})); st.caption(f"First 40 of {len(v)} actual pooled features.")
                    else:
                        scores=np.asarray(model(preprocess(im),training=False))[0]
                        st.bar_chart(pd.DataFrame({"Class score":scores},index=[display_label(x) for x in labels]).sort_values("Class score",ascending=False).head(10))
                except Exception as exc: st.warning(f"Actual model visualisation unavailable: {exc}")
            else: st.info("Install trained artifacts to view actual learned activations and scores.")
    st.markdown("#### Network structure")
    st.graphviz_chart('''digraph AI { graph [rankdir=LR bgcolor="transparent"]; node [shape=box style="rounded,filled" color="#40916c" fillcolor="#1b4332" fontcolor="#f5f3e7"]; edge [color="#95d5b2"]; "RGB 224×224×3" -> "MobileNetV2" -> "7×7×1280 features" -> "Global pooling" -> "Dense 128" -> "Softmax 38"; }''',use_container_width=True)
    st.caption("The diagram shows the requested architecture, not a measured activity trace. Inference and training use the same normalization.")
    st.markdown("[TensorFlow MobileNetV2 preprocessing documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/mobilenet_v2/preprocess_input) · [Transfer learning guide](https://www.tensorflow.org/tutorials/images/transfer_learning)")
elif page=="Model Performance":
    title("04 / Research evaluation","AI Model Performance","Measured results only, linked to the exact trained model.")
    p=EVALUATION/"metrics.json"
    metrics=None
    if meta and p.exists():
        try:
            candidate=json.loads(p.read_text())
            if candidate["model_sha256"]==meta["model_sha256"]: metrics=candidate
        except (KeyError,ValueError,OSError): pass
    if not metrics:
        st.info("Training and evaluation results are not installed (or do not match the installed model). No accuracy, precision, recall or F1 score will be fabricated.")
        for col,label in zip(st.columns(4),["Test accuracy","Macro precision","Macro recall","Macro F1"]): col.metric(label,"—")
        st.markdown("**Training path:** open training/model_training.ipynb in Google Colab or run the training script with PlantVillage RGB folders. The dashboard will load the exported results after installation.")
    else:
        for col,key,label in zip(st.columns(4),["test_accuracy","precision_macro","recall_macro","f1_macro"],["Test accuracy","Macro precision","Macro recall","Macro F1"]): col.metric(label,f"{metrics[key]:.2%}")
        st.caption(metrics["limitations"])
        if (EVALUATION/"training_history.csv").exists():
            df=pd.read_csv(EVALUATION/"training_history.csv").set_index("epoch")
            a,b=st.columns(2)
            a.markdown("**Accuracy by epoch**"); a.line_chart(df[["accuracy","val_accuracy"]])
            b.markdown("**Loss by epoch**"); b.line_chart(df[["loss","val_loss"]])
        import plotly.express as px
        names=metrics["classes"]
        st.subheader("Test confusion matrix")
        cm=np.asarray(metrics["confusion_matrix"])
        fig=px.imshow(cm,x=[str(i+1) for i in range(len(names))],y=[str(i+1) for i in range(len(names))],color_continuous_scale="Greens",labels={"x":"Predicted class","y":"True class","color":"Test images"},aspect="auto")
        fig.update_layout(height=650,template="plotly_dark",paper_bgcolor="#081c15",plot_bgcolor="#081c15")
        st.plotly_chart(fig,use_container_width=True)
        report=pd.DataFrame(metrics["class_report"]).T; report.insert(0,"class index",range(1,len(report)+1)); report.index=[display_label(x) for x in report.index]
        st.subheader("Class-wise performance"); st.dataframe(report,use_container_width=True)
        st.subheader("Dataset distribution and split")
        dist=pd.DataFrame(metrics["distribution"]).T
        dist.index=[display_label(x) for x in dist.index]; st.bar_chart(dist); st.write(metrics["split_counts"])
        st.download_button("Download actual evaluation metrics",p.read_bytes(),file_name="metrics.json",mime="application/json")
    with st.expander("What do these metrics mean?",expanded=True):
        st.write("**Accuracy:** fraction of test photos classified correctly.")
        st.write("**Precision:** among predictions for a class, the fraction that are correct. **Recall:** among real members of that class, the fraction retrieved.")
        st.write("**Macro F1:** arithmetic mean of class-level harmonic means of precision and recall. Equal class weighting highlights rare-class performance.")
        st.write("**Confusion matrix:** actual classes are rows and predicted classes are columns. The diagonal records correct classifications.")
elif page=="Diagnosis History":
    title("05 / Records","Diagnosis History","Metadata only; upload images are never permanently saved.")
    with st.expander("Access your saved history"):
        st.code(st.session_state.owner,language=None)
        st.caption("Keep this private recovery key to reopen your records on a later session. Anyone who knows it can access those records on this server.")
        restore=st.text_input("Restore using an existing history key",type="password")
        if st.button("Restore history"):
            try:
                key=uuid.UUID(restore).hex
                st.session_state.owner=key; st.success("History key restored.")
            except ValueError: st.error("Invalid recovery key.")
    rows=history.read(st.session_state.owner)
    search=st.text_input("Search records",placeholder="crop or disease")
    statuses=["All"]+sorted({r["status"] for r in rows})
    filter_status=st.selectbox("Filter status",statuses)
    choices=[r for r in rows if search.casefold() in (r["crop"]+" "+r["disease"]).casefold() and (filter_status=="All" or r["status"]==filter_status)]
    if choices:
        st.dataframe(pd.DataFrame(choices).drop(columns="detail"),use_container_width=True,hide_index=True)
        record=st.selectbox("Select record",choices,format_func=lambda x:f"#{x['id']} · {x['crop']} · {x['disease']}")
        a,b=st.columns(2)
        a.download_button("Download selected PDF",history.report_pdf(record),file_name=f"phyto_record_{record['id']}.pdf",mime="application/pdf",use_container_width=True)
        if b.checkbox("Confirm record deletion") and b.button("Delete selected record",type="secondary"):
            history.delete(st.session_state.owner,record["id"]); st.rerun()
        st.download_button("Export filtered metadata CSV",pd.DataFrame(choices).to_csv(index=False),file_name="phyto_history.csv",mime="text/csv")
    else: st.info("No matching records yet. Save metadata from a completed real diagnosis.")
elif page=="About the Project":
    title("06 / Engineering project","Plant Disease Detection Using Deep Learning","Major Project · CSE (AI & ML)")
    a,b=st.columns([1.4,1])
    with a:
        st.markdown("### Gyan Ganga Institute of Technology and Sciences, Jabalpur")
        st.write("Department of Computer Science & Engineering (AIML)")
        st.write("**Presented by:** Riya Jain")
        st.write("**Enrollment No.:** 0206AL231108")
        st.write("**Under the guidance of:** Prof. Amit Sahu")
        st.write("**B.Tech CSE (AIML) · 7th Semester · Batch 2023–2027**")
    with b:
        with st.container(border=True):
            st.markdown("#### Project objectives")
            st.write("Early leaf-image screening, accessible plant disease education, transparent CNN architecture, and a reproducible evaluation workflow.")
            st.write("Future scope: field-image validation, mobile offline inference, new crops and lesion severity estimation.")
    st.markdown("#### Methodology"); st.write("Capture → shared RGB preprocessing → MobileNetV2 ImageNet transfer learning → global average pooling → dense layer → 38-way softmax → disease information and preliminary guidance.")
    st.markdown("#### Scope and limitations")
    st.write("PlantVillage photos are often collected under controlled conditions. Field backgrounds, lighting, multiple diseases, nutrient deficiencies, unknown crops and unseen pathogens can cause incorrect results. Softmax can be overconfident on unfamiliar images. A low score or image-quality issue can flag uncertainty, but absence of a warning does not prove reliability.")
    st.write("Grad-CAM displays model attention, not symptom segmentation. The disease tissue model is an educational schematic, not a reconstruction of the uploaded plant.")
    st.write("No untrained model, made-up diagnosis or example evaluation metrics are shipped. Model weights must be generated or supplied using the compatible training pipeline.")
    st.link_button("Original PlantVillage project","https://github.com/spMohanty/PlantVillage-Dataset")
page_footer()
