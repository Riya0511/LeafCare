"""Real OpenCV operations; heuristics are explicitly not biological diagnoses."""
from io import BytesIO
import base64
import cv2
import numpy as np
from PIL import Image
from backend.preprocessing import read_image
from .config import MAX_UPLOAD,MAX_PIXELS

def decode(raw):
    if len(raw)>MAX_UPLOAD:raise ValueError("Choose a file smaller than 12 MB.")
    image=read_image(raw)
    if image.width*image.height>MAX_PIXELS:raise ValueError("Image exceeds 12 megapixels.")
    return image
def arr(im):
    return np.asarray(im.convert("RGB"))
def scaled(im,max_edge=1000):
    im=im.copy(); im.thumbnail((max_edge,max_edge),Image.Resampling.LANCZOS); return arr(im)
def data_uri(a,format="PNG"):
    if isinstance(a,np.ndarray):a=Image.fromarray(a.astype(np.uint8))
    b=BytesIO();a.save(b,format=format,**({"quality":83} if format=="JPEG" else {}))
    return "data:image/"+("jpeg" if format=="JPEG" else "png")+";base64,"+base64.b64encode(b.getvalue()).decode()
def color_candidate(x):
    hsv=cv2.cvtColor(x,cv2.COLOR_RGB2HSV)
    # A hue/saturation mask, not a trained leaf detector. Include yellow/green
    # candidate vegetation, then close small holes; background can be included.
    m=cv2.inRange(hsv,(19,35,25),(100,255,255))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,kernel)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    return m
def quality(im):
    x=scaled(im,512);h,w=x.shape[:2]
    gray=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    blur=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    exposure=float(gray.mean())
    dark=float(np.mean(gray<20)); bright=float(np.mean(gray>240))
    candidate=color_candidate(x)
    frac=float(np.mean(candidate>0))
    contours,_=cv2.findContours(candidate,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    sizable=sorted((c for c in contours if cv2.contourArea(c)>w*h*.015),key=cv2.contourArea,reverse=True)
    region=None
    if sizable:
        a,b,c,d=cv2.boundingRect(sizable[0]);region=[a/w,b/h,c/w,d/h]
    edge_density=float(np.mean(cv2.Canny(gray,70,150)>0))
    flags=[];hard=[]
    if min(im.size)<224:hard.append("Resolution below 224 pixels on the shorter side.")
    if exposure<30 or dark>.72:hard.append("Image is very dark. Improve lighting.")
    if exposure>229 or bright>.74:hard.append("Image appears severely overexposed.")
    if blur<18:hard.append("Low edge detail / possible severe blur. Retake a clear photo.")
    if frac<.035:flags.append("No strong green/yellow candidate region. Non-green or diseased leaves can also trigger this.")
    if len(sizable)>3:flags.append("Several separate candidate regions. Isolate one leaf.")
    if region and frac>.85:flags.append("The colour mask covers most of the frame. Background may be included.")
    if edge_density>.22:flags.append("Complex texture/background. Crop to one clearly visible leaf.")
    verdict="retake" if hard else "review" if flags else "ready"
    return {"width":im.width,"height":im.height,"sharpness":round(blur,2),"mean_luminance":round(exposure,2),
    "dark_fraction":round(dark,4),"bright_fraction":round(bright,4),"candidate_color_fraction":round(frac,4),
    "edge_density":round(edge_density,4),"candidate_regions":len(sizable),"region":region,"issues":hard+flags,
    "status":verdict,"method":"OpenCV image-quality and colour-candidate heuristics (not validated leaf, species or OOD detection)."}
def lab(im,op,threshold=50,contrast=1.0,zoom=1.0,channel="hue",scale_px=None,scale_mm=None):
    x=scaled(im); h,w=x.shape[:2]; gray=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    threshold=int(np.clip(threshold,0,255)); hist=[np.bincount(x[:,:,i].ravel(),minlength=256).reshape(32,8).sum(1).tolist() for i in range(3)]
    extra={"width":w,"height":h,"source_width":im.width,"source_height":im.height,"histogram":hist}
    desc="Original image. Display pixels may be downsampled; no lesion inference."
    result=x.copy()
    if op in ("red","green","blue"):
        i=["red","green","blue"].index(op);result=np.zeros_like(x);result[:,:,i]=x[:,:,i];desc=f"Actual {op.upper()} intensity channel."
    elif op=="hsv":
        hsv=cv2.cvtColor(x,cv2.COLOR_RGB2HSV);idx={"hue":0,"saturation":1,"value":2}[channel];v=hsv[:,:,idx]
        result=np.uint8(v.astype(float)*255/179) if idx==0 else v;desc=f"Computed HSV {channel} channel (grayscale)."
    elif op=="contrast":
        result=np.clip((x.astype(float)-127.5)*contrast+127.5,0,255).astype(np.uint8);desc="Linear intensity contrast transform."
    elif op=="edges":
        result=cv2.Canny(gray,max(1,threshold),min(255,max(2,threshold*2)));desc="Canny edge response; edges are not disease boundaries."
    elif op=="threshold":
        result=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)[1];desc="Brightness threshold only; not a lesion mask."
    elif op in ("leaf","contours"):
        m=color_candidate(x); contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        result=cv2.bitwise_and(x,x,mask=m) if op=="leaf" else cv2.drawContours(x.copy(),contours,-1,(149,213,178),2)
        area=int(np.count_nonzero(m));extra.update(candidate_pixels=area,contours=len(contours))
        # Physical measurements refer only to this displayed colour mask and the user's scale; not a calibrated leaf/lesion measurement.
        if scale_px and scale_mm:
            ratio=scale_mm/scale_px
            extra["candidate_mm2"]=round(area*(im.width/w)*(im.height/h)*ratio**2,3)
        desc="Colour-selected candidate region, may omit damaged tissue or include background. Pixel count is not affected-leaf area."
    elif op=="magnify":
        z=max(1,min(6,zoom));cw,ch=max(1,int(w/z)),max(1,int(h/z));result=cv2.resize(x[(h-ch)//2:(h-ch)//2+ch,(w-cw)//2:(w-cw)//2+cw],(w,h),interpolation=cv2.INTER_CUBIC);desc="Center-crop magnification; interpolation cannot recover microscopic detail."
    elif op=="histogram":desc="Actual RGB intensity histogram; bins each cover 8 levels."
    return {"image":data_uri(result),"description":desc,**extra}
