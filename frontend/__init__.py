from pathlib import Path
import base64, html, json
import streamlit.components.v1 as components
from backend.paths import ROOT

FRONT=ROOT/"frontend"
def image_uri(path):
    path=Path(path); suffix=path.suffix.lower()
    mime={".jpg":"jpeg",".jpeg":"jpeg",".png":"png",".webp":"webp"}.get(suffix,"jpeg")
    return f"data:image/{mime};base64,"+base64.b64encode(path.read_bytes()).decode()
def hero(lightweight=False):
    image=ROOT/"assets"/"images"/"hero.png"
    if image.exists():
        leaf=f'<img class="leaf" src="{image_uri(image)}" alt="Decorative botanical leaf specimen">'
    else: leaf=(FRONT/"leaf.svg").read_text()
    markup=(FRONT/"hero.html").read_text().replace("__LEAF__",leaf).replace("__LIGHTWEIGHT__",str(lightweight).lower())
    components.html(markup,height=424,scrolling=False)
def tissue(category):
    page=(FRONT/"visualization.html").read_text().replace("__CATEGORY__",json.dumps(category)).replace("__JS__",(FRONT/"visualization.js").read_text())
    components.html(page,height=405,scrolling=True)
def compare(healthy, diseased):
    left,right=image_uri(healthy),image_uri(diseased)
    page=f"""<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"></head><body style="margin:0;background:#081c15;color:#f5f3e7;font:12px system-ui"><div style="height:295px;position:relative;border-radius:14px;overflow:hidden;border:1px solid #40916c">
      <img alt="Diseased reference" src="{right}" style="position:absolute;width:100%;height:100%;object-fit:contain">
      <img alt="Healthy reference" id="left" src="{left}" style="background:#081c15;position:absolute;width:100%;height:100%;object-fit:contain;clip-path:inset(0 50% 0 0)">
      <div id="bar" style="position:absolute;left:50%;top:0;bottom:0;background:#95d5b2;width:3px"></div>
      <div style="position:absolute;top:8px;left:10px;padding:7px;background:#081c15cc">HEALTHY</div><div style="position:absolute;top:8px;right:10px;padding:7px;background:#081c15cc">DISEASED</div></div>
      <input aria-label="Slide reference comparison" type="range" min="0" max="100" value="50" style="width:98%;accent-color:#95d5b2" oninput="document.getElementById('left').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)';document.getElementById('bar').style.left=this.value+'%'">
      <p>Drag to compare separate genuine dataset photographs. They are not before/after images of the same leaf.</p></body></html>"""
    components.html(page,height=380)
def scan_preview(image):
    from io import BytesIO
    buf=BytesIO(); image.save(buf,format="JPEG",quality=80)
    src=base64.b64encode(buf.getvalue()).decode()
    components.html(f"""<style>body{{margin:0;background:#081c15}}.scan{{height:240px;position:relative;overflow:hidden;border:1px solid #40916c;border-radius:14px;display:grid;place-items:center}}img{{height:240px;max-width:100%;object-fit:contain}}i{{position:absolute;height:2px;left:0;right:0;box-shadow:0 0 15px #95d5b2;background:#95d5b2;animation:s 2.2s ease-in-out infinite}}@keyframes s{{0%,100%{{top:0}}50%{{top:100%}}}}@media(prefers-reduced-motion:reduce){{i{{animation:none;top:50%}}}}</style><div class="scan"><img src="data:image/jpeg;base64,{src}" alt="Image acquisition"><i></i></div>""",height=245)
