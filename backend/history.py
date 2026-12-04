"""Metadata-only, per-user session ownership on shared deployments."""
import sqlite3
from datetime import datetime, timezone
from .paths import ROOT
DB = ROOT / "database" / "diagnoses.db"

def connect(path=DB):
    path.parent.mkdir(parents=True,exist_ok=True)
    conn = sqlite3.connect(path,timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS records
        (id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL, date TEXT NOT NULL,
         crop TEXT, disease TEXT, confidence REAL, status TEXT, detail TEXT)""")
    return conn

def save(owner,crop,disease,confidence,status,detail="",path=DB):
    with connect(path) as conn:
        cur=conn.execute("INSERT INTO records(owner,date,crop,disease,confidence,status,detail) VALUES (?,?,?,?,?,?,?)",
                         (owner,datetime.now(timezone.utc).isoformat(timespec="seconds"),crop,disease,float(confidence),status,detail))
        return cur.lastrowid

def read(owner,path=DB):
    with connect(path) as conn:
        return [dict(row) for row in conn.execute("SELECT id,date,crop,disease,confidence,status,detail FROM records WHERE owner=? ORDER BY id DESC",(owner,))]

def delete(owner,record_id,path=DB):
    with connect(path) as conn:
        conn.execute("DELETE FROM records WHERE owner=? AND id=?",(owner,record_id))

def report_pdf(record):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.colors import HexColor
    from io import BytesIO
    from xml.sax.saxutils import escape
    output=BytesIO()
    styles=getSampleStyleSheet()
    styles["Title"].textColor=HexColor("#1B4332")
    story=[Paragraph("PHYTO AI | Preliminary leaf assessment",styles["Title"]),Spacer(1,16)]
    for key in ("date","crop","disease","confidence","status","detail"):
        value=record.get(key,"")
        if key=="confidence": value=f"{float(value):.1%} (model score; not calibrated probability)"
        story.append(Paragraph(f"<b>{escape(key.title())}:</b> {escape(str(value))}",styles["BodyText"]))
        story.append(Spacer(1,8))
    story.append(Paragraph("Image-based screening cannot establish a definitive diagnosis. Consult a qualified local agricultural expert and use only locally approved treatment labels.",styles["BodyText"]))
    SimpleDocTemplate(output).build(story)
    return output.getvalue()
