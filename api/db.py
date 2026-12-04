"""Versioned, portable SQLAlchemy storage; no user images retained by default."""
from datetime import datetime,timezone,timedelta
import hashlib,secrets,hmac,base64
from sqlalchemy import create_engine, String, Text, Integer, Float, Boolean, LargeBinary, ForeignKey, DateTime, select, delete
from sqlalchemy.orm import DeclarativeBase,Mapped,mapped_column,Session
from sqlalchemy import event
from .config import DB_URL,SESSION_HOURS

engine=create_engine(DB_URL, pool_pre_ping=True,connect_args={"check_same_thread":False,"timeout":20} if DB_URL.startswith("sqlite") else {})
if DB_URL.startswith("sqlite"):
    @event.listens_for(engine,"connect")
    def _sqlite(dbapi,_):
        cur=dbapi.cursor();cur.execute("PRAGMA foreign_keys=ON");cur.execute("PRAGMA journal_mode=WAL");cur.close()
def now(): return datetime.now(timezone.utc).replace(tzinfo=None)
class Base(DeclarativeBase): pass
class SchemaVersion(Base):
    __tablename__="schema_versions"
    version:Mapped[int]=mapped_column(Integer,primary_key=True)
    applied:Mapped[datetime]=mapped_column(DateTime,default=now)
class User(Base):
    __tablename__="users"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    email:Mapped[str]=mapped_column(String(254),unique=True,index=True)
    password:Mapped[str]=mapped_column(String(256))
    role:Mapped[str]=mapped_column(String(20),default="user")
    created:Mapped[datetime]=mapped_column(DateTime,default=now)
class LoginSession(Base):
    __tablename__="sessions"
    token_hash:Mapped[str]=mapped_column(String(64),primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    expires:Mapped[datetime]=mapped_column(DateTime)
class Field(Base):
    __tablename__="fields"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    name:Mapped[str]=mapped_column(String(120))
    region:Mapped[str]=mapped_column(String(120),default="")
    notes:Mapped[str]=mapped_column(Text,default="")
class Plant(Base):
    __tablename__="plants"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    field_id:Mapped[int|None]=mapped_column(ForeignKey("fields.id",ondelete="SET NULL"),nullable=True)
    name:Mapped[str]=mapped_column(String(120))
    species:Mapped[str]=mapped_column(String(120))
    date_planted:Mapped[str]=mapped_column(String(10),default="")
    growth_stage:Mapped[str]=mapped_column(String(80),default="")
    region:Mapped[str]=mapped_column(String(120),default="")
    created:Mapped[datetime]=mapped_column(DateTime,default=now)
class Observation(Base):
    __tablename__="observations"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    plant_id:Mapped[int]=mapped_column(ForeignKey("plants.id",ondelete="CASCADE"),index=True)
    recorded_at:Mapped[datetime]=mapped_column(DateTime,default=now)
    notes:Mapped[str]=mapped_column(Text,default="")
    management:Mapped[str]=mapped_column(Text,default="")
    diagnosis_json:Mapped[str]=mapped_column(Text,default="{}")
    followup:Mapped[str]=mapped_column(String(10),default="")
    photo:Mapped[bytes|None]=mapped_column(LargeBinary,nullable=True)
    area_percent:Mapped[float|None]=mapped_column(Float,nullable=True)
    area_method:Mapped[str]=mapped_column(String(100),default="")
class Feedback(Base):
    __tablename__="feedback"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    message:Mapped[str]=mapped_column(Text)
    created:Mapped[datetime]=mapped_column(DateTime,default=now)
    status:Mapped[str]=mapped_column(String(20),default="pending")
class ReportedObservation(Base):
    __tablename__="reported_observations"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    lat:Mapped[float]=mapped_column(Float)
    lon:Mapped[float]=mapped_column(Float)
    crop:Mapped[str]=mapped_column(String(120))
    symptom:Mapped[str]=mapped_column(String(160))
    created:Mapped[datetime]=mapped_column(DateTime,default=now)
class SensorReading(Base):
    __tablename__="sensor_readings"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey("users.id",ondelete="CASCADE"),index=True)
    plant_id:Mapped[int]=mapped_column(ForeignKey("plants.id",ondelete="CASCADE"),index=True)
    temperature:Mapped[float|None]=mapped_column(Float,nullable=True)
    humidity:Mapped[float|None]=mapped_column(Float,nullable=True)
    soil_moisture:Mapped[float|None]=mapped_column(Float,nullable=True)
    source:Mapped[str]=mapped_column(String(100))
    recorded_at:Mapped[datetime]=mapped_column(DateTime,default=now)

def migrate():
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        if not db.get(SchemaVersion,1):
            db.add(SchemaVersion(version=1));db.commit()

def password_hash(password,salt=None):
    salt=salt or secrets.token_bytes(16)
    digest=hashlib.pbkdf2_hmac("sha256",password.encode(),salt,600_000)
    return "pbkdf2_sha256$600000$"+base64.b64encode(salt).decode()+"$"+base64.b64encode(digest).decode()
def password_ok(password,encoded):
    try:
        algo,rounds,salt,digest=encoded.split("$")
        if algo!="pbkdf2_sha256" or rounds!="600000": return False
        return hmac.compare_digest(password_hash(password,base64.b64decode(salt)),encoded)
    except (ValueError,TypeError):return False
def token_hash(token):return hashlib.sha256(token.encode()).hexdigest()
def new_session(db,user):
    db.execute(delete(LoginSession).where(LoginSession.expires<now()))
    token=secrets.token_urlsafe(32)
    db.add(LoginSession(token_hash=token_hash(token),user_id=user.id,expires=now()+timedelta(hours=SESSION_HOURS)))
    db.commit();return token
def session_user(db,token):
    if not token or len(token)>128:return None
    row=db.get(LoginSession,token_hash(token))
    return db.get(User,row.user_id) if row and row.expires>now() else None
def serial(obj,fields):
    out={}
    for k in fields.split():
        v=getattr(obj,k)
        out[k]=v.isoformat()+"Z" if isinstance(v,datetime) else v
    return out
