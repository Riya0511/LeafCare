from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
STORAGE=Path(os.environ.get("PHYTO_STORAGE",ROOT/"storage"))
STORAGE.mkdir(parents=True,exist_ok=True)
MODEL_DIR=Path(os.environ.get("PHYTO_MODEL_DIR",ROOT/"models"))
EVALUATION_DIR=Path(os.environ.get("PHYTO_EVALUATION_DIR",ROOT/"evaluation"))
DB_URL=os.environ.get("DATABASE_URL",f"sqlite:///{(STORAGE/'phyto.db').as_posix()}")
if DB_URL.startswith("postgres://"): DB_URL=DB_URL.replace("postgres://","postgresql+psycopg://",1)
elif DB_URL.startswith("postgresql://"): DB_URL=DB_URL.replace("postgresql://","postgresql+psycopg://",1)
COOKIE_SECURE=os.environ.get("PHYTO_COOKIE_SECURE","false").lower()=="true"
MAX_UPLOAD=12*1024*1024
MAX_PIXELS=12_000_000
SESSION_HOURS=72
