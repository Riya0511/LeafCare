import os,tempfile
os.environ["PHYTO_STORAGE"]=tempfile.mkdtemp(prefix="phyto-v3-test-")
os.environ.pop("DATABASE_URL",None)
os.environ["PHYTO_COOKIE_SECURE"]="false"
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","4")
