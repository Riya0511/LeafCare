FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 PORT=8501 PHYTO_STORAGE=/app/storage
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m phyto
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY --chown=phyto:phyto api api
COPY --chown=phyto:phyto backend backend
COPY --chown=phyto:phyto assets assets
COPY --chown=phyto:phyto data data
COPY --chown=phyto:phyto models models
COPY --chown=phyto:phyto evaluation evaluation
COPY --chown=phyto:phyto web/dist web/dist
RUN mkdir -p /app/storage && chown phyto:phyto /app/storage
USER phyto
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=8s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:'+__import__('os').environ['PORT']+'/api/status',timeout=5)"
CMD ["sh","-c","exec python -m uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
