# Build from the ps02_v3/ parent directory so both api/ and ps02_v3/ are in context:
#   docker build -f api/Dockerfile -t ps02-v3-api ps02_v3
# Run locally:
#   docker run -p 8000:8000 -e ALLOWED_ORIGINS="*" ps02-v3-api
# Hugging Face Spaces (Docker SDK): set env PORT=7860 and app_port: 7860 in Space README.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    PS02_DIR=/app/ps02_v3

# LightGBM requires OpenMP runtime (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r /app/api/requirements.txt

# Copy core detector + models + API only (excludes web/ and node_modules)
COPY ps02_v3/run.py /app/ps02_v3/run.py
COPY ps02_v3/src /app/ps02_v3/src
COPY ps02_v3/models /app/ps02_v3/models
COPY api/main.py /app/api/main.py

EXPOSE 8000 7860

CMD ["sh", "-c", "uvicorn main:app --app-dir /app/api --host 0.0.0.0 --port ${PORT:-8000}"]
