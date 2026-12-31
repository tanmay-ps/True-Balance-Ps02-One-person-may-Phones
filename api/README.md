# PS-02 V3 Live Scoring API

Standalone FastAPI service exposing the real `ps02_v3` fraud-ring detector over HTTP, kept separate from `ps02_v3/web/` so Vercel frontend deployments stay fast and lightweight.

## Endpoints
- `GET /api/health` → `{ status: "ok", required_columns: [...], max_upload_mb: 15, ... }`
- `POST /api/score` → multipart form with:
  - `applications` (required): `applications.csv` (max 15 MB, all 11 RBI-compliant columns)
  - `labels` (optional): `labels.csv` (`application_id`, `is_fraud`, optional `ring_id` / `attack_family`)
  - Returns the exact `DatasetPayload` JSON consumed by `ps02_v3/web/`, inline `scores.csv` / `scores_causal.csv`, and live `evaluation` metrics when `labels` is supplied.

## Local Run
```bash
pip install -r ps02_v3/api/requirements.txt
uvicorn main:app --app-dir ps02_v3/api --host 127.0.0.1 --port 8000 --reload
```
Configure CORS with `ALLOWED_ORIGINS` (comma-separated URLs, defaults to `*`).

## Docker Build (from `ps02_v3/` context)
```bash
docker build -f api/Dockerfile -t ps02-v3-api ps02_v3
docker run -p 8000:8000 -e ALLOWED_ORIGINS="https://your-app.vercel.app" ps02-v3-api
```

## Deploy on Render or Hugging Face Spaces
- **Render (Docker Web Service):** Set Root Directory to `ps02_v3`, Dockerfile Path to `api/Dockerfile`, and `ALLOWED_ORIGINS` to your Vercel URL. Render automatically sets `$PORT`.
- **Hugging Face Spaces (Docker SDK):** Use `api/Dockerfile` built from `ps02_v3/`, set `PORT=7860` and `app_port: 7860` in your Space YAML header.
- Then set **`NEXT_PUBLIC_API_URL`** in Vercel Project Settings to your deployed API origin (e.g. `https://ps02-v3-api.onrender.com`).
