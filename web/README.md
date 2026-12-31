# PS-02 V3 Sentinel — Interactive Fraud-Ring Console

Tactile, skeuomorphic Next.js (App Router) analyst workstation for **PS-02 V3** pre-disbursal loan fraud and ring detection.

## Highlights
- **Tab 1 — Analyst Ring View (30-Second Screen):** Dataset switcher (`Seed-42`, `Unseen 201`, `Rand 202`, `Stress 301`), inference mode rocker (`Batch + Backfill`, `Batch + Strict`, `Causal Only`), recessed digital KPI readouts, RBI 2025 compliance badge, sortable ring queue, plain-English verdict dossier, interactive **Cytoscape.js** graph with layer toggles & node isolation, animated **analog radial risk gauge** with τ marker, and collapsible member drawer. Zero ground-truth labels appear on this screen.
- **Tab 2 — Live Scorer & Latency Console:** Drag-and-drop CSV validator matching `ps02_v3/run.py`, quick-load dataset buttons, byte-identical `scores.csv` export (default & causal-only), score histogram, and stage-by-stage CPU latency telemetry.
- **Tab 3 — Evaluation & Held-Out Report:** Seed-42 ROC/PR curves, fraud-vs-clean separation, LOFO recall (`scale=0.5` vs `1.0`), "What We Catch vs. What We Miss" dossier cards, V2 vs. V3 comparison, unseen/stress benchmarks, hard-negative counts, ER V4 summary, and 25/25 malformed-input checks.
- **Tab 4 — System Overview:** Clickable 9-stage hardware schematic grounded in `ps02_v3/`, 11-field RBI compliance matrix, shipped `models/config.json` summary, and searchable 61-feature plain-English dictionary.

## Local Preview
```bash
cd ps02_v3/web
npm install
npm run dev
```
Open http://localhost:3000.

## Refresh Exported Real Data (No Heavy Python on Vercel)
```bash
python ps02_v3/web/export_web_data.py
```
This invokes `ps02_v3` read-only (never modifying pipeline or data files) and writes static JSON + `scores.csv` artifacts into `ps02_v3/web/public/data/`.

## Standalone Live Scoring API (`ps02_v3/api/`)
The Python FastAPI server lives separately in `ps02_v3/api/` so `ps02_v3/web/` stays purely Next.js on Vercel.
```bash
pip install -r ps02_v3/api/requirements.txt
uvicorn main:app --app-dir ps02_v3/api --host 127.0.0.1 --port 8000 --reload
```
Then set `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000` in `ps02_v3/web/.env.local` and restart `npm run dev`. When unset or unreachable (e.g., Vercel demo mode), the app keeps client-side schema validation + sample CSV downloads + all bundled datasets 100% functional.

### Deploying Backend (Render / Hugging Face Spaces) + Frontend (Vercel)
1. **Backend (`ps02_v3/api/Dockerfile`):** Build from the `ps02_v3/` root context:
   - Render Docker Web Service: Root Directory `ps02_v3`, Dockerfile Path `api/Dockerfile`, env `ALLOWED_ORIGINS=https://your-app.vercel.app`.
   - Hugging Face Spaces (Docker): set `PORT=7860` and `app_port: 7860`.
2. **Frontend (Vercel):** Import repo, set **Root Directory** to `ps02_v3/web`, optionally set `NEXT_PUBLIC_API_URL` to your deployed API URL, and click **Deploy**.
