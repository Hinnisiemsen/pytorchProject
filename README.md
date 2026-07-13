# Strava Titel Generator – Malte Dietz

WebApp und ML-Pipeline, die **Strava-Ride-Titel im Stil von Malte Dietz** generiert. Das Modell wird per LoRA auf historischen Strava-Aktivitäten fine-getuned; die WebApp lädt Rides über die Strava API, schlägt Titel vor und kann sie optional zurück nach Strava schreiben.

## Architektur

- **Backend:** FastAPI, SQLAlchemy, PostgreSQL
- **Frontend:** React + Vite
- **ML:** PyTorch, HuggingFace Transformers, PEFT (LoRA), Basis `dbmdz/german-gpt2`
- **Daten:** Strava API v3 (OAuth2, Bulk-Sync, optional Writeback)

## Voraussetzungen

1. [Strava Developer App](https://www.strava.com/settings/api) anlegen
2. Redirect URI: `http://localhost:8000/auth/strava/callback`
3. Scopes: `activity:read_all`, `activity:write`
4. Docker & Docker Compose (empfohlen) oder lokale Python 3.11+ / Node 20+ Installation

## Schnellstart mit Docker

```bash
cp .env.example .env
# STRAVA_CLIENT_ID und STRAVA_CLIENT_SECRET eintragen

docker compose up --build
```

- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## Lokale Entwicklung

### Backend

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# PostgreSQL starten (z.B. via Docker)
docker compose up postgres -d

export PYTHONPATH=/workspace
export DATABASE_URL=postgresql://strava:strava@localhost:5432/strava_titles
uvicorn backend.app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Workflow: Daten → Training → Inference

### 1. Strava verbinden & Rides syncen

1. Im Frontend **Als Trainings-Account (Malte)** verbinden
2. Admin → **Rides synchronisieren** (oder CLI):

```bash
PYTHONPATH=. python scripts/sync_malte.py
```

### 2. Dataset exportieren

Admin → **Dataset exportieren**, oder:

```bash
PYTHONPATH=. python -m ml.data.prepare_dataset
PYTHONPATH=. python scripts/explore_dataset.py --dataset datasets/sample_malte_rides.jsonl
```

Ohne echte Strava-Daten wird ein **Sample-Dataset** mit Malte-typischen deutschen Titeln erzeugt.

### 3. Modell trainieren

```bash
PYTHONPATH=. python -m ml.train.finetune_lora \
  --dataset datasets/sample_malte_rides_train.jsonl \
  --output models/malte-title-v1 \
  --epochs 5
```

### 4. Evaluieren

```bash
PYTHONPATH=. python -m ml.eval.evaluate \
  --dataset datasets/sample_malte_rides_test.jsonl \
  --model models/malte-title-v1
```

### 5. Titel generieren

Über die WebApp (Ride auswählen → **Titel generieren**) oder CLI:

```bash
PYTHONPATH=. python -m ml.infer.generate_title \
  --prompt "Ride: Distanz 62 km, 420 hm, 145m, Samstag Vormittag, Ride, Tempo 25.7 km/h, Region: Emsland
Titel:"
```

## API Endpoints

| Method | Path | Beschreibung |
|--------|------|--------------|
| GET | `/health` | Status & Modellinfo |
| GET | `/auth/strava` | OAuth starten |
| GET | `/activities` | Eigene Rides |
| POST | `/activities/{id}/generate-title` | Titelvorschläge |
| PUT | `/activities/{id}/title` | Titel nach Strava schreiben |
| POST | `/admin/sync/training` | Malte-Rides syncen |
| POST | `/admin/export-dataset` | JSONL exportieren |

## Umgebungsvariablen

Siehe [`.env.example`](.env.example):

- `STRAVA_CLIENT_ID`, `STRAVA_CLIENT_SECRET`
- `DATABASE_URL`
- `SECRET_KEY` (Token-Verschlüsselung)
- `FRONTEND_URL`
- `MODEL_PATH`

## Projektstruktur

```
backend/          FastAPI App, OAuth, Sync, Inference
frontend/         React WebApp
ml/               Dataset, Training, Evaluation, Inference
scripts/          CLI-Hilfen
datasets/         JSONL Snapshots (gitignored)
models/           LoRA Artifacts (gitignored)
docker-compose.yml
```

## Hinweise

- Ohne trainiertes Modell liefert die App **regelbasierte Fallback-Titel** im Malte-Stil.
- Für gute Ergebnisse mindestens ~80–150 echte, nicht-generische Strava-Titel von Malte syncen.
- Strava Rate Limits: 200 Requests/15min — Bulk-Sync paginiert automatisch.
