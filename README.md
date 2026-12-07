# CloudGuard AI

An **educational** predictive maintenance web app. You type machine sensor readings into a
web page, the page calls a FastAPI backend, and a trained scikit-learn model returns a failure
class, a failure probability and the model version.

> Demo only. Trained on the synthetic UCI AI4I 2020 dataset. Not validated for real industrial
> use. High scores do not prove real-world performance. No advance-warning period is claimed.

## Folders

| Folder | What is inside |
|--------|----------------|
| `ml/` | training code (`src/`), tests, saved model (`models/`) |
| `backend/` | FastAPI app (`app/`), tests, `Dockerfile` |
| `web/` | the web page (`index.html`) |
| `docs/` | `model-card.md` |
| `data/` | put `ai4i2020.csv` here (see `data/README.md`) |

## Setup (Windows PowerShell, Python 3.12)

```powershell
cd C:\dev\cloudguard-ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

If activation says "running scripts is disabled", run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Install everything for development:

```powershell
pip install -r ml\requirements-dev.txt
pip install -r backend\requirements-dev.txt
```

## 1. Train the model

Put the CSV at `data\ai4i2020.csv` first.

```powershell
cd ml
python -m pytest
python -m src.train --data ..\data\ai4i2020.csv
cd ..
```

This creates `ml\models\model.joblib` and `ml\models\metadata.json` and prints precision, recall,
F1, PR-AUC, ROC-AUC and the confusion matrix.

## 2. Run the backend

```powershell
cd backend
python -m pytest
$env:MODEL_PATH = "..\ml\models\model.joblib"
python -m uvicorn app.main:app --port 8000
```

Check it (second PowerShell window):

```powershell
Invoke-RestMethod http://localhost:8000/health
```

Interactive API page: http://localhost:8000/docs

## 3. Run the web page

Third PowerShell window:

```powershell
cd C:\dev\cloudguard-ai\web
python -m http.server 5500
```

Open http://localhost:5500 in your browser.

## 4. Docker (backend)

```powershell
cd C:\dev\cloudguard-ai\backend
docker build -t cloudguard-backend .
docker run --rm -p 8000:8000 -v "C:\dev\cloudguard-ai\ml\models:/models:ro" cloudguard-backend
```

The model file is mounted from your PC instead of being baked into the image.

## Environment variables

See `.env.example`: `MODEL_PATH`, `CORS_ORIGINS`, `LOG_LEVEL`, `DECISION_THRESHOLD`, `PORT`.
The app reads them from the environment only. Never commit a real `.env`.
