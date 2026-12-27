# AI Dataset Negotiator

AI-assisted dataset discovery with exactly three public catalogue providers: **Hugging Face Datasets, OpenML, and UCI Machine Learning Repository**.

## Features
- Natural-language project description and lightweight task/domain understanding.
- Independent provider requests with per-provider status, retries and timeouts.
- Normalized metadata, duplicate removal and transparent weighted compatibility scores.
- React + TypeScript + Vite dark dashboard.
- FastAPI endpoints for task understanding, search, recommendations, comparison and detail.
- Automated backend tests.

## Architecture
- `backend/app/providers/`: only Hugging Face, OpenML and UCI integrations.
- `backend/app/services/`: task understanding, search, scoring, ranking, comparison and quality helpers.
- `frontend/`: React/TypeScript/Vite UI.

## Run on Windows
1. Install Python 3.11+ and Node.js 20+.
2. Backend:
   ```powershell
   cd backend
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   Copy-Item .env.example .env
   uvicorn app.main:app --reload
   ```
3. Frontend in another terminal:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
4. Open http://localhost:5173. API docs: http://127.0.0.1:8000/docs.

## Tests and production build
The GitHub Actions workflow checks the backend test suite and frontend production build on pushes and pull requests.

```powershell
cd backend
pytest -q
cd ..\frontend
npm run build
```

## API
- `GET /api/health`
- `POST /api/task/understand`
- `POST /api/datasets/search`
- `POST /api/datasets/recommend`
- `POST /api/datasets/compare`
- `GET /api/datasets/{dataset_id}`

Example search body:
```json
{"query":"predict diabetes using patient health data","providers":["huggingface","openml","uci"],"limit":30}
```

## Provider limitations
Provider catalogues expose different metadata and query semantics. The application preserves missing fields as null/“Not provided”; it does not synthesize dataset attributes. Hugging Face's public search API primarily returns repository/card metadata. OpenML list metadata can omit descriptions or target attributes. UCI catalogue API fields and availability may vary; provider errors are shown independently rather than hidden. Network/API availability must be verified in the user's runtime.

The relevance layer is a transparent lexical/domain heuristic, not a hosted embedding model. Scores are comparative ranking aids, not a guarantee that a dataset is scientifically suitable. Always inspect the original dataset and its license before use.

## Configuration
Copy `backend/.env.example` to `.env`. `REQUEST_TIMEOUT`, `MAX_RESULTS_PER_PROVIDER`, `APP_ENV`, and `LOG_LEVEL` are configurable. No API keys are required by this implementation.
