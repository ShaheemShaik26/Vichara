# Installation

## Backend

```powershell
cd backend
python -m pip install -r requirements.txt
Copy-Item ..\.env.example .env
python -m uvicorn app.main:app --reload --port 8000
```

## Frontend

```powershell
cd frontend
npm install
npm run dev -- --host 0.0.0.0
```

## Tests

```powershell
cd backend
python -m pytest -q
cd ../frontend
npm run build
```
