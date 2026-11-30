# Sarcasm Detection — FastAPI + React

## Structure
backend/   — FastAPI (main.py, models/*.pkl)
frontend/  — React (Vite)

## Launch

### 1. Backend
    cd backend
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Documentation API: http://localhost:8000/docs

### 2. Frontend 

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173

## Endpoints
GET  /models   — list of models
POST /predict  — {"text": "...", "model": "logistic" | "svm"}
