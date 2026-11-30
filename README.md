# Zara AI API

Zara GF Persona FastAPI wrapper backed by custom GPT endpoint.

## Files Included
- `main.py` — Full FastAPI application with Zara GF persona, session memory, `/gem` (GET/POST), and `/gem/stream` (SSE).
- `requirements.txt` — Python dependencies (`fastapi`, `uvicorn`, `httpx`, `pydantic`).
- `vercel.json` — Ready-to-deploy Vercel configuration routing all paths to `main.py`.

## Usage Examples
- **GET:** `/gem?text=Kemon%20acho%20Zara?`
- **With Session:** `/gem?text=Ki%20korcho?&session_id=YOUR_SESSION_ID`
- **POST:** `/gem` with JSON body `{"text": "Hello", "session_id": "user-1"}`
