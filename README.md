# MaintainAI
A Python-based Generative AI predictive maintenance system for manufacturing plants.

## Quick Start
```bash
bash run_all.sh
```

## Manual Start Instructions
You need to open 4 separate terminal windows to run all services manually:
1. **Terminal 1 (Backend API):** `uvicorn api.main:app --reload --port 8000`
2. **Terminal 2 (Dashboard):** `streamlit run dashboard/app.py`
3. **Terminal 3 (Log Watcher):** `python -m ingestion.watcher`
4. **Terminal 4 (Agent/Jobs):** `python -m agent.scheduler`

## API Endpoints
- `GET /`: Health check
- `GET /docs`: OpenAPI documentation
- `POST /analyze`: Trigger predictive maintenance analysis for a specific log entry
- `GET /status`: Retrieve system health and recent predictions

## Demo Walkthrough
1. Start all components using `bash run_all.sh`.
2. Open the Streamlit Dashboard at http://localhost:8501.
3. Drop a sample machine log into the `./data/logs/` watched directory.
4. The Watchdog service detects the file, parses it, and stores chunks in ChromaDB.
5. The FastAPI backend triggers the Claude API to analyze the log against historical data and the Knowledge Graph.
6. Verify the generated predictive maintenance alert and suggested actions on the Streamlit dashboard in real-time.

## Architecture Diagram
```text
+--------------+      +--------------+      +--------------+      +-------------------+
| Data Sources | ---> |   Watchdog   | ---> |   ChromaDB   | ---> | BM25+Dense+Rerank |
+--------------+      +--------------+      +--------------+      +-------------------+
                                                                            |
                                                                            v
+--------------+      +--------------+      +--------------+      +-------------------+
|  Streamlit   | <--- |   FastAPI    | <--- |  Claude API  | <--- |  Knowledge Graph  |
+--------------+      +--------------+      +--------------+      +-------------------+
```
