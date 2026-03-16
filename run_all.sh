#!/bin/bash
echo 'Starting MaintainAI...'
pip install -r requirements.txt
echo 'Starting FastAPI backend on port 8000...'
uvicorn api.main:app --reload --port 8000 &
sleep 3
echo 'Starting Streamlit dashboard on port 8501...'
streamlit run dashboard/app.py &
echo 'MaintainAI is running!'
echo 'Dashboard: http://localhost:8501'
echo 'API docs: http://localhost:8000/docs'
