web: uv run uvicorn app.main:app --reload --port 8000
worker: uv run watchfiles --filter python 'arq app.worker.WorkerSettings' app/
