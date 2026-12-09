.PHONY: migrate run ingest test evaluate download-models
migrate:
	alembic upgrade head
run:
	alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000
ingest:
	curl -s -X POST http://localhost:8000/ingest | python -m json.tool
test:
	pytest -q
evaluate:
	python -m scripts.evaluate
download-models:
	python scripts/download_models.py
