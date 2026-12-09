.PHONY: up down ingest test evaluate psql reset
up:
	docker compose up --build -d
down:
	docker compose down
ingest:
	curl -s -X POST localhost:8000/ingest | python -m json.tool
test:
	docker compose up -d db
	docker compose run --rm -e TEST_DATABASE_URL=postgresql+psycopg://grabpic:grabpic@db:5432/grabpic_test api pytest -q
evaluate:
	docker compose exec api python -m scripts.evaluate
psql:
	docker compose exec db psql -U grabpic grabpic
reset:
	docker compose down -v
