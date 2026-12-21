.PHONY: install test eval demo serve ingest

install:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

test:
	.venv/bin/pytest -q

eval:
	.venv/bin/python scripts/evaluate.py

demo:
	.venv/bin/python -m resolve_agent.cli "How long do refunds take after approval?"

serve:
	.venv/bin/uvicorn resolve_agent.api:app --reload --port 8000

ingest:
	.venv/bin/python scripts/ingest.py
