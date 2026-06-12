.PHONY: install download-models extract serve test clean mlflow

install:
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm

extract:
	python -m nlp.run_extraction

serve:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest tests/ -v --asyncio-mode=auto

mlflow:
	mlflow ui --port 5000

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	rm -rf .pytest_cache
