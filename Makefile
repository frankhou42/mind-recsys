.PHONY: install download train test serve benchmark

install:
	python -m pip install -e '.[dev]'

download:
	bash scripts/download_mind_small.sh

train:
	python -m mind_recsys.pipeline --config configs/mind_small.yaml

test:
	pytest -q

serve:
	uvicorn mind_recsys.api:app --host 0.0.0.0 --port 8000

benchmark:
	python scripts/benchmark_api.py --requests 1000

