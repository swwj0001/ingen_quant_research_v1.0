.PHONY: reproduce week7-check week7-test week7-image week7-container
W07_INPUTS ?= $(CURDIR)/data/week7/replay_inputs
export W07_INPUTS
reproduce:
	uv run --locked --no-dev python scripts/run_week7.py reproduce
week7-check:
	uv run --locked python scripts/run_week7.py check
week7-test:
	uv run --locked python -m pytest -q tests/test_week7.py
week7-image:
	docker build -t ingen-week7 .
week7-container: week7-image
	docker run --rm -v "$(W07_INPUTS):/inputs:ro" -v "$(CURDIR)/data/week7/docker_output:/research/data/week7" ingen-week7
