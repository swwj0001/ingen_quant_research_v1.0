FROM ghcr.io/astral-sh/uv:0.13.8 AS uv
FROM python:3.11.18-slim
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 make git && rm -rf /var/lib/apt/lists/*
WORKDIR /research
ENV UV_LINK_MODE=copy MPLBACKEND=Agg PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY configs ./configs
COPY scripts/run_week7.py ./scripts/
COPY docs/W03_Experiment_Log.csv ./docs/
COPY Makefile ./
ENV W07_INPUTS=/inputs
CMD ["make","reproduce"]
