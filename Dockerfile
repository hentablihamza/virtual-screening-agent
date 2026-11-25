# vs-agent: runs the local backend out of the box, no cluster and no API key.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY vs_agent ./vs_agent
COPY data ./data
COPY eval ./eval
COPY slurm ./slurm
COPY scripts ./scripts
COPY tests ./tests

RUN pip install --upgrade pip && pip install ".[graph,dev]"

# Smoke test at build time: the bundled quickstart must work offline.
RUN vs-agent run "screen data/example/example_compounds.smi and give me 20 diverse drug-like compounds" \
    --llm mock --backend local --workdir /tmp/vs_agent_build_check --quiet

ENTRYPOINT ["vs-agent"]
CMD ["--help"]
