FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home forge
WORKDIR /app
COPY pyproject.toml README.md models.yaml policy.yaml ./
COPY src ./src
RUN pip install --no-cache-dir ".[all]"
# The run-state and pack directories must be writable by the unprivileged user, also when they
# are anonymous volumes (WORKDIR/VOLUME would otherwise create them owned by root).
RUN mkdir -p /work/runs /work/workflows && chown -R forge:forge /work
USER forge
WORKDIR /work
# /work/runs holds run state; /work/workflows holds your own packs. Mount both.
ENV AGENT_FORGE_RUNS=/work/runs
VOLUME ["/work/runs", "/work/workflows"]
# Provider keys are passed at run time, never baked in:
#   docker run --rm -e ANTHROPIC_API_KEY -e AGENT_FORGE_PROFILE=anthropic -v "$PWD/runs:/work/runs" agent-forge run verified_brief --input question="..."
ENTRYPOINT ["agent-forge"]
CMD ["--help"]
