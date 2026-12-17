# Container for the evalh CLI, with the golden dataset, prompts, configs and the mock
# baseline baked in. Keys are never part of the image: pass them at run time.
#
#   docker build -t evalh .
#   docker run --rm evalh dataset validate datasets/secondbrain
#   docker run --rm --env-file .env -v "$PWD/runs:/work/runs" evalh run \
#     --config configs/secondbrain.mistral.toml
#
# Base images are pinned by multi-arch digest (resolved 2026-12-18).

FROM ghcr.io/astral-sh/uv:0.11.30@sha256:93b61e21202b1dab861092748e46bbd6e0e41dd84f59b9174efd2353186e1b47 AS uv

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Dependencies first, so source edits don't invalidate this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
RUN useradd --create-home --uid 10001 evalh
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /work
COPY datasets ./datasets
COPY prompts ./prompts
COPY configs ./configs
COPY baselines ./baselines
RUN mkdir runs && chown evalh runs
USER evalh
ENTRYPOINT ["evalh"]
CMD ["--help"]
