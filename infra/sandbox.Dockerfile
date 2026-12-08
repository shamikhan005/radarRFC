FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY services/agent/sandbox_harness/measure.py /harness/measure.py

# Docker copies these ownerships into each new empty named volume.
RUN chmod 0444 /harness/measure.py \
    && useradd --create-home --user-group sandboxuser \
    && install -d -m 0755 /sandbox_venv/_inputs \
    && install -d -o sandboxuser -g sandboxuser /sandbox_venv/venv /sandbox_venv/build

ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_CACHE_DIR=/tmp/uv-cache
USER sandboxuser
