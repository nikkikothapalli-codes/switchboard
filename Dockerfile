# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so source edits do not bust the layer cache.
COPY pyproject.toml README.md ./
COPY switchboard/__init__.py switchboard/__init__.py
RUN pip install --no-cache-dir .

COPY switchboard ./switchboard
COPY routing.yaml routing.demo.yaml ./
RUN pip install --no-cache-dir --no-deps .

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin switchboard
USER switchboard

EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).status==200 else 1)"

CMD ["uvicorn", "switchboard.main:app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
