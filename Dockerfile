FROM python:3.11-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements-service.txt requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-service.txt -c requirements-lock.txt

FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    XAI_IDS_LOG_LEVEL=INFO

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY config.py .
COPY data ./data
COPY models ./models
COPY xai ./xai
COPY dashboard ./dashboard
COPY artifacts ./artifacts
RUN mkdir -p /app/logs /app/raw_data /app/processed /app/results /app/reports /app/saved_models /run/xai-ids \
    && chown -R appuser:appuser /app /run/xai-ids
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "dashboard.api:app", "--host", "0.0.0.0", "--port", "8000"]
