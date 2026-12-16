FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home gateway
COPY config.example.json ./
USER gateway

# The example config is a local demo (fake keys, echo provider).
# Mount your own config and point GATEWAY_CONFIG at it for real use.
ENV GATEWAY_CONFIG=/app/config.example.json
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "llm_gateway.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
