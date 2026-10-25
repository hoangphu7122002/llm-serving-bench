# One image for every app of the endpoint: the command picks which (see docker-compose.yml).
# The Modal SDK is left out on purpose: the compose stack scales a fake platform. Add `modal==1.6.1` to use it.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "pyyaml>=6" python-multipart \
    "redis>=5" boto3 prometheus-client
COPY src ./src
COPY config ./config
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
