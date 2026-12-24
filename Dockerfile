FROM python:3.13-slim

# Version shown in /v2/models/{name} metadata. CI passes the git tag here,
# so every release shows its own version.
ARG MODEL_VERSION=1
# Model on Hugging Face, pinned to a commit and checked by SHA256.
ARG MODEL_URL=https://huggingface.co/Ritual-Net/iris-classification/resolve/273d867c65e8e5fa5c64c23dcf19738282452beb/iris.onnx
ARG MODEL_SHA256=2fd989c146a9ae157f3c7844378c9c0250ba395a0e50890bf6d6b26638a7136e

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MODEL_NAME=iris \
    MODEL_PATH=/app/model/iris.onnx \
    MODEL_VERSION=${MODEL_VERSION} \
    SERVER_VERSION=${MODEL_VERSION}

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

# The model is baked into the image, so `docker run` works on its own.
RUN MODEL_URL="${MODEL_URL}" MODEL_SHA256="${MODEL_SHA256}" \
    MODEL_PATH=/app/model/iris.onnx FALLBACK_PATH= \
    python -m app.download

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2).status == 200 else 1)"]

# One worker: the model is tiny and HPA scales by pods, not by processes.
# --limit-concurrency answers 503 instead of queueing without bound under overload.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", \
     "--workers", "1", "--limit-concurrency", "64", "--no-access-log", \
     "--timeout-graceful-shutdown", "10"]
