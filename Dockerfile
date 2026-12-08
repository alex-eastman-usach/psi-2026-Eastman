# Dockerfile (heredado de la infraestructura base de la Actividad 1, adaptado a Lab 1)
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
# Primero solo lo que define dependencias: aprovecha la cache de capas
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install .

FROM base AS dev
RUN pip install ".[dev]"
COPY tests/ tests/
CMD ["pytest", "-v"]

FROM base AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY tests/lab1/benchmark_referencia.py /app/tests/lab1/
ENTRYPOINT ["python", "/app/tests/lab1/benchmark_referencia.py"]
CMD ["--salida", "/out/lab1"]
