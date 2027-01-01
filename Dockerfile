# Shared image for the API, the Celery worker and the Streamlit app. One build,
# three commands - the worker must have exactly the same code and model files
# as the API, and a single image is the simplest way to guarantee that.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime libraries: OpenCV needs libGL and libglib; WeasyPrint (synthetic data
# generation) needs Pango and Cairo; poppler helps with awkward PDFs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libpango-1.0-0 \
        libpangoft2-1.0-0 \
        libcairo2 \
        libgdk-pixbuf-2.0-0 \
        shared-mime-info \
        poppler-utils \
        fonts-dejavu-core \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy metadata first so dependency installation is cached independently of
# the source, which changes on every commit.
# Which optional extras go into the image. The default is deliberately the
# light set: it builds in a couple of minutes and reads digital PDFs, which is
# the majority of real invoices. PaddleOCR and PyTorch add gigabytes, so scans
# and the model engines are opt-in:
#
#     docker compose build --build-arg EXTRAS=pdf,cv,worker,db,app,synth,ocr
#
# INVOICEIQ_OCR_ENGINE below must name an engine the chosen extras provide.
ARG EXTRAS=pdf,cv,worker,db,app,synth

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install -e ".[${EXTRAS}]"

COPY configs/ ./configs/
COPY app/ ./app/
COPY synth/ ./synth/
COPY training/ ./training/
COPY evaluation/ ./evaluation/
COPY scripts/ ./scripts/
COPY Makefile ./

RUN mkdir -p storage data models && \
    useradd --create-home --uid 1000 invoiceiq && \
    chown -R invoiceiq:invoiceiq /app
USER invoiceiq

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "invoiceiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
