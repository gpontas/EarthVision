FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

WORKDIR /app

# Install minimal runtime shared library required by rasterio wheels and create non-root user
RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

# Install CPU-only PyTorch first (independent layer) to avoid ~2.5 GB CUDA wheels on Linux
RUN python -m pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[dev]"

# Copy configs, frozen splits, and tests with appuser ownership
COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser data/splits ./data/splits
COPY --chown=appuser:appuser tests ./tests

USER appuser

CMD ["python", "-m", "earthvision.predict", "--help"]
