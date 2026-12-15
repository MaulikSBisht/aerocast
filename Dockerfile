# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1 — builder: install pinned dependencies into a self-contained venv.
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependencies are copied and installed before the source so that a source-only
# change reuses this layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .

# Download the pinned release and verify every checksum, per spec section 2.
# The build fails on a mismatch, so an image can never carry a model that is
# not the one models/manifest.json pins. Artifacts are never committed.
COPY models/manifest.json ./models/manifest.json
COPY scripts/fetch_model.py ./scripts/fetch_model.py
RUN python scripts/fetch_model.py --manifest models/manifest.json --output /opt/models

# Strip bytecode, bundled test material, and the installer itself: nothing
# installs packages at runtime, so pip and setuptools are dead weight.
RUN rm -rf /opt/venv/lib/python3.12/site-packages/pip \
           /opt/venv/lib/python3.12/site-packages/pip-*.dist-info \
           /opt/venv/lib/python3.12/site-packages/setuptools \
           /opt/venv/lib/python3.12/site-packages/setuptools-*.dist-info \
           /opt/venv/lib/python3.12/site-packages/pkg_resources \
           /opt/venv/bin/pip /opt/venv/bin/pip3 /opt/venv/bin/pip3.12 \
 && find /opt/venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /opt/venv -name '*.pyc' -delete \
 && find /opt/venv -name 'tests' -maxdepth 4 -type d -prune -exec rm -rf {} + \
 && rm -rf /opt/venv/share

# ---------------------------------------------------------------------------
# Stage 2 — runtime: the venv only, on a slim base, running as a non-root user.
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin aerocast

COPY --from=builder --chown=root:root /opt/venv /opt/venv

WORKDIR /app

# Migrations ship with the image so the release can migrate itself, via
# `alembic upgrade head` in the container. env.py reads DATABASE_URL, so no
# connection string is baked in.
COPY --chown=root:root alembic.ini ./
COPY --chown=root:root alembic/ ./alembic/

# MODEL_DIR defaults to "models", resolved against this WORKDIR.
COPY --from=builder --chown=root:root /opt/models ./models

USER aerocast

EXPOSE 8000

# Liveness only; matches the /health contract, which checks no dependencies.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

# --factory because aerocast.main deliberately builds no app at import time.
CMD ["uvicorn", "aerocast.main:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
