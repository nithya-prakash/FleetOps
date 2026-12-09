# The edge agent (NumPy only), the control plane (adds PyTorch, SciPy, SQLAlchemy), and the broker and Prometheus
# with their config baked in (bind-mounted config files are unreliable on Docker Desktop for macOS).
ARG MOSQUITTO_IMAGE=eclipse-mosquitto:2.0.22@sha256:199ea8ef2e35ec2b1b37e59cfd1dbae538ed4dfa4a2251a121a52215a6248a21
ARG PROMETHEUS_IMAGE=prom/prometheus:v2.55.1@sha256:2659f4c2ebb718e7695cb9b25ffa7d6be64db013daba13e05c875451cf51b0d3
ARG PYTHON_IMAGE=python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin fleetops && mkdir /data && chown fleetops /data
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

FROM base AS edge
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
USER fleetops
CMD ["python", "-m", "fleetops.edge"]

FROM base AS control-plane
RUN uv sync --frozen --no-dev --extra control --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra control --no-editable
USER fleetops
CMD ["python", "-m", "fleetops.controlplane"]

FROM ${MOSQUITTO_IMAGE} AS mosquitto
COPY mqtt/mosquitto.conf mqtt/acl.conf /mosquitto/config/

FROM ${PROMETHEUS_IMAGE} AS prometheus
COPY monitoring/prometheus.yml monitoring/alerts.yml /etc/prometheus/
