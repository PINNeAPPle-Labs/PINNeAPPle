# Field Surrogate Lab -- build from the repository root:
#   docker build -f apps/field_lab/Dockerfile -t field-lab .
#   docker run -p 8186:8186 -v "$PWD/data:/data" -e FLAB_DATA_DIR=/data field-lab
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
WORKDIR /srv

# PINNeAPPle depends on PyTorch; the CPU wheel keeps the image small.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY . .
RUN pip install --no-cache-dir . -r apps/field_lab/requirements.txt

# Unprivileged runtime user: /data (the volume) and /tmp are the only places it writes (apps/deploy/README.md)
RUN useradd --system --uid 10001 --gid 0 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin app \
    && mkdir -p /data && chown -R 10001:0 /data && chmod -R g+rwX /data
ENV HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib
USER 10001:0

ENV PYTHONPATH=/srv:/srv/apps/field_lab:/srv/apps/_shared FLAB_DATA_DIR=/data
WORKDIR /srv/apps/field_lab
EXPOSE 8186
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8186/health')"
# one run at a time in a background thread of this one worker: the state of a run is a module-level dict
CMD ["uvicorn", "field_lab.api:app", "--host", "0.0.0.0", "--port", "8186", "--workers", "1"]
