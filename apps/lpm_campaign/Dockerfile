# The campaign's panel, inside the Studio. It reads a campaign directory and adds jobs to its queue; mount the
# directory in, because the app is only ever as useful as the run it can see.
FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && mkdir -p /data && chown -R 10001:0 /data && chmod -R g+rwX /data
# the app imports the campaign's own code (benchmarks.lpm_monitor / lpm_queue), so the checkout comes with it
COPY . /srv/pinneapple
ENV PYTHONPATH=/srv/pinneapple LPM_CAMPAIGN_DIR=/data/lpm-campaign HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib
# não é root: a campanha lê e escreve em /data, e um contêiner que roda como root escreve em qualquer lugar
USER 10001:0
EXPOSE 8137
CMD ["uvicorn", "apps.lpm_campaign.lpm_campaign.api:app", "--host", "0.0.0.0", "--port", "8137"]
