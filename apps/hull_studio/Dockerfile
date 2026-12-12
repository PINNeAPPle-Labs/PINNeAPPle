# Hull Studio: the chat, the two CFD routes and the report. The solver is OpenFOAM -- the image is built from the
# OpenFOAM base so `interFoam` and `simpleFoam` are on PATH; set FOAM_BASHRC if the base puts it elsewhere.
FROM opencfd/openfoam-default:2412

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-venv && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages -r /app/requirements.txt

COPY . /app/pinneapple
WORKDIR /app/pinneapple
RUN python3 -m pip install --no-cache-dir --break-system-packages -e . || true

ENV FOAM_BASHRC=/usr/lib/openfoam/openfoam2412/etc/bashrc \
    HULLSTUDIO_DATA_DIR=/data \
    PYTHONUNBUFFERED=1
EXPOSE 8155
CMD ["python3", "-m", "uvicorn", "hull_studio.api:app", "--host", "0.0.0.0", "--port", "8155"]
