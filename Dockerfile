# syntax=docker/dockerfile:1.4
# RunPod serverless worker for Legato 2. The model is baked into the image, so the
# worker starts offline. Build with a Hugging Face token that has access to the gated
# guang-yang/legato-2 repository:
#   docker build --secret id=hf_token,env=HF_TOKEN -t legato-2-runpod .
FROM nvidia/cuda:12.4.1-base-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python-is-python3 \
    libgl1 \
    libglib2.0-0 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /legato
COPY requirements.runpod.txt /legato/requirements.runpod.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --upgrade pip && \
    python3 -m pip install -r /legato/requirements.runpod.txt

# Pin the checkpoint so a rebuild never silently picks up new weights.
ARG LEGATO_REPO=guang-yang/legato-2
ARG LEGATO_REVISION=0c1032e0ad9689c9a30d50d632599453f33cf4bc
ENV HF_HUB_ENABLE_HF_TRANSFER=1
RUN --mount=type=secret,id=hf_token \
    python3 - <<PY
from huggingface_hub import snapshot_download

token = open("/run/secrets/hf_token", encoding="utf-8").read().strip()
if not token:
    raise RuntimeError("hf_token secret is empty")
snapshot_download(
    repo_id="${LEGATO_REPO}",
    revision="${LEGATO_REVISION}",
    local_dir="/models/legato-2",
    token=token,
)
PY

COPY . /legato
ENV PYTHONPATH="/legato" \
    HF_HUB_OFFLINE=1 \
    MODEL_PATH="/models/legato-2" \
    YOLO_CONFIG_DIR="/tmp/ultralytics"

# Fail the build if the model cannot load offline (e.g. it tries to fetch the Llama encoder).
RUN DEVICE=cpu DTYPE=fp32 python3 -c "import sys; sys.path.insert(0, '/legato/scripts'); import runpod_handler"

CMD ["python3", "-u", "/legato/scripts/runpod_handler.py"]
