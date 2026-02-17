ARG CUDA_VERSION=12.1.1
FROM nvidia/cuda:${CUDA_VERSION}-cudnn8-runtime-ubuntu22.04

ARG TORCH_CUDA=cu121

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv python-is-python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip

COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
    && python3 -m pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

CMD ["python3", "-m", "mnist_fusion.method_a.train", "--config", "configs/method_a/paper_compatible.yaml", "--print-metrics"]
