# ENV image using a mirror domain for the base image to bypass Docker Hub auth endpoint.
# Try one of the mirrors below. Start with DaoCloud; if it fails, switch to the next and rebuild.
#  - docker.m.daocloud.io
#  - hub-mirror.c.163.com
#  - mirror.ccs.tencentyun.com
#  - docker.mirrors.ustc.edu.cn

ARG BASE_IMAGE=pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime



FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential libgl1 libglib2.0-0 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm -rf /root/.cache/pip

ENV LLAMA_PATH=/models/llama \
    SIGLIP_PATH=/models/siglip \
    MODEL_DIR=/models/mm \
    IMAGE_PATH=/app/sample.jpg \
    PYTHONPATH=/app

CMD ["bash","-lc","python -V && echo 'Mirror-base env image ready. Mount code & weights, then run your infer script.'"]
