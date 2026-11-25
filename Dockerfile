FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    MNIST_DIR=/data/mnist \
    FMNIST_DIR=/data/fmnist \
    MNIST_SEG_CACHE=/workspace/runs/mnist_seg40.pt \
    REQUIRE_CUDA=1

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gzip libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /workspace/runs

COPY requirements-gpu.txt .
RUN python -m pip install --no-cache-dir -r requirements-gpu.txt

COPY common.py pretrain2_net.py task_cls.py task_seg.py plot_tasks.py ./
COPY wsreg/ /workspace/wsreg/
COPY visualization/ /workspace/visualization/
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["--version"]
