## Docker reference ##

This repository ships a single Docker image (built from the `Dockerfile` at the repo root)
that runs a Jupyter Lab server for all three pipelines (classification, detection, segmentation).

### The image

`Dockerfile` builds on `python:3.13-slim` and:

- Installs [`uv`](https://docs.astral.sh/uv/) (pinned to a release tag) and syncs dependencies
  from `uv.lock`/`pyproject.toml`.
- Installs `detectron2` directly from GitHub (`facebookresearch/detectron2`) via pip, since it
  isn't published to PyPI. The commit is pinned with the `DETECTRON2_COMMIT` build argument.
- Writes a default Hugging Face `accelerate` config (`mixed_precision='fp16'`).
- Copies `bash_scripts/*` into `/run_scripts/` inside the image.
- Exposes port `8888` (Jupyter Lab).
- Default `CMD` runs `/run_scripts/docker_entry`, which starts:
  ```bash
  jupyter lab --ip=0.0.0.0 --allow-root --port=8888 \
    --ContentsManager.allow_hidden=True \
    --notebook-dir=/app \
    --ServerApp.token='' --ServerApp.password=''
  ```
  **Note:** Jupyter runs with no token and no password. This is fine for local use with the
  ports bound to `localhost`, but do not expose port 8888 on a public interface without adding
  authentication.

The published image is `ghcr.io/ccb-hms/computervision:latest`, built by the
`docker` GitHub Actions workflow.

### Compose files

All four Compose files define two services that start together with `docker compose up`:

- `app` (container name `computervision`): the development container. It sets `ipc: host`,
  publishes port `8888` on `127.0.0.1` only (Jupyter Lab), mounts `.:/app` and `${DATA_DIR:-./data}:/app/data`,
  and loads `./.env`.
- `tensorboard` (container name `computervision-tensorboard`): runs
  `tensorboard --logdir /app/data/model` from the same image and publishes the GUI at
  `http://localhost:6006` (bound to `127.0.0.1` only). It mounts
  `${DATA_DIR:-./data}/model:/app/data/model` read-only, which is the same host directory that
  the `app` service sees at `/app/data/model`, so training runs show up as soon as they log.

`docker compose run app ...` starts only the `app` service; use `up` to get TensorBoard too.

The files differ only in the image source and GPU reservation of the `app` service:

| File | Image source | GPU reservation |
|---|---|---|
| `docker-compose.yml` | pulls `ghcr.io/ccb-hms/computervision:latest` | yes (1 NVIDIA GPU) |
| `docker-compose.gpu.yml` | pulls `ghcr.io/ccb-hms/computervision:latest` | yes (1 NVIDIA GPU) — identical to the default file, meant to be layered on top of `docker-compose.yml` |
| `docker-compose.cpu.yml` | pulls `ghcr.io/ccb-hms/computervision:latest` | no |
| `docker-compose.build.yml` | builds locally from `./Dockerfile` as `computervision:0.0.1` | yes (1 NVIDIA GPU) |

Use `docker-compose.build.yml` (or `docker compose build`) when you've changed the `Dockerfile`
or `pyproject.toml`/`uv.lock` and need a fresh local image instead of the published one.

### Recommended entry point: `compose-up.sh`

```bash
./compose-up.sh
```

This script auto-detects whether an NVIDIA GPU/runtime is usable (`nvidia-smi` present *and*
Docker reports an `nvidia` runtime) and runs:

- **GPU detected:** `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --remove-orphans`
- **No GPU:** `docker compose -f docker-compose.cpu.yml up --remove-orphans`

Override the detection manually:

```bash
FORCE_GPU=1 ./compose-up.sh   # force GPU
FORCE_GPU=0 ./compose-up.sh   # force CPU-only
```

To run CPU-only directly without the script:

```bash
docker compose -f docker-compose.cpu.yml up
```

### Alternative: plain `docker run`

`bash_scripts/docker_run` runs the same image without Compose:

```bash
docker run \
  --name computervision \
  --gpus 1 \
  --ipc=host \
  -e DATA_DIR=/app/data \
  -e HF_HOME=/app/data/model \
  -e TORCH_HOME=/app/data/model \
  --env-file ./.env \
  -p 127.0.0.1:8888:8888 \
  -v "$(pwd)":/app \
  -v "$(pwd)/data":/app/data \
  ghcr.io/ccb-hms/computervision:latest
```

Note this variant hard-codes `--gpus 1` (edit the script for CPU-only hosts) and only publishes
port 8888 (no TensorBoard port).

### Environment variables inside the container

`DATA_DIR` is set to `/app/data` and `HF_HOME` and `TORCH_HOME` are set to `/app/data/model`
directly in the Compose files. `/app/data` is the mounted data volume: `$DATA_DIR` from `.env` on
the host, or `./data` in the repository if `DATA_DIR` is not set. Model weights downloaded by
Hugging Face and PyTorch therefore land in `$DATA_DIR/model` or `./data/model` on the host. See [environment-variables.md](./environment-variables.md) for the
remaining variables loaded from `.env`.
