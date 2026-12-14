"""Halo on Modal B300: the public Blackwell image, the staged checkout at /workspace, one volume for the model,
the kit's data and results, and logs.

    modal run b300.py::prep                                  # CPU: download the model, build the row's data
    modal run b300.py::gpu --cmd "nvidia-smi" --minutes 5    # any command in /workspace on one B300
"""

import os
import subprocess
import time

import modal

STAGE = os.environ.get("HALO_STAGE", "/tmp/claude-23215/s/424944135515/scratchpad/modal/stage")
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
ROW = "inkling2-mini-sft-lora-1gpu"

BASE_ENV = {
    "HF_HOME": "/vol/hf",
    "HALO_DATA_ROOT": "/vol/data",
    "TMPDIR": "/tmp/work",
    "TRITON_CACHE_DIR": "/tmp/work/triton",
    "XDG_CACHE_HOME": "/tmp/work/cache",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONDONTWRITEBYTECODE": "1",
}

app = modal.App("halo-b300")
vol = modal.Volume.from_name("halo-b300", create_if_missing=True)
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(BASE_ENV)
    .add_local_dir(STAGE, "/workspace", copy=False)
)


def _run(cmd: str, env: dict[str, str], log_name: str) -> int:
    os.makedirs("/tmp/work/triton", exist_ok=True)
    os.makedirs("/vol/logs", exist_ok=True)
    log_path = f"/vol/logs/{log_name}.log"
    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd], cwd="/workspace", env={**os.environ, **env},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
        tail = f"[modal] exit {code} after {time.time() - start:.0f} s\n"
        print(tail, end="")
        log.write(tail)
    vol.commit()
    return code


@app.function(image=image, volumes={"/vol": vol}, cpu=16, memory=65536, timeout=3 * 3600)
def prep_remote() -> int:
    cmd = (
        "python -c \"from huggingface_hub import snapshot_download; "
        "print(snapshot_download('thinkingmachines/Inkling-2-Mini', "
        "revision='fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'))\" && "
        f"python scripts/benchmarks/reference/compare.py data {ROW} --root /vol/reference"
    )
    return _run(cmd, {}, "prep")


@app.function(image=image, volumes={"/vol": vol}, gpu="B300", cpu=16, memory=131072, timeout=6 * 3600)
def gpu_remote(cmd: str, env: dict[str, str], log_name: str) -> int:
    return _run(cmd, {"HF_HUB_OFFLINE": "1", **env}, log_name)


@app.local_entrypoint()
def prep():
    print("exit", prep_remote.remote())


@app.local_entrypoint()
def gpu(cmd: str, name: str = "gpu", env: str = "", minutes: int = 60):
    """``env`` is KEY=VALUE pairs separated by spaces."""
    pairs = dict(item.split("=", 1) for item in env.split())
    import budget  # local only: the container has no copy of budget.py

    budget.reserve_launch(name, minutes)
    try:
        print("exit", gpu_remote.with_options(timeout=minutes * 60).remote(cmd, pairs, name))
    finally:
        budget.release_launch(name)


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=3600)
def cpu_remote(cmd: str, log_name: str) -> int:
    return _run(cmd, {}, log_name)


@app.local_entrypoint()
def cpu(cmd: str, name: str = "cpu"):
    print("exit", cpu_remote.remote(cmd, name))
