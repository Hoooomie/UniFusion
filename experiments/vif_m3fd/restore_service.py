"""Restart a recorded local T1 vLLM invocation after the GPUs are free."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
SERVER = "http://127.0.0.1:8000"


def main():
    saved = Path(sys.argv[1]).resolve()
    saved.relative_to(ROOT)
    launch = json.loads((saved / "launch.json").read_text())
    args = launch["argv"]
    if args[1:3] != ["/tmp/t1-vllm-runtime/bin/vllm", "serve"]:
        raise ValueError("Unexpected recorded service executable.")
    if not Path(args[0]).is_file():
        raise FileNotFoundError("The original vLLM runtime could not be found.")
    if shutil.disk_usage(ROOT).free < 30 * 1024**3:
        raise RuntimeError("Insufficient space for service initialization.")
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    )
    free_mib = [int(line.strip()) for line in gpu_info.splitlines()]
    if len(free_mib) != 8 or min(free_mib) < 37000:
        raise RuntimeError(f"The eight GPUs are not free for restoration: {free_mib}")
    env = os.environ.copy()
    env.update(launch["environment"])
    cache = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else saved / "cache"
    cache.relative_to(ROOT)
    cache.mkdir(exist_ok=True)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        SETUPTOOLS_USE_DISTUTILS="local",
        XDG_CACHE_HOME=str(cache),
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        HF_HOME=str(cache / "huggingface"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        CUDA_CACHE_PATH=str(cache / "nvidia"),
        TMPDIR=str(ROOT / ".experiment-tmp"),
    )
    with (saved / "restart.log").open("ab") as log:
        process = subprocess.Popen(
            args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    (saved / "restart.pid").write_text(f"{process.pid}\n")
    print(f"Started recorded vLLM configuration, PID {process.pid}.", flush=True)
    started = monotonic()
    while monotonic() - started < 900:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {process.returncode}; see restart.log.")
        try:
            with urlopen(SERVER + "/health", timeout=5) as response:
                if response.status == 200:
                    break
        except (URLError, TimeoutError):
            pass
        sleep(5)
    else:
        raise TimeoutError("vLLM health probe did not pass within 15 minutes.")
    model = args[args.index("--served-model-name") + 1]
    request = Request(SERVER + "/v1/chat/completions", method="POST",
                      data=json.dumps(dict(model=model, messages=[dict(role="user", content="Reply OK.")], max_tokens=16)).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
        if not result.get("choices"):
            raise RuntimeError("vLLM health responded but the inference probe returned no choices.")
    recovery = dict(pid=process.pid, seconds=monotonic() - started, health_ok=True, inference_ok=True, gpu_count=8)
    (saved / "recovery.json").write_text(json.dumps(recovery, indent=2) + "\n")
    print(f"vLLM health and inference verified in {recovery['seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
