"""Launch decode worker, prefill worker and router (one host, two GPUs)."""

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request

from config import SETTINGS


def wait_for_health(url: str, name: str, procs: list, timeout_s: float = 300.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if any(p.poll() is not None for p in procs):
            raise SystemExit(f"[launcher] a child exited while waiting for {name}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[launcher] {name} healthy at {url}")
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {name} at {url}")


def main() -> None:
    p = argparse.ArgumentParser(description="Launch disaggregated prefill + decode + router")
    p.add_argument("--model", default=SETTINGS.model_name)
    p.add_argument("--dtype", default=SETTINGS.dtype)
    p.add_argument("--transfer-mode", choices=["http", "nccl"], default=SETTINGS.transfer_mode)
    p.add_argument("--prefill-gpu", default="0")
    p.add_argument("--decode-gpu", default="1")
    p.add_argument("--cpu", action="store_true", help="run both workers on CPU (dev/correctness only; nccl->gloo)")
    p.add_argument("--prefill-port", type=int, default=SETTINGS.prefill_port)
    p.add_argument("--decode-port", type=int, default=SETTINGS.decode_port)
    p.add_argument("--router-port", type=int, default=SETTINGS.router_port)
    p.add_argument("--master-port", default=SETTINGS.nccl_master_port)
    p.add_argument("--max-prefill-tokens", type=int, default=SETTINGS.max_prefill_tokens)
    p.add_argument("--max-prefill-batch", type=int, default=SETTINGS.max_prefill_batch)
    p.add_argument("--max-batch-size", type=int, default=SETTINGS.max_decode_batch)
    p.add_argument("--batch-wait-ms", type=float, default=0.0)
    p.add_argument("--sync-transfer", action="store_true")
    p.add_argument("--no-layerwise", action="store_true")
    args = p.parse_args()

    if args.transfer_mode == "nccl" and not args.cpu and args.prefill_gpu == args.decode_gpu:
        raise SystemExit("nccl mode needs two distinct GPUs (NCCL refuses two ranks on one device). Use --transfer-mode http.")

    here = os.path.dirname(os.path.abspath(__file__))
    decode_url = f"http://{SETTINGS.decode_host}:{args.decode_port}"
    prefill_url = f"http://{SETTINGS.prefill_host}:{args.prefill_port}"
    common = ["--model", args.model, "--dtype", args.dtype, "--transfer-mode", args.transfer_mode,
              "--master-port", str(args.master_port)] + (["--device", "cpu"] if args.cpu else [])

    def env_for(gpu: str) -> dict:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "" if args.cpu else gpu
        return env

    procs: list[subprocess.Popen] = []

    def shutdown(*_):
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    procs.append(subprocess.Popen([sys.executable, os.path.join(here, "decode_worker.py"), *common,
                                   "--port", str(args.decode_port), "--max-batch-size", str(args.max_batch_size)],
                                  env=env_for(args.decode_gpu)))
    prefill_cmd = [sys.executable, os.path.join(here, "prefill_worker.py"), *common, "--port", str(args.prefill_port),
                   "--decode-url", decode_url, "--max-prefill-tokens", str(args.max_prefill_tokens),
                   "--max-prefill-batch", str(args.max_prefill_batch), "--batch-wait-ms", str(args.batch_wait_ms)]
    prefill_cmd += ["--sync-transfer"] if args.sync_transfer else []
    prefill_cmd += ["--no-layerwise"] if args.no_layerwise else []
    procs.append(subprocess.Popen(prefill_cmd, env=env_for(args.prefill_gpu)))

    wait_for_health(f"{decode_url}/health", "decode_worker", procs)
    wait_for_health(f"{prefill_url}/health", "prefill_worker", procs)
    procs.append(subprocess.Popen([sys.executable, os.path.join(here, "router.py"), "--port", str(args.router_port),
                                   "--prefill-url", prefill_url, "--decode-url", decode_url]))
    wait_for_health(f"http://{SETTINGS.router_host}:{args.router_port}/health", "router", procs)
    print(f"[launcher] ready: POST http://{SETTINGS.router_host}:{args.router_port}/generate")

    while True:
        for proc in procs:
            if proc.poll() is not None:
                print(f"[launcher] child exited with code {proc.returncode}")
                shutdown()
        time.sleep(1.0)


if __name__ == "__main__":
    main()
