"""Prefill worker (GPU 0): batched prefill + asynchronous KV hand-off to the decode worker.

Request path:
  /prefill -> queue -> scheduler forms a padded-token-budget batch -> ONE forward pass
  -> first tokens are returned to the router immediately (TTFT does not wait for KV transfer)
  -> KV for the whole batch is packed into one flat buffer and shipped in the background
     (HTTP or torch.distributed P2P), overlapping with the next prefill batch.

Optional layer-wise mode (--transfer-mode nccl, default on): each decoder layer's KV is sent on a
side CUDA stream while the next layer computes (DistServe/Splitwise-style pipelining).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import timedelta

import httpx
import torch
import torch.distributed as dist
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from config import SETTINGS
from kv_utils import (
    StatsBoard, dist_backend, dtype_name, get_layer_kv, load_model_and_tokenizer, model_spec,
    pack_batch_flat, resolve_device, run_batched_prefill, take_prefill_batch, tensor_to_bytes,
)
from scheduling import fail_all


class PrefillRequest(BaseModel):
    request_id: str
    prompt: str
    temperature: float = 0.0
    skip_kv_transfer: bool = False


def create_app(args) -> FastAPI:
    device = resolve_device(args.device)
    is_cuda = device.type == "cuda"
    queue: list[dict] = []
    work_event = asyncio.Event()
    nccl_lock = asyncio.Lock()               # P2P ops must be issued in the same order on both ranks
    xfer_slots = asyncio.Semaphore(args.max_inflight_transfers)
    stats = StatsBoard(device, ["prefill"])
    state: dict = {}
    layerwise = args.transfer_mode == "nccl" and not args.no_layerwise

    # ---------------------------------------------------------------- compute (runs in a thread)
    def _compute(batch: list[dict], with_hook: bool):
        model, spec = state["model"], state["spec"]
        hook = None
        if with_hook:
            xfer = state["xfer_stream"]

            def hook(cache, idx):
                k, v = get_layer_kv(cache, idx)
                kv = torch.stack([k, v], 0)  # [2, B, H_kv, S_pad, D]
                if is_cuda:
                    with torch.cuda.stream(xfer):
                        xfer.wait_stream(torch.cuda.default_stream(device))
                        kv.record_stream(xfer)
                        dist.send(kv, dst=1)
                else:
                    dist.send(kv, dst=1)

        res = run_batched_prefill(
            model, spec, [r["prompt_ids"] for r in batch], [r["temperature"] for r in batch],
            state["tokenizer"].pad_token_id, device, layer_hook=hook,
        )
        real = sum(res.lens)
        stats.phases["prefill"].add(res.busy_s, len(batch), real, max(res.lens) * len(batch), res.flops, 0.0)

        flat, entries, ready = None, [], None
        keep = [b for b, r in enumerate(batch) if not r["skip_kv_transfer"]]
        if keep and not with_hook:
            flat, entries = pack_batch_flat(res, keep)
            for e, b in zip(entries, keep):
                e["request_id"] = batch[b]["request_id"]
            if is_cuda:
                ready = torch.cuda.Event()
                ready.record()
        return res, flat, entries, ready

    def _send_bulk(flat: torch.Tensor, ready) -> None:
        if is_cuda:
            xfer = state["xfer_stream"]
            with torch.cuda.stream(xfer):
                xfer.wait_event(ready)
                flat.record_stream(xfer)
                dist.send(flat, dst=1)
            xfer.synchronize()
        else:
            dist.send(flat, dst=1)

    # ---------------------------------------------------------------- transfer (async)
    async def _transfer(flat: torch.Tensor, entries: list[dict], ready) -> float:
        http: httpx.AsyncClient = state["http"]
        meta = {"mode": "bulk", "dtype": dtype_name(flat.dtype), "numel": flat.numel(), "entries": entries}
        t0 = time.perf_counter()
        try:
            async with xfer_slots:
                if args.transfer_mode == "http":
                    payload = await asyncio.to_thread(tensor_to_bytes, flat, state.get("xfer_stream"), ready)
                    r = await http.post(f"{args.decode_url}/register_kv_batch", content=payload,
                                        headers={"Content-Type": "application/octet-stream", "X-KV-Meta": json.dumps(meta)})
                    r.raise_for_status()
                else:
                    async with nccl_lock:
                        r = await http.post(f"{args.decode_url}/prepare_nccl_recv", json=meta)
                        r.raise_for_status()
                        await asyncio.to_thread(_send_bulk, flat, ready)
        except Exception as exc:  # tell decode so waiting streams fail fast instead of timing out
            ids = [e["request_id"] for e in entries]
            try:
                await http.post(f"{args.decode_url}/kv_error", json={"request_ids": ids, "error": repr(exc)})
            except Exception:
                pass
            raise
        dt = time.perf_counter() - t0
        stats.extra["kv_transfers"] = stats.extra.get("kv_transfers", 0) + 1
        stats.extra["kv_bytes"] = stats.extra.get("kv_bytes", 0) + flat.numel() * flat.element_size()
        stats.extra["kv_transfer_s"] = stats.extra.get("kv_transfer_s", 0.0) + dt
        return dt

    def _resolve(batch: list[dict], res, t_batch_start: float, kv_transfer_s: float | None) -> None:
        tok = state["tokenizer"]
        spec = state["spec"]
        for b, r in enumerate(batch):
            if r["future"].done():
                continue
            r["future"].set_result({
                "request_id": r["request_id"],
                "first_token": res.first_tokens[b],
                "first_token_text": tok.decode([res.first_tokens[b]], skip_special_tokens=False),
                "prompt_tokens": res.lens[b],
                "queue_s": t_batch_start - r["t_enqueue"],
                "prefill_s": res.busy_s,
                "prefill_batch": len(batch),
                "kv_bytes": res.lens[b] * spec.kv_bytes_per_token,
                "kv_transfer_s": kv_transfer_s,
            })

    def _log_transfer_failure(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is not None:
            print(f"[prefill] KV transfer failed: {task.exception()!r}")

    # ---------------------------------------------------------------- scheduler loop
    async def _scheduler() -> None:
        http: httpx.AsyncClient = state["http"]
        spec = state["spec"]
        while True:
            if not queue:
                work_event.clear()
                await work_event.wait()
                continue
            if args.batch_wait_ms > 0:
                await asyncio.sleep(args.batch_wait_ms / 1000.0)
            batch = take_prefill_batch(queue, args.max_prefill_tokens, args.max_prefill_batch)
            t_start = time.perf_counter()
            try:
                keep = [b for b, r in enumerate(batch) if not r["skip_kv_transfer"]]
                if layerwise and keep:
                    s_pad = max(len(r["prompt_ids"]) for r in batch)
                    meta = {
                        "mode": "layerwise",
                        "dtype": dtype_name(spec.dtype),
                        "layer_shape": [2, len(batch), spec.n_kv_heads, s_pad, spec.head_dim],
                        "entries": [{"request_id": batch[b]["request_id"], "b": b,
                                     "pad": s_pad - len(batch[b]["prompt_ids"]),
                                     "seq_len": len(batch[b]["prompt_ids"])} for b in keep],
                    }
                    async with nccl_lock:
                        r = await http.post(f"{args.decode_url}/prepare_nccl_recv", json=meta)
                        r.raise_for_status()
                        res, *_ = await asyncio.to_thread(_compute, batch, True)
                        _resolve(batch, res, t_start, None)  # first token leaves before the transfer tail
                        if is_cuda:
                            await asyncio.to_thread(state["xfer_stream"].synchronize)
                    continue

                res, flat, entries, ready = await asyncio.to_thread(_compute, batch, False)
                if flat is None:
                    _resolve(batch, res, t_start, None)
                elif args.sync_transfer:  # A/B switch: old behaviour (TTFT includes KV transfer)
                    dt = await _transfer(flat, entries, ready)
                    _resolve(batch, res, t_start, dt)
                else:
                    _resolve(batch, res, t_start, None)
                    task = asyncio.create_task(_transfer(flat, entries, ready))
                    task.add_done_callback(_log_transfer_failure)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                fail_all(batch, exc)

    # ---------------------------------------------------------------- lifecycle
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if args.transfer_mode == "nccl":
            os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = args.master_addr, str(args.master_port)
            dist.init_process_group(backend=dist_backend(device), init_method=f"tcp://{args.master_addr}:{args.master_port}",
                                    rank=0, world_size=2, timeout=timedelta(seconds=300))
            print(f"[prefill] process group up (backend={dist_backend(device)}, rank=0)")
        model, tok = await asyncio.to_thread(load_model_and_tokenizer, args.model, args.dtype, device)
        state.update(model=model, tokenizer=tok, spec=model_spec(model),
                     xfer_stream=torch.cuda.Stream(device=device) if is_cuda else None,
                     http=httpx.AsyncClient(timeout=120.0, limits=httpx.Limits(max_connections=256)))
        sched = asyncio.create_task(_scheduler())
        print(f"[prefill] {args.model} on {device} transfer={args.transfer_mode} layerwise={layerwise} "
              f"max_prefill_tokens={args.max_prefill_tokens} async_transfer={not args.sync_transfer}")
        try:
            yield
        finally:
            sched.cancel()
            await state["http"].aclose()
            if dist.is_initialized():
                dist.destroy_process_group()

    app = FastAPI(title="Prefill Worker", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "role": "prefill", "device": str(device), "model": args.model,
                "transfer_mode": args.transfer_mode, "layerwise": layerwise, "queue": len(queue)}

    @app.get("/stats")
    def get_stats() -> dict:
        return {"role": "prefill", **stats.snapshot()}

    @app.post("/stats/reset")
    def reset_stats() -> dict:
        stats.reset()
        return {"ok": True}

    @app.post("/prefill")
    async def prefill(req: PrefillRequest) -> dict:
        ids = state["tokenizer"](req.prompt)["input_ids"]
        fut = asyncio.get_running_loop().create_future()
        queue.append({"request_id": req.request_id, "prompt_ids": ids, "temperature": req.temperature,
                      "skip_kv_transfer": req.skip_kv_transfer, "future": fut, "t_enqueue": time.perf_counter()})
        work_event.set()
        return await fut

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Prefill worker (batched prefill, async KV hand-off)")
    p.add_argument("--model", default=SETTINGS.model_name)
    p.add_argument("--dtype", default=SETTINGS.dtype)
    p.add_argument("--device", default=None)
    p.add_argument("--host", default=SETTINGS.prefill_host)
    p.add_argument("--port", type=int, default=SETTINGS.prefill_port)
    p.add_argument("--decode-url", default=f"http://{SETTINGS.decode_host}:{SETTINGS.decode_port}")
    p.add_argument("--transfer-mode", choices=["http", "nccl"], default=SETTINGS.transfer_mode)
    p.add_argument("--master-addr", default=SETTINGS.nccl_master_addr)
    p.add_argument("--master-port", default=SETTINGS.nccl_master_port)
    p.add_argument("--no-layerwise", action="store_true", help="nccl mode: one bulk send per batch instead of per layer")
    p.add_argument("--max-prefill-tokens", type=int, default=SETTINGS.max_prefill_tokens,
                   help="padded-token budget per prefill batch (B * max_len)")
    p.add_argument("--max-prefill-batch", type=int, default=SETTINGS.max_prefill_batch)
    p.add_argument("--batch-wait-ms", type=float, default=0.0, help="linger to grow batches (trades TTFT for MFU)")
    p.add_argument("--sync-transfer", action="store_true", help="hold first token until KV transfer completes (old behaviour)")
    p.add_argument("--max-inflight-transfers", type=int, default=8)
    args = p.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
