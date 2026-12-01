"""Decode worker (GPU 1): receives KV caches and runs continuous-batched decode.

- KV arrives per prefill *batch* (one flat buffer over HTTP or one/L P2P sends) and is
  copied on a side stream so it never stalls the decode compute stream.
- Requests join a persistent left-padded batch; steady-state decode steps do no KV re-packing.
- decode_stream waits for the KV with a timeout and reports kv_wait_s, the transfer
  latency that was actually *exposed* to the user (zero if fully overlapped).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue as thread_queue
import threading
import time
import traceback
from contextlib import asynccontextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import SETTINGS
from kv_utils import (
    DecodeBatch, StatsBoard, bytes_to_tensor, dist_backend, load_model_and_tokenizer, model_spec,
    resolve_device, resolve_dtype, sse_event, unpack_flat_entry,
)
from scheduling import admit, decode_iteration, fail_all


class DecodeRequest(BaseModel):
    request_id: str
    first_token: int
    prompt_tokens: int | None = None
    max_new_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class KVError(BaseModel):
    request_ids: list[str]
    error: str


def create_app(args) -> FastAPI:
    device = resolve_device(args.device)
    is_cuda = device.type == "cuda"
    arrivals: dict[str, dict] = {}
    recv_q: thread_queue.Queue = thread_queue.Queue()
    waiting: list[dict] = []
    work_event = asyncio.Event()
    stats = StatsBoard(device, ["decode"])
    state: dict = {}

    # ---------------------------------------------------------------- KV arrival bookkeeping
    def _arrival(rid: str) -> dict:
        a = arrivals.get(rid)
        if a is None:
            a = arrivals[rid] = {"event": asyncio.Event(), "t_created": time.perf_counter()}
        return a

    def _complete(rid: str, kv_pairs=None, seq_len=None, error: str | None = None) -> None:
        a = _arrival(rid)
        a.update(kv_pairs=kv_pairs, seq_len=seq_len, error=error, t_arrived=time.perf_counter())
        a["event"].set()

    def _recv_loop(loop: asyncio.AbstractEventLoop) -> None:
        """Dedicated thread: P2P recvs must be issued in the same order the prefill rank sends."""
        spec = state["spec"]
        stream = torch.cuda.Stream(device=device) if is_cuda else None
        while True:
            meta = recv_q.get()
            if meta is None:
                return
            ids = [e["request_id"] for e in meta["entries"]]
            try:
                dtype = resolve_dtype(meta["dtype"])
                if meta["mode"] == "bulk":
                    buf = torch.empty(meta["numel"], dtype=dtype, device=device)
                    if is_cuda:
                        with torch.cuda.stream(stream):
                            dist.recv(buf, src=0)
                        stream.synchronize()
                        buf.record_stream(torch.cuda.current_stream(device))
                    else:
                        dist.recv(buf, src=0)
                    results = [(e["request_id"], unpack_flat_entry(buf, e, spec.n_layers, spec.n_kv_heads, spec.head_dim),
                                e["seq_len"]) for e in meta["entries"]]
                else:  # layerwise: one [2, B, H, S_pad, D] tensor per layer
                    layers = []
                    for _ in range(spec.n_layers):
                        buf = torch.empty(meta["layer_shape"], dtype=dtype, device=device)
                        if is_cuda:
                            with torch.cuda.stream(stream):
                                dist.recv(buf, src=0)
                        else:
                            dist.recv(buf, src=0)
                        layers.append(buf)
                    if is_cuda:
                        stream.synchronize()
                        for buf in layers:
                            buf.record_stream(torch.cuda.current_stream(device))
                    results = []
                    for e in meta["entries"]:
                        b, p = e["b"], e["pad"]
                        kv = [(x[0, b : b + 1, :, p:], x[1, b : b + 1, :, p:]) for x in layers]
                        results.append((e["request_id"], kv, e["seq_len"]))
                for rid, kv, n in results:
                    loop.call_soon_threadsafe(_complete, rid, kv, n, None)
            except Exception as exc:
                traceback.print_exc()
                for rid in ids:
                    loop.call_soon_threadsafe(_complete, rid, None, None, repr(exc))

    async def _janitor() -> None:
        """Drop KV that was delivered but never claimed (client went away)."""
        while True:
            await asyncio.sleep(30)
            now = time.perf_counter()
            for rid in [r for r, a in arrivals.items() if now - a["t_created"] > args.kv_ttl_s]:
                arrivals.pop(rid, None)

    # ---------------------------------------------------------------- decode loop
    async def _decode_loop() -> None:
        batch = DecodeBatch(state["model"], state["spec"], device)
        eos = state["tokenizer"].eos_token_id
        while True:
            try:
                await admit(batch, waiting, args.max_batch_size, stats)
                if not len(batch):
                    work_event.clear()
                    if waiting:
                        continue
                    await work_event.wait()
                    continue
                await decode_iteration(batch, eos, stats)
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                traceback.print_exc()
                fail_all(batch.slots + waiting, exc)
                waiting.clear()
                batch = DecodeBatch(state["model"], state["spec"], device)

    # ---------------------------------------------------------------- lifecycle
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if args.transfer_mode == "nccl":
            os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = args.master_addr, str(args.master_port)
            await asyncio.to_thread(
                dist.init_process_group, backend=dist_backend(device),
                init_method=f"tcp://{args.master_addr}:{args.master_port}", rank=1, world_size=2,
                timeout=timedelta(seconds=300))
            print(f"[decode] process group up (backend={dist_backend(device)}, rank=1)")
        model, tok = await asyncio.to_thread(load_model_and_tokenizer, args.model, args.dtype, device)
        state.update(model=model, tokenizer=tok, spec=model_spec(model),
                     copy_stream=torch.cuda.Stream(device=device) if is_cuda else None)
        recv_thread = None
        if args.transfer_mode == "nccl":
            recv_thread = threading.Thread(target=_recv_loop, args=(asyncio.get_running_loop(),), daemon=True)
            recv_thread.start()
        tasks = [asyncio.create_task(_decode_loop()), asyncio.create_task(_janitor())]
        print(f"[decode] {args.model} on {device} transfer={args.transfer_mode} max_batch={args.max_batch_size}")
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            if recv_thread is not None:
                recv_q.put(None)
            if dist.is_initialized():
                dist.destroy_process_group()

    app = FastAPI(title="Decode Worker", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "role": "decode", "device": str(device), "model": args.model,
                "transfer_mode": args.transfer_mode, "max_batch_size": args.max_batch_size,
                "waiting": len(waiting), "pending_kv": len(arrivals)}

    @app.get("/stats")
    def get_stats() -> dict:
        return {"role": "decode", **stats.snapshot()}

    @app.post("/stats/reset")
    def reset_stats() -> dict:
        stats.reset()
        return {"ok": True}

    @app.post("/register_kv_batch")
    async def register_kv_batch(request: Request) -> dict:
        meta = json.loads(request.headers["X-KV-Meta"])
        payload = await request.body()
        spec = state["spec"]
        t0 = time.perf_counter()
        flat = await asyncio.to_thread(bytes_to_tensor, payload, resolve_dtype(meta["dtype"]), device, state["copy_stream"])
        stats.extra["kv_h2d_s"] = stats.extra.get("kv_h2d_s", 0.0) + time.perf_counter() - t0
        for e in meta["entries"]:
            _complete(e["request_id"], unpack_flat_entry(flat, e, spec.n_layers, spec.n_kv_heads, spec.head_dim), e["seq_len"])
        return {"status": "ok", "n": len(meta["entries"])}

    @app.post("/prepare_nccl_recv")
    async def prepare_nccl_recv(request: Request) -> dict:
        meta = await request.json()
        for e in meta["entries"]:
            _arrival(e["request_id"])
        recv_q.put(meta)
        return {"status": "ready"}

    @app.post("/kv_error")
    async def kv_error(err: KVError) -> dict:
        for rid in err.request_ids:
            _complete(rid, error=err.error)
        return {"ok": True}

    @app.post("/decode_stream")
    async def decode_stream(req: DecodeRequest):
        a = _arrival(req.request_id)
        t_wait = time.perf_counter()
        try:
            await asyncio.wait_for(a["event"].wait(), timeout=args.kv_timeout_s)
        except asyncio.TimeoutError:
            arrivals.pop(req.request_id, None)
            raise HTTPException(504, f"KV for {req.request_id} did not arrive in {args.kv_timeout_s}s")
        arrivals.pop(req.request_id, None)
        kv_wait_s = time.perf_counter() - t_wait
        if a.get("error"):
            raise HTTPException(502, f"KV transfer failed: {a['error']}")

        tok = state["tokenizer"]
        out_q: asyncio.Queue = asyncio.Queue()
        slot = {"request_id": req.request_id, "kv_pairs": a["kv_pairs"], "seq_len": a["seq_len"],
                "cur_token": req.first_token, "temperature": req.temperature, "step": 1,
                "max_new_tokens": req.max_new_tokens, "out_queue": out_q}
        done_early = req.max_new_tokens <= 1 or req.first_token == tok.eos_token_id
        if not done_early:
            waiting.append(slot)
            work_event.set()

        async def token_stream():
            ids: list[int] = []
            try:
                while not done_early:
                    msg = await out_q.get()
                    if "error" in msg:
                        yield sse_event({"request_id": req.request_id, "error": msg["error"], "done": True})
                        return
                    ids.append(msg["token_id"])
                    yield sse_event({"request_id": req.request_id, "token": tok.decode([msg["token_id"]]),
                                     "token_id": msg["token_id"], "step": msg["step"], "done": False})
                    if msg["is_last"]:
                        break
                yield sse_event({"request_id": req.request_id, "done": True, "decoded_ids": ids, "kv_wait_s": kv_wait_s})
            finally:
                slot["cancelled"] = True  # client disconnect -> free the batch slot next step

        return StreamingResponse(token_stream(), media_type="text/event-stream")

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Decode worker (continuous batching)")
    p.add_argument("--model", default=SETTINGS.model_name)
    p.add_argument("--dtype", default=SETTINGS.dtype)
    p.add_argument("--device", default=None)
    p.add_argument("--host", default=SETTINGS.decode_host)
    p.add_argument("--port", type=int, default=SETTINGS.decode_port)
    p.add_argument("--transfer-mode", choices=["http", "nccl"], default=SETTINGS.transfer_mode)
    p.add_argument("--master-addr", default=SETTINGS.nccl_master_addr)
    p.add_argument("--master-port", default=SETTINGS.nccl_master_port)
    p.add_argument("--max-batch-size", type=int, default=SETTINGS.max_decode_batch)
    p.add_argument("--kv-timeout-s", type=float, default=120.0)
    p.add_argument("--kv-ttl-s", type=float, default=300.0)
    args = p.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
