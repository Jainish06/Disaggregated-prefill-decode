"""Colocated baseline: ONE GPU does both batched prefill and continuous-batched decode.

Uses the exact same engine (run_batched_prefill, DecodeBatch) as the disaggregated workers, so the
only variable in the comparison is *where* the phases run. Scheduling is prefill-prioritised
(vLLM v0 default): whenever prompts are waiting, the running decode batch is paused for a
prefill batch. That pause is the prefill->decode interference disaggregation removes.
"""

from __future__ import annotations

import argparse
import asyncio
import time
import traceback
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import SETTINGS
from kv_utils import (
    DecodeBatch, StatsBoard, load_model_and_tokenizer, model_spec, resolve_device,
    run_batched_prefill, sse_event, take_prefill_batch,
)
from scheduling import admit, decode_iteration, fail_all


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


def create_app(args) -> FastAPI:
    device = resolve_device(args.device)
    pending: list[dict] = []
    waiting: list[dict] = []
    work_event = asyncio.Event()
    stats = StatsBoard(device, ["prefill", "decode"])
    state: dict = {}

    async def _scheduler() -> None:
        model, spec, tok = state["model"], state["spec"], state["tokenizer"]
        batch = DecodeBatch(model, spec, device)
        eos = tok.eos_token_id
        while True:
            pf: list[dict] = []
            try:
                room = args.max_batch_size - len(batch) - len(waiting)
                if pending and room > 0:
                    pf = take_prefill_batch(pending, args.max_prefill_tokens, min(args.max_prefill_batch, room))
                    t_start = time.perf_counter()
                    res = await asyncio.to_thread(
                        run_batched_prefill, model, spec, [r["prompt_ids"] for r in pf],
                        [r["temperature"] for r in pf], tok.pad_token_id, device)
                    stats.phases["prefill"].add(res.busy_s, len(pf), sum(res.lens), max(res.lens) * len(pf), res.flops, 0.0)
                    for b, r in enumerate(pf):
                        first = res.first_tokens[b]
                        last = first == eos or r["max_new_tokens"] <= 1
                        r["out_queue"].put_nowait({"token_id": first, "step": 0, "is_last": last,
                                                   "prompt_tokens": res.lens[b],
                                                   "queue_s": t_start - r["t_enqueue"], "prefill_s": res.busy_s,
                                                   "prefill_batch": len(pf)})
                        if not last:
                            r.update(kv_pairs=res.request_kv(b), seq_len=res.lens[b], cur_token=first, step=1)
                            waiting.append(r)
                    del res
                    await admit(batch, waiting, args.max_batch_size, stats)
                    await asyncio.sleep(0)
                    continue

                await admit(batch, waiting, args.max_batch_size, stats)
                if not len(batch):
                    work_event.clear()
                    if pending:
                        continue
                    await work_event.wait()
                    continue
                await decode_iteration(batch, eos, stats)
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                traceback.print_exc()
                fail_all(batch.slots + waiting + pf, exc)
                waiting.clear()
                batch = DecodeBatch(model, spec, device)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        model, tok = await asyncio.to_thread(load_model_and_tokenizer, args.model, args.dtype, device)
        state.update(model=model, tokenizer=tok, spec=model_spec(model))
        task = asyncio.create_task(_scheduler())
        print(f"[baseline] {args.model} on {device} max_batch={args.max_batch_size} "
              f"max_prefill_tokens={args.max_prefill_tokens}")
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(title="Colocated Baseline", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "mode": "baseline_colocated", "device": str(device), "model": args.model,
                "pending": len(pending)}

    @app.get("/stats")
    def get_stats() -> dict:
        return {"role": "baseline", **stats.snapshot()}

    @app.post("/stats/reset")
    def reset_stats() -> dict:
        stats.reset()
        return {"ok": True}

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        rid = uuid.uuid4().hex[:8]
        t_start = time.perf_counter()
        tok = state["tokenizer"]
        out_q: asyncio.Queue = asyncio.Queue()
        slot = {"request_id": rid, "prompt_ids": tok(req.prompt)["input_ids"], "max_new_tokens": req.max_new_tokens,
                "temperature": req.temperature, "out_queue": out_q, "t_enqueue": t_start}
        pending.append(slot)
        work_event.set()

        async def token_stream():
            ids: list[int] = []
            info: dict = {}
            ttft = 0.0
            try:
                while True:
                    msg = await out_q.get()
                    if "error" in msg:
                        yield sse_event({"request_id": rid, "error": msg["error"], "done": True})
                        return
                    if msg["step"] == 0:
                        ttft = time.perf_counter() - t_start
                        info = msg
                    ids.append(msg["token_id"])
                    yield sse_event({"request_id": rid, "token": tok.decode([msg["token_id"]]),
                                     "token_id": msg["token_id"], "step": msg["step"], "done": False})
                    if msg["is_last"]:
                        break
                yield sse_event({
                    "request_id": rid, "done": True, "prompt_tokens": info.get("prompt_tokens", 0),
                    "completion_tokens": len(ids), "ttft_s": ttft, "total_s": time.perf_counter() - t_start,
                    "queue_s": info.get("queue_s", 0.0), "prefill_s": info.get("prefill_s", 0.0),
                    "prefill_batch": info.get("prefill_batch", 1), "kv_wait_s": 0.0,
                    "text": tok.decode(ids, skip_special_tokens=True),
                })
            finally:
                slot["cancelled"] = True

        return StreamingResponse(token_stream(), media_type="text/event-stream")

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Colocated baseline (1 GPU, batched prefill + continuous decode)")
    p.add_argument("--model", default=SETTINGS.model_name)
    p.add_argument("--dtype", default=SETTINGS.dtype)
    p.add_argument("--device", default=None)
    p.add_argument("--host", default=SETTINGS.baseline_host)
    p.add_argument("--port", type=int, default=SETTINGS.baseline_port)
    p.add_argument("--max-batch-size", type=int, default=SETTINGS.max_decode_batch)
    p.add_argument("--max-prefill-tokens", type=int, default=SETTINGS.max_prefill_tokens)
    p.add_argument("--max-prefill-batch", type=int, default=SETTINGS.max_prefill_batch)
    args = p.parse_args()
    uvicorn.run(create_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
