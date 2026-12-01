"""Router: /generate -> prefill worker (first token) -> decode worker (remaining tokens, SSE).

The first token is streamed to the client as soon as the prefill worker returns it; the KV
transfer to the decode worker happens in the background, so TTFT = queue + prefill compute.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import SETTINGS
from kv_utils import sse_event


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


def create_app(prefill_url: str, decode_url: str) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["http"] = httpx.AsyncClient(timeout=300.0, limits=httpx.Limits(max_connections=512, max_keepalive_connections=256))
        try:
            yield
        finally:
            await state["http"].aclose()

    app = FastAPI(title="Disaggregated Router", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        http: httpx.AsyncClient = state["http"]
        ok = {}
        for name, url in (("prefill", prefill_url), ("decode", decode_url)):
            try:
                ok[name] = (await http.get(f"{url}/health", timeout=2.0)).status_code == 200
            except Exception:
                ok[name] = False
        return {"status": "ok" if all(ok.values()) else "degraded", **{f"{k}_healthy": v for k, v in ok.items()}}

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        rid = uuid.uuid4().hex[:8]
        t_start = time.perf_counter()
        http: httpx.AsyncClient = state["http"]

        async def token_stream():
            try:
                r = await http.post(f"{prefill_url}/prefill", json={
                    "request_id": rid, "prompt": req.prompt, "temperature": req.temperature,
                    "skip_kv_transfer": req.max_new_tokens <= 1})
                r.raise_for_status()
                p = r.json()
            except Exception as exc:
                yield sse_event({"request_id": rid, "error": f"prefill failed: {exc!r}", "done": True})
                return
            ttft = time.perf_counter() - t_start
            yield sse_event({"request_id": rid, "token": p["first_token_text"], "token_id": p["first_token"],
                             "step": 0, "done": False})

            n, texts, kv_wait = 1, [p["first_token_text"]], 0.0
            if req.max_new_tokens > 1:
                try:
                    async with http.stream("POST", f"{decode_url}/decode_stream", json={
                            "request_id": rid, "first_token": p["first_token"], "prompt_tokens": p["prompt_tokens"],
                            "max_new_tokens": req.max_new_tokens, "temperature": req.temperature}) as d:
                        if d.status_code != 200:
                            body = (await d.aread()).decode()
                            yield sse_event({"request_id": rid, "error": f"decode {d.status_code}: {body}", "done": True})
                            return
                        async for line in d.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            payload = json.loads(line[6:])
                            if payload.get("error"):
                                yield sse_event(payload)
                                return
                            if payload.get("done"):
                                kv_wait = payload.get("kv_wait_s", 0.0)
                                break
                            n += 1
                            texts.append(payload.get("token", ""))
                            yield f"{line}\n\n"  # forward as-is, no re-encode
                except Exception as exc:
                    yield sse_event({"request_id": rid, "error": f"decode failed: {exc!r}", "done": True})
                    return

            yield sse_event({
                "request_id": rid, "done": True, "prompt_tokens": p["prompt_tokens"], "completion_tokens": n,
                "ttft_s": ttft, "total_s": time.perf_counter() - t_start, "queue_s": p["queue_s"],
                "prefill_s": p["prefill_s"], "prefill_batch": p["prefill_batch"], "kv_bytes": p["kv_bytes"],
                "kv_transfer_s": p.get("kv_transfer_s"), "kv_wait_s": kv_wait, "text": "".join(texts),
            })

        return StreamingResponse(token_stream(), media_type="text/event-stream")

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Disaggregated prefill/decode router")
    p.add_argument("--host", default=SETTINGS.router_host)
    p.add_argument("--port", type=int, default=SETTINGS.router_port)
    p.add_argument("--prefill-url", default=f"http://{SETTINGS.prefill_host}:{SETTINGS.prefill_port}")
    p.add_argument("--decode-url", default=f"http://{SETTINGS.decode_host}:{SETTINGS.decode_port}")
    args = p.parse_args()
    uvicorn.run(create_app(args.prefill_url, args.decode_url), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
