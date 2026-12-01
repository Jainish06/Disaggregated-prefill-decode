"""Least-outstanding-requests proxy over N colocated baseline replicas.

The split uses 2 GPUs, so the fair control is 2 colocated replicas (one per GPU), not 1:
    CUDA_VISIBLE_DEVICES=0 python baseline.py --port 8000 &
    CUDA_VISIBLE_DEVICES=1 python baseline.py --port 8010 &
    python baseline_lb.py --backends http://127.0.0.1:8000,http://127.0.0.1:8010 --port 8020
    python benchmark.py --url http://127.0.0.1:8020 --label baseline_x2 --num-gpus 2 \
        --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010
"""

import argparse

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


def create_app(backends: list[str]) -> FastAPI:
    inflight = {b: 0 for b in backends}
    client = httpx.AsyncClient(timeout=600.0, limits=httpx.Limits(max_connections=1024))
    app = FastAPI(title="Baseline LB")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "backends": inflight}

    @app.post("/generate")
    async def generate(request: Request):
        body = await request.body()
        backend = min(backends, key=lambda b: inflight[b])
        inflight[backend] += 1

        async def relay():
            try:
                async with client.stream("POST", f"{backend}/generate", content=body,
                                         headers={"content-type": "application/json"}) as r:
                    async for chunk in r.aiter_raw():
                        yield chunk
            finally:
                inflight[backend] -= 1

        return StreamingResponse(relay(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8020)
    a = ap.parse_args()
    uvicorn.run(create_app([b.strip() for b in a.backends.split(",")]), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
