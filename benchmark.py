"""Load generator: closed-loop concurrency sweep or open-loop Poisson sweep.

Per load level it records client-side TTFT / TPOT / ITL / throughput / SLO goodput, and (with
--stats-urls) server-side prefill MFU, decode MBU, batch sizes and GPU busy % for every worker.
Use --num-gpus to normalise throughput (split uses 2 GPUs, baseline 1).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from typing import Any

import httpx
import numpy as np
from tabulate import tabulate

BASE_PARAGRAPH = (
    "Large language models generate text in two distinct phases: prefill, which processes "
    "all prompt tokens in parallel and is compute-bound, and decode, which generates one "
    "token at a time while reading the entire KV cache from HBM and is memory-bandwidth-bound. "
)


def make_prompt(approx_words: int, idx: int) -> str:
    words = BASE_PARAGRAPH.split()
    body = " ".join((words * (approx_words // len(words) + 1))[:approx_words])
    return f"Request {idx}. Summarize the key systems insight in the following text:\n\n{body}\n\nSummary:"


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


async def run_single_request(client: httpx.AsyncClient, url: str, prompt: str, max_new_tokens: int) -> dict[str, Any]:
    t_start = time.perf_counter()
    times: list[float] = []
    summary: dict[str, Any] = {}
    error = None
    try:
        async with client.stream("POST", f"{url}/generate",
                                 json={"prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": 0.0}) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line[6:])
                if payload.get("error"):
                    error = payload["error"]
                elif payload.get("done"):
                    summary = payload
                else:
                    times.append(time.perf_counter())
    except Exception as exc:
        error = repr(exc)
    t_end = time.perf_counter()
    n_dec = max(0, len(times) - 1)
    dec_s = times[-1] - times[0] if n_dec else 0.0
    return {
        "error": error,
        "ttft_ms": ((times[0] if times else t_end) - t_start) * 1000.0,
        "tpot_ms": dec_s / n_dec * 1000.0 if n_dec else 0.0,
        "itls_ms": [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))],
        "completion_tokens": len(times),
        "prompt_tokens": summary.get("prompt_tokens", 0),
        "queue_ms": (summary.get("queue_s") or 0.0) * 1000.0,
        "prefill_ms": (summary.get("prefill_s") or 0.0) * 1000.0,
        "prefill_batch": summary.get("prefill_batch", 1),
        "kv_wait_ms": (summary.get("kv_wait_s") or 0.0) * 1000.0,
    }


async def stats_call(client: httpx.AsyncClient, urls: list[str], reset: bool) -> list[dict]:
    out = []
    for u in urls:
        try:
            r = await (client.post(f"{u}/stats/reset") if reset else client.get(f"{u}/stats"))
            out.append(r.json())
        except Exception as exc:
            out.append({"error": repr(exc)})
    return out


def fold_server_stats(snaps: list[dict]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    walls = []
    for s in snaps:
        phases = s.get("phases", {})
        if "prefill" in phases:
            p = phases["prefill"]
            row["prefill_mfu_pct"] = p.get("mfu_busy_pct")
            row["prefill_tflops"] = p.get("achieved_tflops")
            row["prefill_avg_batch"] = p.get("avg_batch")
            row["prefill_pad_waste_pct"] = p.get("padding_waste_pct")
        if "decode" in phases:
            d = phases["decode"]
            row["decode_mbu_pct"] = d.get("mbu_busy_pct")
            row["decode_mfu_pct"] = d.get("mfu_busy_pct")
            row["decode_gbs"] = d.get("achieved_gbs")
            row["decode_avg_batch"] = d.get("avg_batch")
        row[f"{s.get('role', '?')}_gpu_busy_pct"] = s.get("gpu_busy_pct")
        if s.get("mfu_wall_pct") is not None:
            walls.append(s["mfu_wall_pct"])
    row["mfu_wall_pct_per_gpu"] = float(np.mean(walls)) if walls else None
    return row


def summarize(load_label: str, load_value: float, results: list[dict], wall_s: float, args) -> dict[str, Any]:
    ok = [r for r in results if not r["error"]]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] > 0]
    itls = [x for r in ok for x in r["itls_ms"]]
    toks = sum(r["completion_tokens"] for r in ok)
    met = [r for r in ok if r["ttft_ms"] <= args.ttft_slo_ms and r["tpot_ms"] <= args.tpot_slo_ms]
    return {
        "load_type": load_label, "load_value": load_value, "num_requests": len(results), "errors": len(results) - len(ok),
        "wall_s": wall_s,
        "system_tok_per_s": toks / wall_s if wall_s else 0.0,
        "tok_per_s_per_gpu": toks / wall_s / args.num_gpus if wall_s else 0.0,
        "ttft_p50_ms": pct(ttfts, 50), "ttft_p95_ms": pct(ttfts, 95), "ttft_p99_ms": pct(ttfts, 99),
        "tpot_p50_ms": pct(tpots, 50), "tpot_p95_ms": pct(tpots, 95),
        "itl_p50_ms": pct(itls, 50), "itl_p95_ms": pct(itls, 95), "itl_p99_ms": pct(itls, 99),
        "queue_p50_ms": pct([r["queue_ms"] for r in ok], 50),
        "prefill_compute_p50_ms": pct([r["prefill_ms"] for r in ok], 50),
        "kv_wait_p95_ms": pct([r["kv_wait_ms"] for r in ok], 95),
        "slo_attainment_pct": 100.0 * len(met) / len(results) if results else 0.0,
        "goodput_rps": len(met) / wall_s if wall_s else 0.0,
        "goodput_rps_per_gpu": len(met) / wall_s / args.num_gpus if wall_s else 0.0,
    }


async def bench_level(args, label: str, value: float, stats_urls: list[str]) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=1024, max_keepalive_connections=512)
    async with httpx.AsyncClient(timeout=600.0, limits=limits) as client:
        await run_single_request(client, args.url, make_prompt(64, 0), 8)  # warmup
        await stats_call(client, stats_urls, reset=True)

        def words(i: int) -> int:
            return args.prompt_words if (not args.mixed_prompts or i % 2 == 0) else max(64, args.prompt_words // 6)

        t0 = time.perf_counter()
        if label == "concurrency":
            sem = asyncio.Semaphore(int(value))
            n_req = 4 if value == 1 else int(value) * args.requests_multiplier

            async def one(i):
                async with sem:
                    return await run_single_request(client, args.url, make_prompt(words(i), i), args.max_new_tokens)
            results = await asyncio.gather(*(one(i) for i in range(n_req)))
        else:
            rng = random.Random(42)
            tasks, i = [], 0
            while time.perf_counter() - t0 < args.poisson_duration:
                tasks.append(asyncio.create_task(run_single_request(client, args.url, make_prompt(words(i), i), args.max_new_tokens)))
                i += 1
                await asyncio.sleep(rng.expovariate(value))
            results = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
        snaps = await stats_call(client, stats_urls, reset=False)

    row = summarize(label, value, results, wall, args)
    row.update(fold_server_stats(snaps))
    row["server_stats"] = snaps
    return row


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Disaggregated vs colocated benchmark")
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=["concurrency", "poisson"], default="concurrency")
    ap.add_argument("--concurrencies", default="1,10,25,50")
    ap.add_argument("--rates", default="1,2,4,8,12")
    ap.add_argument("--poisson-duration", type=float, default=30.0)
    ap.add_argument("--requests-multiplier", type=int, default=4)
    ap.add_argument("--prompt-words", type=int, default=450)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--mixed-prompts", action="store_true")
    ap.add_argument("--ttft-slo-ms", type=float, default=350.0)
    ap.add_argument("--tpot-slo-ms", type=float, default=40.0)
    ap.add_argument("--num-gpus", type=int, default=1, help="GPUs used by this config (baseline 1, split 2)")
    ap.add_argument("--stats-urls", default="", help="comma list of worker URLs exposing /stats (e.g. :8001,:8002)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    stats_urls = [u.strip() for u in args.stats_urls.split(",") if u.strip()]
    label = "concurrency" if args.mode == "concurrency" else "rate_rps"
    levels = [float(x) for x in (args.concurrencies if args.mode == "concurrency" else args.rates).split(",") if x.strip()]
    rows = []
    for v in levels:
        print(f"[bench:{args.label}] {label}={v:g} ...", flush=True)
        rows.append(asyncio.run(bench_level(args, label, v, stats_urls)))

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.label}_{args.mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"label": args.label, "mode": args.mode, "num_gpus": args.num_gpus, "config": vars(args), "rows": rows}, f, indent=2)

    table = [[fmt(r["load_value"], 0), r["num_requests"], r["errors"], fmt(r["ttft_p50_ms"]), fmt(r["ttft_p95_ms"]),
              fmt(r["tpot_p50_ms"]), fmt(r["itl_p95_ms"]), fmt(r["system_tok_per_s"]), fmt(r["tok_per_s_per_gpu"]),
              f"{r['slo_attainment_pct']:.0f}%", fmt(r.get("prefill_mfu_pct")), fmt(r.get("decode_mbu_pct")),
              fmt(r.get("kv_wait_p95_ms"))] for r in rows]
    headers = ["Load", "Reqs", "Err", "TTFT p50", "TTFT p95", "TPOT p50", "ITL p95", "tok/s", "tok/s/GPU",
               "SLO", "Prefill MFU%", "Decode MBU%", "KV wait p95"]
    print(f"\n{args.label} -> {out_path}")
    print(tabulate(table, headers=headers, tablefmt="github"))


if __name__ == "__main__":
    main()
