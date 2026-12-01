"""Check baseline (colocated) and split (disaggregated) return identical greedy tokens.

--concurrency N fires N distinct prompts at once so batched prefill, KV hand-off, and decode
batch joins/leaves are all exercised. In fp16/bf16, different batch compositions can flip a
near-tie argmax a few tokens in; use --dtype float32 on the servers for a strict check, or
--min-prefix to accept a matching prefix.
"""

import argparse
import asyncio
import json

import httpx

BASE = "Large language models generate text in two phases: prefill and decode. "


async def generate(client: httpx.AsyncClient, url: str, prompt: str, n: int) -> list[int]:
    ids = []
    async with client.stream("POST", f"{url}/generate", json={"prompt": prompt, "max_new_tokens": n, "temperature": 0.0}) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if line.startswith("data: "):
                p = json.loads(line[6:])
                if p.get("error"):
                    raise RuntimeError(p["error"])
                if not p.get("done"):
                    ids.append(p["token_id"])
    return ids


async def run(url: str, prompts: list[str], n: int) -> list[list[int]]:
    async with httpx.AsyncClient(timeout=600) as c:
        return await asyncio.gather(*(generate(c, url, p, n) for p in prompts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-url", default="http://127.0.0.1:8000")
    ap.add_argument("--router-url", default="http://127.0.0.1:8003")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--min-prefix", type=int, default=0, help="accept if the first K tokens match (0 = exact)")
    a = ap.parse_args()

    prompts = [f"Request {i}. " + BASE * (1 + (i * 7) % 9) + "Summary:" for i in range(a.concurrency)]
    base = asyncio.run(run(a.baseline_url, prompts, a.max_new_tokens))
    split = asyncio.run(run(a.router_url, prompts, a.max_new_tokens))

    bad = 0
    for i, (b, s) in enumerate(zip(base, split)):
        k = a.min_prefix or max(len(b), len(s))
        if b[:k] != s[:k]:
            bad += 1
            first = next((j for j, (x, y) in enumerate(zip(b, s)) if x != y), min(len(b), len(s)))
            print(f"  [{i}] diverges at token {first}: baseline={b[first:first+5]} split={s[first:first+5]}")
    total = sum(len(x) for x in base)
    if bad:
        raise SystemExit(f"MISMATCH in {bad}/{len(prompts)} requests")
    print(f"PASS: {len(prompts)} concurrent requests, {total} tokens identical between baseline and split.")


if __name__ == "__main__":
    main()
