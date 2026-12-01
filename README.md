# Disaggregated Prefill / Decode — 2-GPU prototype

Prefill (compute-bound) runs on one GPU, decode (memory-bandwidth-bound) on another. The KV cache moves
between them over HTTP or torch.distributed P2P (NCCL). A colocated baseline on the **same engine** is the control.

Scope is deliberately honest: one ~1B model, two GPUs, PyTorch + HF `transformers` in eager mode.
There are no H100/InfiniBand claims unless you run on that hardware. See **[docs/RND_GUIDE.md](docs/RND_GUIDE.md)** for the
R&D flow, glossary, physics, tuning levers and write-up template.

```
client ──► router :8003 ──► prefill worker :8001 (GPU0) ── first token ──► client      (TTFT)
                                 │  batched prefill, 1 forward / batch
                                 └─ KV (async, flat buffer or layer-by-layer) ─┐
                    router ◄── SSE tokens ── decode worker :8002 (GPU1) ◄──────┘  (TPOT/ITL)
                                              continuous batching, persistent KV batch
baseline :8000 (1 GPU) = same prefill + decode code, interleaved on one device (prefill-prioritised)
```

## Layout

| File | Role |
|---|---|
| `kv_utils.py` | Engine: batched prefill, persistent `DecodeBatch`, KV packing, vectorised sampling, MFU/MBU accounting |
| `scheduling.py` | Shared decode iteration (baseline and decode worker run identical code) |
| `prefill_worker.py` | Token-budget batched prefill; async KV hand-off (HTTP / P2P bulk / P2P layer-wise) |
| `decode_worker.py` | KV receive on side streams; continuous-batching decode; `kv_wait_s` reporting |
| `router.py` | `/generate`: prefill → stream first token → stream decode tokens |
| `baseline.py` | Colocated 1-GPU server, same engine |
| `baseline_lb.py` | Least-loaded proxy over N baseline replicas (**the fair 2-GPU control**) |
| `profile_phases.py` | Single-GPU roofline sweep: prefill MFU vs prompt length, decode MBU vs batch |
| `benchmark.py` / `plot_results.py` | Load sweeps (concurrency / Poisson), server stats, table + 6-panel chart |
| `verify_correctness.py`, `tests/` | Greedy-equivalence checks (engine unit tests + live baseline-vs-split) |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

## Run

```bash
# 0. correctness of the engine (any device; float32 for strict equality)
TEST_MODEL=$MODEL TEST_DTYPE=float32 python -m pytest -q tests/

# 1. physics: characterise prefill vs decode on one GPU
CUDA_VISIBLE_DEVICES=0 python profile_phases.py --model $MODEL --dtype bfloat16 --out results/phases.json

# 2. baseline (1 GPU)
CUDA_VISIBLE_DEVICES=0 python baseline.py --model $MODEL --dtype bfloat16 --port 8000

# 3. split (2 GPUs). Pick one transfer mode:
python launch_split.py --model $MODEL --dtype bfloat16 --transfer-mode nccl                 # P2P, layer-wise pipelined
python launch_split.py --model $MODEL --dtype bfloat16 --transfer-mode nccl --no-layerwise  # P2P, one send per batch
python launch_split.py --model $MODEL --dtype bfloat16 --transfer-mode http                 # simple copy
#   add --sync-transfer to reproduce the old behaviour (TTFT waits for the KV copy)

# 4. live equivalence check (both servers up; use --dtype float32 on both for an exact check)
python verify_correctness.py --concurrency 30
```

Dev without GPUs: `python launch_split.py --cpu --dtype float32 --transfer-mode nccl` (P2P falls back to gloo).

## Benchmark

```bash
COMMON="--concurrencies 1,10,25,50 --mixed-prompts --max-new-tokens 128"
python benchmark.py --url http://127.0.0.1:8000 --label baseline_1gpu $COMMON --num-gpus 1 --stats-urls http://127.0.0.1:8000
python benchmark.py --url http://127.0.0.1:8003 --label split_nccl    $COMMON --num-gpus 2 --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002
# fair control: 2 colocated replicas (see baseline_lb.py docstring), then
python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu $COMMON --num-gpus 2 --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010

python plot_results.py --input-glob "results/*_concurrency.json" --chart-out results/chart.png --table-out results/table.md
```

Poisson/goodput: `--mode poisson --rates 1,2,4,8,16 --ttft-slo-ms 350 --tpot-slo-ms 40`.
MFU/MBU need the GPU's peak numbers. H100, A100, L40S and L4 are detected automatically. Otherwise set `PEAK_TFLOPS` and `PEAK_MEM_BW_GBS`.

## Knobs

| Flag | Where | Effect |
|---|---|---|
| `--max-prefill-tokens` (8192) | prefill, baseline | Padded-token budget per prefill batch. ↑ = higher prefill MFU, ↑ per-batch latency |
| `--max-prefill-batch` (32) | prefill, baseline | Cap on prompts per prefill batch |
| `--batch-wait-ms` (0) | prefill | Linger to grow batches. Trades TTFT for MFU; keep 0 for latency |
| `--max-batch-size` (64) | decode, baseline | Continuous-batch cap. ↑ = throughput, slightly ↑ TPOT, ↑ KV memory |
| `--transfer-mode`, `--no-layerwise` | split | KV transport |
| `--sync-transfer` | prefill | A/B switch: hold first token until KV transfer completes |

## What changed vs. the previous version (and why)

| Change | Why it matters |
|---|---|
| **Persistent decode batch** (`DecodeBatch`) | Old code re-padded and re-sliced *every request's entire KV cache every token* (B×L×2 small copies per step, twice). Now KV is only rebuilt when requests join/leave. Biggest TPOT/ITL win. |
| **Batched prefill** under a padded-token budget | Old prefill was batch-1 behind a lock, so TTFT under load was pure queueing. One forward per batch → higher prefill MFU and shorter queues. |
| **Async KV hand-off** | First token is returned as soon as prefill compute finishes; transfer overlaps the next prefill batch. TTFT no longer includes the copy. The *exposed* cost shows up as `kv_wait_s` on the decode side. |
| **One transfer per batch** (flat buffer) | One HTTP POST / one P2P send per prefill batch instead of per request. |
| **Side CUDA streams + pinned memory** | D2H on prefill and H2D/recv on decode no longer serialize with compute on the default stream. Raw bytes replace `torch.save`. |
| **`logits_to_keep=1`** in prefill | lm_head runs on the last position only (saves 2·V·d·S FLOPs per prompt). |
| **Vectorised sampling** | One host sync per step instead of one per request. |
| **MFU / MBU accounting**, `/stats` endpoints | The project claim is about utilisation, so it is now measured: prefill MFU, decode MBU, GPU busy %, padding waste. |
| **Per-GPU normalisation + 2-replica baseline** | Split uses 2 GPUs; comparing it to 1 GPU on raw tok/s is not a fair test. |
| gloo fallback, `/kv_error`, KV wait timeout, TTL janitor, client-disconnect cancel, SSE errors | Robustness; the whole pipeline is testable on CPU. |
| transformers 5.x support (`cache` kwarg rename) | Works on 4.44 → 5.2x. |

Verified on CPU with a tiny Llama-architecture model (GQA): engine unit tests, plus baseline vs split greedy
token equality at 30 concurrent requests for HTTP, P2P-bulk, P2P-layer-wise and sync-transfer modes.
**No GPU numbers are included here; run the benchmark on your hardware.**
