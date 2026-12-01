# R&D guide: disaggregated prefill / decode

## 1. The hypothesis

> Prefill and decode have different bottlenecks. On one GPU they interfere: a prefill batch stalls every running
> decode, and decode's small batches leave compute idle. Putting them on separate GPUs, each batched for its own
> bottleneck, should give better tail latency (ITL/TPOT, TTFT) and better **goodput per GPU** under SLOs.

The hypothesis can fail at small scale. With a 1B model, both phases are cheap and the KV copy and Python overhead
take a larger share of the time. Section 6 says what to expect.

## 2. The physics (why the two phases differ)

**Arithmetic intensity** (AI) is FLOPs per byte moved from HBM. A GPU's **ridge point** is peak FLOP/s ÷ peak bytes/s.
A kernel with AI above the ridge is compute-bound; below it, memory-bound.

| GPU (approx. dense BF16) | Peak FLOP/s | HBM BW | Ridge (FLOP/byte) |
|---|---|---|---|
| H100 SXM | ~989 T | ~3.35 TB/s | ~295 |
| A100 | ~312 T | ~2.0 TB/s | ~156 |
| L40S | ~362 T | ~0.86 TB/s | ~420 |

For a model with N params in BF16 (2 bytes/param), each forward pass streams ≈2N bytes of weights:

* **Prefill**, S prompt tokens: FLOPs ≈ 2·N·S, so **AI ≈ S**. At S of a few hundred tokens or more, prefill is
  past the ridge and **compute-bound**. The metric that matters here is **MFU**.
* **Decode**, batch B, 1 token each: FLOPs ≈ 2·N·B, so **AI ≈ B**, plus KV reads that grow with context. B would
  need to reach the hundreds to cross the ridge, so decode is **memory-bound**. Step time is roughly flat in B, and
  the metric that matters is **MBU** (achieved bytes/s ÷ peak).

TinyLlama-1.1B worked numbers: weights ≈ 2.2 GB in BF16. KV per token = 2 (K,V) × 22 layers × 4 KV heads × 64 dim × 2 B
≈ **22 KB**, so a 600-token prompt is ≈13.5 MB of KV.
* Decode lower bound on L40S: 2.2 GB ÷ 864 GB/s ≈ **2.5 ms/step**, whatever B is (while B is small).
* Prefill of 600 tokens: ≈1.3 TFLOP, about 3.6 ms on L40S at 100% MFU.
* KV transfer of 13.5 MB: ~0.5–1 ms over PCIe/NVLink P2P, ~1 ms over 100 Gb/s IB, and ~5–20 ms over loopback HTTP
  (serialization-dominated).

`profile_phases.py` measures these curves on your GPU. That plot is the first figure of the write-up.

## 3. Glossary

| Term | Meaning |
|---|---|
| **Prefill** | One forward pass over the whole prompt. Builds the KV cache and produces the first token. |
| **Decode** | One forward pass per generated token, reading the whole KV cache each time. |
| **KV cache** | Per layer, the Key and Value projections of every past token, so attention never recomputes them. Size = tokens × 2 × layers × kv_heads × head_dim × bytes. |
| **GQA** | Grouped-query attention: fewer KV heads than query heads, so the KV cache is smaller (TinyLlama: 4 KV vs 32 Q). |
| **TTFT** | Time to first token = queueing + prefill compute (+ KV transfer if synchronous) + network. |
| **TPOT** | Time per output token after the first = (t_last − t_first)/(n−1), per request. |
| **ITL** | Inter-token latency: each individual gap. p95/p99 ITL exposes stalls that TPOT averages away. |
| **Throughput** | Output tokens/s across the system. Report **per GPU** when configs use different GPU counts. |
| **SLO / goodput** | Latency targets (e.g. TTFT ≤ 350 ms, TPOT ≤ 40 ms). Goodput = requests/s that meet *both*. This is DistServe's headline metric. |
| **MFU** | Model FLOPs Utilisation: useful FLOPs/s ÷ peak FLOP/s. Padding is not counted as useful. |
| **MBU** | Memory Bandwidth Utilisation: bytes/s actually needed ÷ peak HBM BW. The right lens for decode. |
| **Roofline** | Plot of attainable FLOP/s vs AI: min(peak, AI × BW). |
| **Continuous (iteration-level) batching** | Requests join and leave the decode batch between steps instead of waiting for the whole batch to finish (Orca). |
| **Left padding** | Shorter sequences are padded on the left so every row's newest token is in the last column. Masked out of attention. |
| **Prefill–decode interference** | On one GPU, a prefill batch blocks all running decodes for its duration, which shows up as ITL spikes. |
| **Head-of-line blocking** | A long prompt delays every request queued behind it. |
| **Chunked prefill** | Splitting a long prefill into chunks and mixing them with decode steps (Sarathi-Serve). This is the main *alternative* to disaggregation. |
| **P:D ratio** | Number of prefill vs decode instances. With one of each, this is fixed at 1:1, which is probably not optimal. |
| **NCCL** | NVIDIA's collective/P2P library. Uses NVLink, PCIe P2P, or InfiniBand/RoCE with GPUDirect RDMA. |
| **RDMA / InfiniBand / GPUDirect** | NIC reads/writes GPU memory directly with no CPU copy. Production KV transfer uses this (Mooncake, NIXL). |
| **CUDA stream** | A GPU work queue. Different streams can overlap, e.g. copying the KV while computing the next batch. |
| **Layer-wise pipelining** | Send layer ℓ's KV while layer ℓ+1 computes, so the transfer hides behind prefill. |
| **PagedAttention** | KV stored in fixed-size blocks (vLLM). No padding waste and cheap join/leave. Not used here (HF eager). |
| **CUDA graphs** | Capture a step's kernel launches once and replay them. Removes Python/launch overhead, which matters a lot for small models. |

## 4. Where the parallelism is

1. **Phase parallelism across GPUs.** Prefill of batch *k+1* runs on GPU0 while GPU1 decodes everything admitted so
   far. This is the disaggregation itself.
2. **Request parallelism in prefill.** Queued prompts go into one forward pass, up to `--max-prefill-tokens`
   (padded). Larger batches make the GEMMs bigger, which raises MFU.
3. **Request parallelism in decode.** Continuous batching: one forward produces a token for up to
   `--max-batch-size` requests. Weights are read once per step, not once per request.
4. **Compute/communication overlap.**
   * Async hand-off: the first token is returned before the KV transfer, and the transfer overlaps the next prefill.
   * Layer-wise mode: layer ℓ's KV is sent on a side stream while layer ℓ+1 computes.
   * Decode side: recv / H2D run on a side stream, so decode steps keep running.
5. **Host/device overlap.** The event loop keeps accepting and streaming while GPU work runs in threads.

Not implemented, and not needed at 1B: tensor/pipeline parallelism within the model, and multiple P or D replicas
(P:D ≠ 1:1).

## 5. Levers, by metric

**TTFT** = queue + prefill compute + (transfer if sync) + router hops.
* Queueing usually dominates under load. Batched prefill (done) raises throughput, which shortens the queue.
  Watch `queue_p50_ms` vs `prefill_compute_p50_ms`.
* Async transfer (done) takes the KV copy off the critical path. A/B it with `--sync-transfer`.
* `--batch-wait-ms 0` for latency. Raise it only if MFU matters more than TTFT.
* A smaller `--max-prefill-tokens` lowers per-batch latency but also MFU. Sweep it.
* Next steps: prefix caching (skip prefill for shared system prompts), more prefill replicas, FlashAttention-2/3, FP8.

**TPOT / ITL**
* Disaggregation removes the stall from the decode GPU. This should show up most in **ITL p95/p99**.
* The persistent decode batch (done) removed per-step KV re-packing.
* Biggest remaining win for a 1B model: **CUDA graphs + static KV cache** (or a paged-KV kernel). HF eager is
  launch-bound at this size, so decode MBU will likely be low (single-digit to tens of %).
* KV quantization (FP8/INT8) halves KV bytes. Speculative decoding produces more tokens per weight read.

**Throughput / MFU**
* Prefill MFU: bigger token budget, less padding (watch `padding_waste_pct`; sort/bucket by length).
* Decode: bigger batch (until the TPOT SLO or KV memory limit). Decode MFU is low by nature. Judge it by MBU.
* Cluster-level: tune P:D ratio. Give decode the GPU with the best bandwidth-per-dollar and prefill the best
  FLOPs-per-dollar. That is the H100-for-prefill / cheaper-GPU-for-decode idea (Splitwise). It is a hypothesis to test
  with real prices, not a given.

**KV transfer**
* Order of cost: HTTP (serialize + loopback) > P2P bulk > P2P layer-wise (mostly hidden).
* `kv_wait_p95_ms` is the *exposed* cost. If it is ~0, transfer is not your bottleneck.
* Production path: RDMA/GPUDirect via NIXL / Mooncake / UCX, paged KV blocks sent directly, no packing.

## 6. What to expect (honest priors)

* **1 GPU vs split (2 GPUs), raw tok/s:** split will likely win because it has twice the hardware. Not a meaningful result.
* **Per GPU, vs 2 colocated replicas (`baseline_lb.py`):** this is the real test. Likely outcome at 1B:
  * ITL p95/p99 better for split (no prefill stalls), especially with long or mixed prompts.
  * TTFT: comparable or worse for split at low load (one prefill GPU instead of two). Possibly better at high load
    with long prompts.
  * tok/s per GPU: probably *worse* for split. The decode GPU is launch-bound and the prefill GPU idles between bursts
    (check `gpu_busy_pct` on each).
* **Disaggregation helps when** prompts are long, SLOs are tight on TPOT, the model is large enough that prefill takes
  tens of ms, and decode batches are big. A 1B model sits at the weak end. A negative or mixed result here is a valid
  finding. Explain it with the busy % and MFU/MBU numbers.

## 7. Experiment plan

| # | Experiment | Output |
|---|---|---|
| E0 | `pytest tests/`, `verify_correctness.py --concurrency 30` (fp32) | Correctness gate |
| E1 | `profile_phases.py` on GPU0 | Fig 1: prefill MFU vs S, decode step time / MBU vs B |
| E2 | Concurrency sweep 1/10/25/50: baseline_1gpu, baseline_2gpu, split_nccl | Main table + 6-panel chart |
| E3 | Ablations on split: http vs nccl-bulk vs nccl-layerwise; `--sync-transfer` on/off | TTFT and kv_wait deltas |
| E4 | `--max-prefill-tokens` 2k/8k/16k; `--max-batch-size` 16/64 | MFU vs TTFT trade-off |
| E5 | Poisson sweep with SLOs | Goodput per GPU vs rate (DistServe-style) |
| E6 | Workload shape: `--prompt-words` 100 vs 1500; `--max-new-tokens` 32 vs 512 | Where the crossover is |

Hygiene: same model, dtype and GPU type across configs. Warm up first (the benchmark does this). Run each point ≥3
times and report the median. Record `nvidia-smi topo -m` (NVLink vs PCIe matters for P2P).

## 8. Write-up template

1. **Question.** Does separating prefill and decode improve SLO goodput per GPU for a 1B model on 2 GPUs?
2. **Setup.** Hardware and interconnect, model, dtype, workload (prompt and output lengths), SLOs.
3. **Physics.** Fig 1 from E1, with the ridge point marked.
4. **Results.** Table + chart from E2, with per-GPU columns.
5. **Why.** Use the server stats: per-GPU busy %, prefill MFU, decode MBU, kv_wait, queue vs compute split of TTFT.
6. **Ablations.** E3/E4.
7. **Limits and next steps.** HF eager / no CUDA graphs, padding vs paged KV, 1:1 P:D, no RDMA, small model.

## 9. References

* DistServe (OSDI '24): disaggregation for goodput. Read §1–2 and the goodput definition.
* Splitwise (ISCA '24): phase splitting across heterogeneous machines. Read §1–3 (power/cost argument).
* Sarathi-Serve (OSDI '24): chunked prefill, the colocated alternative.
* vLLM disaggregated prefill (KV connector / NIXL) and SGLang PD disaggregation: production references.
* GPU MODE lectures: roofline, memory- vs compute-bound kernels.
