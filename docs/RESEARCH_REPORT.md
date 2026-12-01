# Disaggregated Prefill and Decode for LLM Inference: Design, Implementation, and Evaluation Plan on 2-GPU PCIe Systems

**Repository:** `disaggregated-prefill-decode`  
**Target Model:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`bfloat16`)  
**Target Hardware:** AWS `g6e.xlarge` (1 × NVIDIA L40S, development) and `g6e.12xlarge` (4 × NVIDIA L40S, PCIe Gen4) / 2 × `g6e.xlarge` (NCCL over TCP)  
**Verification Status:** Correctness verified on CPU (`float32`, up to 50 concurrent requests across all four KV transfer modes); GPU benchmark cells marked `TBD` pending execution on L40S hardware.

---

## Abstract

Large Language Model (LLM) inference comprises two phases with opposing hardware bottlenecks: prompt **prefill** is compute-bound, whereas autoregressive token **decode** is memory-bandwidth-bound. Colocating both phases on a single GPU causes prefill batches to stall ongoing decode iterations—spiking tail inter-token latency (ITL)—while forcing shared batching and parallelism policies. We design and implement a modular, 2-GPU disaggregated prefill/decode serving prototype in Python and PyTorch (`disaggregated-prefill-decode`) targeting `TinyLlama-1.1B` (`bfloat16`). Both the disaggregated split (`prefill_worker.py`, `decode_worker.py`, `router.py`) and the colocated controls (`baseline.py`, `baseline_lb.py`) share an identical inference kernel layer (`kv_utils.py`, `scheduling.py`) featuring token-budget batched prefill, persistent continuous decode batching (`DecodeBatch`), side-stream asynchronous Key–Value (KV) cache hand-off (HTTP pinned-host DMA, bulk NCCL P2P, and layer-wise pipelined NCCL P2P), and hardware-normalized Model FLOPs Utilization (MFU) and Memory Bandwidth Utilization (MBU) telemetry. We verify bit-identical greedy token equivalence up to 50 concurrent requests on CPU across all transfer modes, establish an analytical roofline baseline for NVIDIA L40S (`362 TFLOP/s`, `864 GB/s`), and define a rigorous `TBD` benchmark suite comparing per-GPU Dual-SLO Goodput against a fair 2-replica colocated control.

---

## 1. Introduction

Interactive LLM serving must simultaneously optimize **Time to First Token (TTFT)**—responsiveness after submitting a prompt—and **Time Per Output Token (TPOT)** / **Inter-Token Latency (ITL)**—smoothness of token-by-token streaming. In conventional colocated serving engines, prefill and decode share the same GPU execution timeline. Because a single prefill forward pass processes all $S$ prompt tokens at once while a decode step processes one token per active sequence, mixing them introduces **prefill–decode interference**: incoming prompt bursts preempt or delay ongoing decode steps, degrading tail ITL and violating Service-Level Objectives (SLOs) [1, 3].

**Hypothesis.** Physically isolating compute-bound prefill on GPU 0 and memory-bandwidth-bound decode on GPU 1—while asynchronously transferring the KV cache over a dedicated CUDA stream—eliminates cross-phase stalls, stabilizes tail ITL (`p95`/`p99`), and increases **Dual-SLO Goodput per GPU** under mixed workloads. At the 1.1B parameter scale in eager PyTorch, however, this hypothesis faces an explicit counter-pressure: eager kernel-launch overhead and fixed `1:1` Prefill-to-Decode (`P:D`) GPU partitioning may offset disaggregation gains relative to a 2-replica colocated load-balanced baseline.

**Contributions.**
1. **Fair, Same-Engine Prototype:** An open Python/FastAPI implementation where colocated controls and disaggregated workers execute identical `run_batched_prefill` and persistent `DecodeBatch` code paths (`kv_utils.py`, `scheduling.py`).
2. **Three KV Hand-Off Transports with Async Overlap:** Loopback pinned-memory HTTP (`http`), single-buffer NCCL P2P (`nccl` bulk), and forward-hook layer-wise pipelined NCCL P2P (`nccl` layer-wise), plus an A/B `--sync-transfer` switch.
3. **Utilization & Goodput Instrumentation:** Built-in `/stats` accounting for busy-time and wall-clock MFU, decode MBU, padding waste, `kv_wait_s`, and open-loop Poisson Dual-SLO Goodput normalized per GPU.
4. **CPU Equivalence Verification & Reproducible L40S Plan:** End-to-end greedy-token equivalence verified up to 50 concurrent requests on CPU, paired with an analytical roofline and `TBD` experimental protocol for AWS `g6e.12xlarge` / `2× g6e.xlarge`.

**Honest Scope.** This prototype uses one ~1B model (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`), eager PyTorch + Hugging Face `transformers`, and 2 GPUs (`P:D = 1:1`, tensor parallelism `TP = 1`). No H100/InfiniBand claims are made, and no GPU benchmark numbers are fabricated prior to hardware runs.

---

## 2. Background

### 2.1 Autoregressive Transformer Inference and KV Caching
Decoder-only Transformers generate an output sequence $y_1, \dots, y_n$ conditioned on an input prompt $x_1, \dots, x_S$ in two distinct phases:
- **Prefill:** Evaluates all $S$ prompt tokens in parallel through $L$ Transformer blocks, producing the attention Key ($K$) and Value ($V$) tensors at every layer and sampling token $y_1$ from the final hidden state (`logits_to_keep=1`).
- **Decode:** Iteratively feeds $y_k$ ($k = 1, \dots, n-1$) to produce $y_{k+1}$, appending its newly projected $(k_k, v_k)$ to the cached $(K, V)$ history so earlier tokens are never recomputed.

With **Grouped-Query Attention (GQA)** [10], $H_q$ query heads share $H_{\mathrm{kv}} \ll H_q$ Key/Value heads. Let $L$ be the layer count, $d_{\mathrm{head}}$ the per-head dimension, and $b$ the element byte width (`2` bytes for `bfloat16`/`float16`). The KV cache footprint per token is:

$$\mathrm{KV}_{\mathrm{tok}} = 2 \cdot L \cdot H_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot b \tag{1}$$

### 2.2 Compute-Bound Prefill vs. Memory-Bandwidth-Bound Decode
Let $N_{\mathrm{body}}$ denote Transformer parameters touched per token (excluding input embedding and output `lm_head`), $V$ the vocabulary size, and $d$ the hidden dimension. Counting only useful (non-padding) operations as implemented in `ModelSpec` (`kv_utils.py`), useful floating-point operations (FLOPs) for a prompt of length $S$ (computing `lm_head` only on the last position) and a single decode token at context length $C$ are:

$$\mathrm{FLOPs}_{\mathrm{prefill}}(S) = 2\,N_{\mathrm{body}}\,S + 2\,L\,S^2\,(H_q\,d_{\mathrm{head}}) + 2\,V\,d \tag{2}$$

$$\mathrm{FLOPs}_{\mathrm{decode}}(C) = 2\,N_{\mathrm{body}} + 2\,V\,d + 4\,L\,C\,(H_q\,d_{\mathrm{head}}) \tag{3}$$

Every forward pass must stream model weights $W_{\mathrm{step}}$ from GPU High-Bandwidth Memory / GDDR6 VRAM alongside KV tensors. **Arithmetic Intensity (AI)** measures useful FLOPs per byte transferred from GPU memory:

$$\mathrm{AI}_{\mathrm{prefill}}(S) = \frac{\mathrm{FLOPs}_{\mathrm{prefill}}(S)}{W_{\mathrm{step}} + S \cdot \mathrm{KV}_{\mathrm{tok}}},\qquad \mathrm{AI}_{\mathrm{decode}}(B,C) = \frac{\sum_{i=1}^{B}\mathrm{FLOPs}_{\mathrm{decode}}(C_i)}{W_{\mathrm{step}} + B\,(C_{\max}+1)\,\mathrm{KV}_{\mathrm{tok}}} \tag{4}$$

### 2.3 Roofline Model on NVIDIA L40S
Under the **Roofline Model** [11], attainable performance $P_{\mathrm{att}}(\mathrm{AI})$ on hardware with peak compute $F_{\mathrm{peak}}$ and peak memory bandwidth $BW_{\mathrm{peak}}$ is bounded by the **hardware ridge point** $I_{\mathrm{ridge}}$:

$$I_{\mathrm{ridge}} = \frac{F_{\mathrm{peak}}}{BW_{\mathrm{peak}}},\qquad P_{\mathrm{att}}(\mathrm{AI}) = \min\!\left(F_{\mathrm{peak}},\;\mathrm{AI}\cdot BW_{\mathrm{peak}}\right) \tag{5}$$

For the **NVIDIA L40S** (`48 GB` GDDR6 ECC, Ada Lovelace) [12], dense BF16/FP16 Tensor Core peak is $F_{\mathrm{peak}} = 362\text{ TFLOP/s}$ and memory bandwidth is $BW_{\mathrm{peak}} = 864\text{ GB/s}$, yielding an analytical ridge point of $I_{\mathrm{ridge}} \approx 419\text{ FLOP/byte}$. As Figure 3 shows, `TinyLlama-1.1B` decode batches ($B \in [1, 64]$, $\mathrm{AI} \in [1.04, 49.0]$) sit deep inside the memory-bandwidth-bound slope, whereas prefill prompts with $S \ge 512$ ($\mathrm{AI} = 488.3$) cross the ridge into the compute-bound ceiling.

![Analytical Roofline Estimate on NVIDIA L40S](figures/fig3_roofline.png)
*Figure 3: Analytical Roofline Estimate for `TinyLlama-1.1B` (`bfloat16`) on NVIDIA L40S using official datasheet specs (`362 TFLOP/s` dense BF16, `864 GB/s` bandwidth) and exact `ModelSpec` FLOP/byte counts.*

---

## 3. Related Work

| System / Paper | Core Mechanism | Primary Metric / Insight | Relation to This Prototype |
| :--- | :--- | :--- | :--- |
| **DistServe** (OSDI '24) [1] | Disaggregates prefill and decode onto separate GPU pools with independent TP/PP placement. | Optimizes **Dual-SLO Goodput** (TTFT + TPOT); eliminates cross-phase interference. | Direct architectural inspiration: separate P/D workers, Goodput evaluation, and `P:D` isolation. |
| **Splitwise** (ISCA '24) [2] | Phase splitting across heterogeneous hardware (e.g., compute-dense H100 prefill + cheaper/bandwidth decode). | Maximizes performance per dollar and power by matching phase physics to GPU SKU. | Motivates our heterogeneous framing (`L40S` vs `H100` discussion) and `P:D` cost analysis. |
| **Sarathi-Serve** (OSDI '24) [3] | **Chunked prefills** + stall-free mixed batching on colocated GPUs (piggybacking decode into prefill chunks). | Eliminates decode bubbles without splitting GPUs or transferring KV over a network. | Primary colocated alternative; listed in Section 11 as a complementary optimization for long prompts. |
| **vLLM / PagedAttention** (SOSP '23) [4, 14] | Virtual-memory block paging for non-contiguous KV storage; `NixlConnector` for disaggregated P/D. | Near-zero KV memory fragmentation; enables high batch sizes and RDMA KV hand-off. | Our prototype uses contiguous left-padded `DecodeBatch` (eager PyTorch) rather than custom paged kernels. |
| **SGLang / RadixAttention** (NeurIPS '24) [5] | Radix-tree LRU prefix KV caching across requests plus disaggregated PD serving support. | Up to 87–96% TTFT reduction on shared prefixes via cache hits. | Directly complementary to our `prefill_worker` (Section 11). |
| **Mooncake** (FAST '25) [6] | KV-cache-centric disaggregated architecture pooling cluster CPU DRAM/SSD as distributed KV cache. | Early-rejection overload control + decoupled KVCache store for long-context workloads. | Inspires separating KV storage/transfer from compute scheduling. |
| **POD-Attention** (ASPLOS '25) [7] | Fused GPU kernel running compute-bound prefill and memory-bound decode concurrently on the same SMs. | Overlaps compute & memory bandwidth intra-SM on colocated GPUs. | Represents the kernel-level colocated alternative when interconnect bandwidth is scarce. |
| **Orca** (OSDI '22) [8] | Iteration-level (continuous) scheduling and selective batching. | Removes request-level head-of-line blocking during autoregressive decode. | Implemented via our shared `scheduling.py` and `DecodeBatch`. |

---

## 4. System Design

### 4.1 Architecture Overview
Figure 1 illustrates the disaggregated pipeline (`router.py`, `prefill_worker.py`, `decode_worker.py`) alongside the two fair colocated controls (`baseline.py` for 1 GPU and `baseline_lb.py` for 2 GPUs).

![System Architecture](figures/fig1_architecture.png)
*Figure 1: Disaggregated split architecture (`A`) and fair colocated controls (`B`), sharing identical execution kernels (`kv_utils.py`, `scheduling.py`) and `/stats` instrumentation.*

### 4.2 Request Lifecycle and Execution Timeline
1. Client sends `POST /generate` to `router.py` (`{prompt, max_new_tokens, temperature}`).
2. `router.py` forwards `POST /prefill` to `prefill_worker.py`. The prefill scheduler admits a batch up to `--max-prefill-tokens` (`8192`) and `--max-prefill-batch` (`32`), executes one forward pass, and generates `first_token`.
3. **Async Hand-Off (default):** `prefill_worker.py` resolves the HTTP future immediately after prefill compute, returning `first_token` to `router.py` (which streams token #0 to the client via SSE) while launching KV transfer asynchronously on a background task and side CUDA stream. If `--sync-transfer` is passed, `prefill_worker.py` awaits transfer completion before returning `first_token` (exposing transfer time in TTFT).
4. `router.py` immediately opens a streaming `POST /decode_stream` to `decode_worker.py` passing `first_token` and `request_id`.
5. `decode_worker.py` waits on `arrivals[request_id]["event"]` (measuring any exposed arrival delay as `kv_wait_s`), admits the slot into `DecodeBatch`, streams remaining tokens via SSE, and notifies `slot["cancelled"]` on client disconnect.

![Execution Timeline Comparison](figures/fig2_timeline.png)
*Figure 2: Conceptual execution timeline. Colocated serving (`A`) stalls running decode iterations during each prefill batch, producing ITL spikes; disaggregation (`B`) isolates decode on GPU 1 and overlaps KV transfer on a side CUDA stream.*

### 4.3 KV Cache Transfer Modes
- **`http`:** Packs unpadded per-request KV tensors (`[L, 2, 1, H_kv, S_i, D]`) into one contiguous flat 1-D buffer per batch (`pack_batch_flat`), copies GPU → pinned host RAM on `xfer_stream` (`tensor_to_bytes`), POSTs raw bytes with `X-KV-Meta` header to `/register_kv_batch`, and copies pinned host → GPU 1 on `copy_stream` (`bytes_to_tensor`).
- **`nccl` bulk (`--no-layerwise`):** Sends JSON metadata to `/prepare_nccl_recv` under `nccl_lock` (guaranteeing strict FIFO order across ranks), then executes one `dist.send(flat, dst=1)` / `dist.recv(buf, src=0)` on side CUDA streams (falling back to `gloo` on CPU).
- **`nccl` layer-wise (default in `nccl` mode):** Registers a forward hook on every decoder layer (`get_decoder_layers`) so layer $\ell$'s `[2, B, H_kv, S_pad, D]` slice is sent via `dist.send` on `xfer_stream` while layer $\ell+1$ computes on the default stream.

---

## 5. Implementation

All code excerpts below are copied verbatim from the repository modules.

### 5.1 Token-Budget Batched Prefill (`kv_utils.py`)
`take_prefill_batch` (`kv_utils.py`) caps padded batch tokens ($B \cdot S_{\mathrm{pad}} \le \text{max\_tokens}$) to bound prefill memory and latency, while `run_batched_prefill` (`kv_utils.py`) left-pads inputs, computes exact non-pad `position_ids`, attaches optional layer hooks, and restricts `lm_head` to the final token (`_logits_to_keep_kwargs`):

```python
# kv_utils.py — take_prefill_batch()
def take_prefill_batch(queue: list[dict], max_tokens: int, max_batch: int) -> list[dict]:
    """FCFS admission under a *padded* token budget (B * max_len <= max_tokens). Always >= 1."""
    batch: list[dict] = []
    longest = 0
    while queue and len(batch) < max_batch:
        n = len(queue[0]["prompt_ids"])
        new_longest = max(longest, n)
        if batch and new_longest * (len(batch) + 1) > max_tokens:
            break
        batch.append(queue.pop(0))
        longest = new_longest
    return batch
```

```python
# kv_utils.py — run_batched_prefill()
        with torch.inference_mode():
            kwargs = {} if bsz == 1 else {"attention_mask": mask, "position_ids": pos}
            kwargs[_cache_kw(model)] = cache
            out = model(input_ids=ids, use_cache=True, **kwargs, **_logits_to_keep_kwargs(model))
            temps = torch.tensor(temperatures, device=device, dtype=torch.float32)
            first = sample_tokens(out.logits[:, -1, :], temps)  # .tolist() syncs
```

*Design rationale:* Passing `logits_to_keep=1` avoids computing a $B \times S_{\mathrm{pad}} \times V$ projection across prompt tokens, saving $2 V d (S_{\mathrm{pad}} - 1)$ FLOPs per prompt, and `sample_tokens` performs a single GPU→CPU `.tolist()` synchronization per batch instead of one per request.

### 5.2 Persistent Continuous Decode Batch (`kv_utils.py`, `scheduling.py`)
Earlier iterations that re-padded every request's KV cache on every decode step incurred $O(B \cdot L)$ tensor allocations per token. `DecodeBatch` (`kv_utils.py`) maintains a persistent left-padded `DynamicCache`, rebuilding only during `DecodeBatch.add()` or `DecodeBatch.remove()` and aliasing tensors via `cache_from_pairs()` (`DynamicLayer` direct reference assignment to avoid `transformers >= 4.56` empty-cat copies):

```python
# kv_utils.py — DecodeBatch.step()
    def step(self) -> tuple[list[int], float, float, float]:
        """One decode token for every slot. Returns (tokens, busy_s, flops, bytes)."""
        t0 = time.perf_counter()
        bsz, w = len(self.slots), self.width
        with torch.inference_mode():
            ar = torch.arange(w + 1, device=self.device)
            attn = (ar.unsqueeze(0) >= (w - self.lens).unsqueeze(1)).long()
            out = self.model(
                input_ids=self.cur.unsqueeze(1),
                attention_mask=attn,
                position_ids=self.lens.unsqueeze(1),
                use_cache=True,
                **{self._cache_kw: self.cache},
            )
            self.cache = _out_cache(out)
            toks = sample_tokens(out.logits[:, -1, :], self.temps)
```

Both `baseline.py` and `decode_worker.py` call the identical `admit()` and `decode_iteration()` helpers in `scheduling.py` (`decode_iteration` updates `StatsBoard`, pushes tokens via `put_nowait`, and evicts finished or client-cancelled slots immediately).

### 5.3 Async KV Hand-Off and Layer-Wise NCCL (`prefill_worker.py`, `decode_worker.py`, `kv_utils.py`)
In `prefill_worker.py`, `_scheduler()` dispatches `_resolve()` before spawning `_transfer()` so TTFT excludes KV copy latency unless `--sync-transfer` is set. In layer-wise NCCL mode, `_compute()` registers a forward hook that waits on the default compute stream via `xfer.wait_stream`, protects tensor lifetime with `kv.record_stream(xfer)`, and sends each layer immediately:

```python
# prefill_worker.py — _compute() layer hook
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
```

On the decode side, `decode_worker.py`'s `_recv_loop()` thread posts matching `dist.recv` operations on `copy_stream` in strict FIFO order from `recv_q` and signals completion onto the asyncio event loop via `loop.call_soon_threadsafe(_complete, ...)`. Failure propagation is guaranteed via `/kv_error` and `--kv-timeout-s` (`120 s`), preventing silent request hangs.

### 5.4 MFU and MBU Accounting (`kv_utils.py`)
`PhaseStats` and `StatsBoard` (`kv_utils.py`) accumulate thread-safe `busy_s`, `flops`, `bytes`, `real_tokens`, and `padded_tokens`, reporting both busy-time utilization and wall-clock `mfu_wall_pct` via `GET /stats`:

```python
# kv_utils.py — StatsBoard.snapshot()
    def snapshot(self) -> dict:
        wall = time.perf_counter() - self.t0
        phases = {k: v.snapshot(self.peak_flops, self.peak_bw) for k, v in self.phases.items()}
        total_flops = sum(v["flops"] for v in phases.values())
        total_busy = sum(v["busy_s"] for v in phases.values())
        return {
            "gpu": self.gpu_name,
            "peak_tflops": self.peak_flops / 1e12 if self.peak_flops else None,
            "peak_mem_bw_gbs": self.peak_bw / 1e9 if self.peak_bw else None,
            "wall_s": wall,
            "gpu_busy_pct": 100.0 * total_busy / wall if wall else 0.0,
            # MFU over wall clock for the whole GPU: the number that matters for $/token.
            "mfu_wall_pct": (100.0 * total_flops / wall / self.peak_flops) if (self.peak_flops and wall) else None,
            "phases": phases,
            **self.extra,
        }
```

---

## 6. Correctness Methodology and Results (Verified on CPU)

Because floating-point non-associativity in `bfloat16`/`float16` across different batch compositions can alter near-tie `argmax` tokens, functional correctness is verified in **`float32`** at `temperature=0.0` against Hugging Face `model.generate()` and colocated `baseline.py`.

1. **Engine Unit Tests (`tests/test_engine.py`):** Executed on CPU (`float32`, synthetic 4-layer GQA model built via `tools/make_tiny_model.py /tmp/tiny-llama`, `vocab_size=315`):
   - `test_batched_prefill_matches_single`: **PASS** — left-padded batched prefill logits and KV caches match single-prompt execution (`atol=1e-3, rtol=1e-3`).
   - `test_flat_pack_roundtrip`: **PASS** — `pack_batch_flat` / `unpack_flat_entry` preserves exact tensor equality across variable prompt lengths.
   - `test_decode_batch_matches_generate_with_joins_and_leaves`: **PASS** — continuous `DecodeBatch` with staggered late joins and early completions matches `model.generate()` token-for-token.
2. **End-to-End 50-Request Concurrent Equivalence (`verify_correctness.py`):** Executed live on CPU (`float32`, `/tmp/tiny-llama`, `baseline.py` vs `launch_split.py --cpu`, `--concurrency 50 --max-new-tokens 32`):

| Split Transfer Mode | Concurrency | Total Tokens Checked | Wall Time | Result |
| :--- | :--- | :--- | :--- | :--- |
| HTTP async (`--transfer-mode http`) | `50` | `1,600` | `1.57 s` | **PASS** (100% identical) |
| HTTP sync (`--transfer-mode http --sync-transfer`) | `50` | `1,600` | `1.53 s` | **PASS** (100% identical) |
| P2P bulk (`--transfer-mode nccl --no-layerwise`, Gloo) | `50` | `1,600` | `1.35 s` | **PASS** (100% identical) |
| P2P layer-wise (`--transfer-mode nccl`, Gloo) | `50` | `1,600` | `1.38 s` | **PASS** (100% identical) |

---

## 7. Experimental Methodology (Planned L40S Benchmark Protocol)

- **Hardware Platforms:**
  - *Single-node 2-GPU (primary):* AWS `g6e.12xlarge` (`4× NVIDIA L40S`, 48 GB GDDR6 each, PCIe Gen4, 48 AMD EPYC 7R13 vCPUs, 384 GiB RAM, 100 Gbps network) [12, 13], pinning GPUs 0 and 1 via `CUDA_VISIBLE_DEVICES`. Record interconnect topology via `nvidia-smi topo -m`.
  - *Multi-node 2-GPU (secondary):* Two AWS `g6e.xlarge` instances (`1× L40S` each, up to 20 Gbps VPC TCP) [13], running `nccl` over TCP.
- **Model & Precision:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0` in `bfloat16` (`1.10B` params, $L=22$, $H_q=32$, $H_{\mathrm{kv}}=4$, $d_{\mathrm{head}}=64$, $W_{\mathrm{step}} \approx 2.07\text{ GB}$, $\mathrm{KV}_{\mathrm{tok}} = 22.5\text{ KB}$).
- **Fair Controls:**
  1. `baseline_1gpu` (`baseline.py`, `num_gpus=1`).
  2. `baseline_2gpu` (`baseline_lb.py` routing least-outstanding-requests across two independent `baseline.py` replicas on GPUs 0 and 1, `num_gpus=2`). Every throughput and Goodput number is normalized **per GPU** (`tok/s/GPU`, `Goodput/GPU`).
- **Workloads & SLOs:**
  - *Phase Roofline (`profile_phases.py`):* Prefill `S in {64, 128, 256, 512, 1024, 2048}` (`B=1`); Decode `B in {1, 2, 4, 8, 16, 32, 64, 128}` (`decode_ctx=512`).
  - *Closed-Loop Concurrency (`benchmark.py --mode concurrency`):* `C in {1, 10, 25, 50}` (`requests_multiplier=4`), `--mixed-prompts` (50% long ~450 words / 50% short ~75 words), `max_new_tokens=128`.
  - *Open-Loop Poisson (`benchmark.py --mode poisson`):* Arrival rates $\lambda \in \{1, 2, 4, 8, 16\}$ req/s (`poisson_duration=30 s`), Dual-SLO thresholds $\tau_{\mathrm{TTFT}} = 350\text{ ms}$, $\tau_{\mathrm{TPOT}} = 40\text{ ms}$, targeting $\ge 90\%$ Dual-SLO attainment.
- **Repetitions & Hygiene:** Each `benchmark.py` level executes an uncounted warmup (`make_prompt(64)`, 8 tokens) and resets `/stats` prior to timing. Repeat every sweep $\ge 3$ times and report the median.

### Key Performance Equations

$$\mathrm{MFU} = \frac{\sum \mathrm{FLOPs}_{\mathrm{useful}}}{T \cdot F_{\mathrm{peak}}}\times 100\%,\qquad \mathrm{MBU} = \frac{\sum \mathrm{Bytes}_{\mathrm{moved}}}{T \cdot BW_{\mathrm{peak}}}\times 100\% \tag{6}$$

$$\mathrm{TTFT} = T_{\mathrm{queue}} + T_{\mathrm{prefill}} + \mathbb{I}_{\mathrm{sync}}\,T_{\mathrm{xfer}} + T_{\mathrm{net}} \tag{7}$$

$$\mathrm{TPOT} = \frac{t_{\mathrm{last}} - t_{\mathrm{first}}}{n_{\mathrm{out}} - 1},\qquad \mathrm{ITL}_k = t_k - t_{k-1} \tag{8}$$

$$\mathrm{Goodput}_{\mathrm{GPU}}(\lambda) = \frac{1}{G \cdot T_{\mathrm{wall}}}\sum_{r=1}^{R}\mathbb{I}(\mathrm{TTFT}_r \leq \tau_{\mathrm{TTFT}} \wedge \mathrm{TPOT}_r \leq \tau_{\mathrm{TPOT}}) \tag{9}$$

---

## 8. Results (Placeholder Tables Pending L40S Runs)

All GPU tables below are intentionally marked `TBD` per Hard Rule 1 until executed on `g6e.12xlarge` / `2× g6e.xlarge`.

### 8.1 Single-GPU Phase Physics (`results/phases.json`)
Command: `CUDA_VISIBLE_DEVICES=0 python profile_phases.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --dtype bfloat16 --out results/phases.json`

| Phase | Point | Latency / Step (ms) | Throughput | MFU % | MBU % | Analytical Estimate (L40S Ceiling) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Prefill | `S = 64` | `TBD` | `TBD` TFLOP/s | `TBD` | — | *Est: ~0.27 ms @ 52.0 TFLOP/s (14% MFU)* |
| Prefill | `S = 512` | `TBD` | `TBD` TFLOP/s | `TBD` | — | *Est: ~2.8 ms @ 362 TFLOP/s (ridge)* |
| Prefill | `S = 1024` | `TBD` | `TBD` TFLOP/s | `TBD` | — | *Est: ~5.7 ms @ 362 TFLOP/s (compute-bound)* |
| Decode | `B = 1` (`ctx=512`) | `TBD` | `TBD` tok/s | `TBD` | `TBD` | *Est: ~2.41 ms/step (~415 tok/s) @ 864 GB/s* |
| Decode | `B = 32` (`ctx=512`) | `TBD` | `TBD` tok/s | `TBD` | `TBD` | *Est: ~2.82 ms/step (~11,350 tok/s) @ 864 GB/s* |

*Note: Analytical decode lower bounds ignore Python/PyTorch eager launch overhead, which typically adds ~5–15 ms/step at 1B scale without CUDA graphs.*

### 8.2 Concurrency Sweep Comparison (`results/concurrency_table.md`)
Commands:
```bash
# Produce baseline_1gpu, baseline_2gpu, split_nccl, split_nccl_bulk, split_http (see Appendix C), then:
python plot_results.py --input-glob "results/*_concurrency.json" --chart-out results/concurrency_chart.png --table-out results/concurrency_table.md
```

| Config | GPUs | Conc | TTFT p50/p95 (ms) | TPOT p50 (ms) | ITL p95 (ms) | tok/s/GPU | SLO % | Prefill MFU% | Decode MBU% | KV wait p95 (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline_1gpu` | 1 | `1 / 10 / 25 / 50` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `baseline_2gpu` | 2 | `1 / 10 / 25 / 50` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `split_nccl` | 2 | `1 / 10 / 25 / 50` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `split_nccl_bulk` | 2 | `1 / 10 / 25 / 50` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `split_http` | 2 | `1 / 10 / 25 / 50` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 8.3 Open-Loop Poisson Goodput & Transfer Ablation (`results/goodput_table.md`)
Command: `python plot_results.py --input-glob "results/*_poisson.json" --chart-out results/goodput_chart.png --table-out results/goodput_table.md`

| Config | GPUs | Rate (req/s) | TTFT p95 (ms) | ITL p95 (ms) | SLO Attainment % | Goodput / GPU (req/s) | KV wait p95 (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline_2gpu` | 2 | `1 / 2 / 4 / 8 / 16` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `split_nccl` (layer-wise) | 2 | `1 / 2 / 4 / 8 / 16` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `split_nccl_bulk` | 2 | `1 / 2 / 4 / 8 / 16` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `split_http` (async) | 2 | `1 / 2 / 4 / 8 / 16` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `split_http` (`--sync-transfer`) | 2 | `1 / 2 / 4 / 8 / 16` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

*How to interpret the numbers once filled:*
1. **Prefill–decode interference relief:** Compare `ITL p95` and `ITL p99` of `split_nccl` vs. `baseline_2gpu` at `C=25, 50` and $\lambda=8, 16$. A sharp drop in `ITL p95` confirms decode isolation on GPU 1.
2. **Transfer hiding:** Compare `split_nccl` vs. `split_nccl_bulk` vs. `split_http` on `kv_wait_p95_ms`. Near-zero `kv_wait_p95_ms` proves side-stream and layer-wise transfers fully hide behind router/scheduling overhead; comparing `split_http` vs. `--sync-transfer` isolates the exact TTFT benefit of async hand-off.
3. **Per-GPU efficiency (`Goodput/GPU` and `tok/s/GPU`):** Compare `split_nccl` against `baseline_2gpu` (never `baseline_1gpu` alone) alongside `gpu_busy_pct` from `/stats` to detect P/D imbalance.

---

## 9. Discussion

### 9.1 When Disaggregation Wins vs. Loses at 1B Scale
- **Where Disaggregation Should Win:** Under mixed short/long prompts and tight TPOT/ITL SLOs (`<= 40 ms`), isolating decode prevents long prefills from stalling active token streams. Furthermore, separating workers enables `prefill_worker` to batch prompts under a larger token budget without hurting active decode latency.
- **Where Disaggregation May Lose at 1.1B Scale:** On `TinyLlama-1.1B` in eager PyTorch, a 600-token prompt generates only `~13.5 MB` of KV cache (transferable in `~0.5–1 ms` over PCIe Gen4 P2P, vs `~5–20 ms` over serialized HTTP), and prefill compute itself is brief (`~3–6 ms` on L40S). Meanwhile, `1:1` disaggregation assigns **only 1 GPU** to prefill bursts (versus 2 GPUs sharing prefill in `baseline_2gpu`), while decode on GPU 1 remains CPU kernel-launch-bound (`~10–20 ms/step`) in eager mode. Consequently, `tok/s/GPU` at 1.1B may trail `baseline_2gpu` even if `ITL p99` improves—an honest negative/mixed result consistent with DistServe's finding that larger models (`>= 7B`) and longer contexts amplify disaggregation gains [1].

### 9.2 Threats to Validity
1. **Eager PyTorch Launch Tax vs. Production C++/CUDA Engines:** Without CUDA graphs or fused paged kernels, small-model decode step times reflect host launch latency rather than pure HBM bandwidth.
2. **Fixed `1:1` P:D Ratio and `TP=1`:** Long-output workloads underutilize GPU 0 (`prefill_gpu_busy_pct` low), while long-prompt bursts saturate GPU 0. Production clusters tune `P:D` dynamically [1, 6].
3. **Left-Padding Memory & Compute Waste:** Unlike PagedAttention [4], left-padding mixed-length prefill batches and `DecodeBatch` introduces padding waste (`padding_waste_pct` in `/stats`) and occasional `DecodeBatch.add()`/`remove()` rebuilds (`batch_rebuild_s`).
4. **PCIe vs. Multi-Node TCP:** `g6e.12xlarge` shares PCIe Gen4 (`~32–64 GB/s` bidirectional) [12], whereas `2× g6e.xlarge` relies on `20 Gbps` (`2.5 GB/s`) VPC TCP, which can expose `kv_wait_s` on long prompts.

---

## 10. Optimization Roadmap (Compatible with Disaggregation)

Every technique below composes directly with prefill/decode disaggregation:

| Optimization | Mechanism | Primary Metric Improved | Literature Gains | Fit for 1B on L40S | Effort in This Repo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Chunked Prefill** [3] | Splits huge prompts into bounded token chunks so short prompts / budgets don't stall behind 4K prompts. | TTFT tail (`p95`/`p99`), queue balance | Removes >90% long-prompt stall bubbles in Sarathi-Serve [3]. | Moderate (helpful for `S >= 2048` on L40S). | **Medium** (~150 LOC in `prefill_worker.py` + `kv_utils.py`). |
| **Prefix Caching** (RadixAttention) [5] | Retains KV blocks for shared system/few-shot prefixes in a radix/LRU tree across requests. | TTFT & Prefill MFU headroom | **87–96.5% TTFT reduction** at 50–90% cache hit rates [5]. | **High** for chat/agent templates; trivial KV RAM footprint on 48 GB L40S. | **Medium–High** (prefix trie + partial KV append in `prefill_worker`). |
| **SJF Scheduling** | Shortest-Job-First prefill admission orders short prompts ahead of long ones in `queue`. | Mean & p50 TTFT | Cuts average queueing delay in skewed prompt mixes. | **High** under `--mixed-prompts` (must add aging to avoid starvation). | **Low** (~20 LOC in `take_prefill_batch`). |
| **CUDA Graphs / Static KV** [16] | Captures decode step kernels once and replays with 1 CPU launch per step using fixed static cache buffers. | **TPOT / ITL** & Decode MBU% | Eliminates **70–80%** small-batch launch overhead [16]. | **Very High** — #1 single win for 1.1B eager decode on L40S! | **Medium** (bucketing batch sizes + `StaticCache` in `DecodeBatch`). |
| **FP8 Weights & KV Cache** [15] | Quantizes weights and/or KV tensors (`e4m3`) to 8-bit on Ada Lovelace (`sm_89`). | Throughput, Decode MBU, KV xfer time | Halves KV memory & transfer bytes; **up to 2–2.5x** throughput under memory pressure [15]. | **Very High** — L40S has `733 TFLOP/s` dense FP8 Tensor Cores [12] & halves KV copy bytes. | **Medium–High** (FP8 linear kernels + quantized `pack_batch_flat`). |
| **Speculative Decoding** [9] | Small draft model proposes $\gamma$ tokens; target model verifies all $\gamma+1$ tokens in 1 parallel pass on Decode GPU. | **TPOT / ITL** at low-to-medium batch | **2x–3x** wall-clock decode speedup at identical distribution [9]. | Moderate (at 1.1B, needs ultra-tiny draft e.g. 68M/160M or Medusa heads). | **High** (draft loop + tree/rejection verify inside `DecodeBatch`). |
| **Paged KV Cache** [4] | Replaces contiguous left-padded `DecodeBatch` with fixed-size KV blocks & block tables. | Max batch size, throughput, zero pad waste | Near-zero internal fragmentation; unlocks high concurrency [4]. | Moderate at 48 GB VRAM (48 GB already holds ~2M TinyLlama tokens), high impact for large contexts. | **High** (requires FlashInfer / Triton / vLLM paged attention kernel). |
| **P:D Ratio Tuning** [1, 2] | Scales independent P and D replicas (e.g., `2P:1D` for prefill-heavy RAG or `1P:2D` for long generation). | **Goodput / GPU** & cluster cost | **2x–7.4x** Goodput gains when matched to workload ratio [1]. | **High** on 4-GPU `g6e.12xlarge` (allows `2P:2D` or `3P:1D` vs `1P:1D`). | **Low** (extend `router.py` pool list + `launch_split.py`). |
| **RDMA / NIXL** [17] | Direct NIC/GPU-to-GPU RDMA KV block transfers over UCX / AWS EFA without host staging. | `kv_wait_p95_ms` & multi-node TTFT | Near-wire-speed multi-node KV transfer (`100–400 Gbps`) [17]. | **High** when scaling across `2× g6e.xlarge` or multi-node EFA (`100 Gbps` on `g6e.12xlarge`) [13]. | **Medium** (replace `dist.send`/`http` in `prefill_worker` & `decode_worker` with `nixl`). |

---

## 11. Conclusion and Future Work

We presented an end-to-end, engine-fair 2-GPU disaggregated prefill/decode prototype (`disaggregated-prefill-decode`) implementing token-budget batched prefill, persistent continuous decode batching, side-stream async KV transfers (HTTP, bulk NCCL, and layer-wise pipelined NCCL), and Goodput/MFU/MBU telemetry. All engine unit tests and 50-request concurrent end-to-end greedy-equivalence checks passed bit-identically on CPU across all transfer modes. Immediate future work comprises running the automated L40S benchmark matrix on `g6e.12xlarge` and `2× g6e.xlarge` to populate Section 8, integrating CUDA graphs (`StaticCache`) to eliminate 1B launch overhead on decode, and adding multi-replica `P:D` routing across all 4 L40S GPUs.

---

## Appendix A: Glossary of Terms and Abbreviations

- **AI (Arithmetic Intensity):** Ratio of useful floating-point operations to bytes moved from GPU memory ($\mathrm{FLOPs}/\mathrm{byte}$).
- **Async Hand-Off:** Returning token #1 to the client immediately after prefill while transferring the KV cache concurrently in the background.
- **BF16 (`bfloat16`):** 16-bit Brain Floating Point format (8-bit exponent, 7-bit mantissa), natively accelerated on NVIDIA Ada Lovelace (`L40S`).
- **Continuous Batching:** Iteration-level scheduling [8] where requests enter and exit a running decode batch at every token step.
- **CUDA Stream:** An independent asynchronous GPU command queue enabling memory transfers (`xfer_stream`, `copy_stream`) to overlap with compute.
- **Decode:** Autoregressive phase generating one token per active request per step, reading weights and cached KV states from HBM/GDDR6.
- **Disaggregation (P/D Split):** Separating prefill and decode onto distinct GPUs/workers [1, 2].
- **EFA (Elastic Fabric Adapter):** AWS low-latency network interface supporting OS-bypass / GPUDirect RDMA [13].
- **FLOPs / TFLOP/s:** Floating-point operations ($1\text{ TFLOP/s} = 10^{12}$ FLOPs/sec).
- **Goodput:** Maximum request rate (or requests/sec) simultaneously satisfying both TTFT and TPOT SLOs ($\ge 90\%$ attainment target) [1].
- **GQA (Grouped-Query Attention):** Sharing $H_{\mathrm{kv}}$ KV heads across $H_q$ query heads to shrink KV memory [10].
- **HBM / GDDR6 (VRAM):** High-speed on-package GPU memory (`864 GB/s` GDDR6 ECC on L40S [12]).
- **ITL (Inter-Token Latency):** Time elapsed between consecutive emitted tokens $t_k - t_{k-1}$.
- **KV Cache:** Persisted Key and Value projections per layer from earlier tokens.
- **Layer-wise Pipelining:** Streaming layer $\ell$'s KV slice while layer $\ell+1$ computes.
- **Left Padding:** Padding shorter prompts on the left so all batch rows align their rightmost active token.
- **MBU (Memory Bandwidth Utilization):** Achieved memory bytes/sec divided by hardware peak $BW_{\mathrm{peak}}$.
- **MFU (Model FLOPs Utilization):** Achieved useful FLOPs/sec divided by hardware peak $F_{\mathrm{peak}}$.
- **NCCL / Gloo:** PyTorch distributed backends; NCCL executes GPU P2P/collectives, Gloo runs on CPU.
- **P2P (Peer-to-Peer):** Direct GPU-to-GPU memory transfer over PCIe or NVLink without CPU bounce buffers.
- **P:D Ratio:** Ratio of dedicated prefill GPUs to decode GPUs.
- **Pinned Memory:** Page-locked host RAM allowing direct GPU DMA transfers.
- **Prefill:** Initial parallel forward pass over all $S$ prompt tokens producing the KV cache and token #1.
- **RDMA / NIXL:** Remote Direct Memory Access / NVIDIA Inference Xfer Library for wire-speed KV transport [17].
- **Ridge Point ($I_{\mathrm{ridge}}$):** Hardware ratio $F_{\mathrm{peak}} / BW_{\mathrm{peak}}$ separating memory-bound from compute-bound kernels [11].
- **SLO (Service-Level Objective):** Latency threshold contract (here $\tau_{\mathrm{TTFT}} = 350\text{ ms}$, $\tau_{\mathrm{TPOT}} = 40\text{ ms}$).
- **SSE (Server-Sent Events):** Streaming HTTP protocol (`text/event-stream`) used by `/generate`.
- **TPOT (Time Per Output Token):** Per-request average generation interval $(t_{\mathrm{last}} - t_{\mathrm{first}})/(n_{\mathrm{out}} - 1)$.
- **TTFT (Time to First Token):** Elapsed time from request submission to receiving token #1.

---

## Appendix B: Formulas and Worked `TinyLlama-1.1B` / `L40S` Numerical Examples

All worked examples below use exact constants extracted from `model_spec()` for `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`bfloat16`, $b=2$) and NVIDIA L40S datasheet specifications ($F_{\mathrm{peak}} = 362\times 10^{12}\text{ FLOP/s}$, $BW_{\mathrm{peak}} = 864\times 10^{9}\text{ B/s}$) [12]. Model constants: $L=22$, $d=2048$, $H_q=32$, $H_{\mathrm{kv}}=4$, $d_{\mathrm{head}}=64$, $V=32{,}000$, $N_{\mathrm{body}}=968{,}976{,}384$, $W_{\mathrm{step}}=2{,}069{,}024{,}768\text{ B}$ (`~2.069 GB`).

1. **KV Bytes per Token — Eq. (1):**
   $$\mathrm{KV}_{\mathrm{tok}} = 2 \times 22 \times 4 \times 64 \times 2 = 22{,}528\text{ bytes/token } (22.0\text{ KiB/tok})$$
   For a $S=600$-token prompt, total KV size = $600 \times 22{,}528 = 13{,}516{,}800\text{ B} \approx 12.89\text{ MiB}$.

2. **Prefill FLOPs ($S = 512$) — Eq. (2):**
   $$\mathrm{FLOPs}_{\mathrm{prefill}}(512) = 2(968{,}976{,}384)(512) + 2(22)(512^2)(2048) + 2(32{,}000)(2048) = 1.0160 \times 10^{12}\text{ FLOPs } (1.016\text{ TFLOP})$$

3. **Decode FLOPs per Token ($C = 512$) — Eq. (3):**
   $$\mathrm{FLOPs}_{\mathrm{decode}}(512) = 2(968{,}976{,}384) + 2(32{,}000)(2048) + 4(22)(512)(2048) = 2.1613 \times 10^{9}\text{ FLOPs } (2.161\text{ GFLOP})$$

4. **Arithmetic Intensity — Eq. (4):**
   - *Prefill ($S=512$):* $\mathrm{Bytes} = 2{,}069{,}024{,}768 + 512(22{,}528) = 2.0806\times 10^9\text{ B} \implies \mathrm{AI}_{\mathrm{prefill}}(512) = 488.32\text{ FLOP/B}$.
   - *Decode ($B=1, C=512$):* $\mathrm{Bytes} = 2{,}069{,}024{,}768 + 1(513)(22{,}528) = 2.0806\times 10^9\text{ B} \implies \mathrm{AI}_{\mathrm{decode}}(1, 512) = 1.039\text{ FLOP/B}$.
   - *Decode ($B=32, C=512$):* $\mathrm{FLOPs} = 32 \times 2.1613\times 10^9 = 69.16\text{ GFLOP}$, $\mathrm{Bytes} = 2.0690\times 10^9 + 32(513)(22{,}528) = 2.4388\times 10^9\text{ B} \implies \mathrm{AI}_{\mathrm{decode}}(32, 512) = 28.36\text{ FLOP/B}$.

5. **L40S Ridge Point & Attainable Ceiling — Eq. (5):**
   $$I_{\mathrm{ridge}} = \frac{362\times 10^{12}}{864\times 10^{9}} = 418.98\text{ FLOP/B}$$
   At $S=512$ ($\mathrm{AI}=488.32 > I_{\mathrm{ridge}}$), $P_{\mathrm{att}} = 362\text{ TFLOP/s}$ (compute-bound, ideal time $\approx 2.81\text{ ms}$). At decode $B=1$ ($\mathrm{AI}=1.039$), $P_{\mathrm{att}} = 1.039 \times 0.864 = 0.898\text{ TFLOP/s}$ (ideal step time $\approx 2.41\text{ ms}$).

6. **MFU and MBU (Worked Analytical Example) — Eq. (6):**
   - Suppose a $S=512$ prefill completes in $T = 4.0\text{ ms}$ on L40S: $\mathrm{MFU} = \frac{1.016\times 10^{12}}{0.004 \times 362\times 10^{12}} \times 100\% = 70.2\%$.
   - Suppose a $B=32$ decode step at $C=512$ completes in $T = 5.0\text{ ms}$ on L40S: $\mathrm{MBU} = \frac{2.4388\times 10^{9}}{0.005 \times 864\times 10^{9}} \times 100\% = 56.5\%$.

7. **TTFT — Eq. (7):**
   With $T_{\mathrm{queue}} = 2.0\text{ ms}$, $T_{\mathrm{prefill}} = 4.0\text{ ms}$, $T_{\mathrm{net}} = 0.8\text{ ms}$, async transfer ($\mathbb{I}_{\mathrm{sync}} = 0$): $\mathrm{TTFT} = 2.0 + 4.0 + 0 + 0.8 = 6.8\text{ ms}$. (With `--sync-transfer` and $T_{\mathrm{xfer}} = 12.0\text{ ms}$ HTTP copy, $\mathrm{TTFT} = 18.8\text{ ms}$.)

8. **TPOT and ITL — Eq. (8):**
   If $n_{\mathrm{out}} = 128$ tokens arrive between $t_{\mathrm{first}} = 0.010\text{ s}$ and $t_{\mathrm{last}} = 2.550\text{ s}$, $\mathrm{TPOT} = \frac{2.550 - 0.010}{127} = 20.0\text{ ms/tok}$. If a single prefill pause delays step $k=40$ such that $t_{40} - t_{39} = 0.120\text{ s}$, then $\mathrm{ITL}_{40} = 120.0\text{ ms}$.

9. **Dual-SLO Goodput per GPU — Eq. (9):**
   If $G=2$ GPUs serve $R=240$ requests over $T_{\mathrm{wall}} = 30.0\text{ s}$ at $\lambda=8\text{ req/s}$ and $228$ requests satisfy both $\mathrm{TTFT} \le 350\text{ ms}$ and $\mathrm{TPOT} \le 40\text{ ms}$ ($95\%$ attainment), then $\mathrm{Goodput}_{\mathrm{GPU}} = \frac{228}{2 \times 30.0} = 3.80\text{ req/s/GPU}$.

---

## Appendix C: Reproduction Guide (AWS Setup & Commands)

### C.1 Environment Setup (AWS `g6e.12xlarge` or `g6e.xlarge`)
```bash
git clone https://github.com/Jainish06/Disaggregated-prefill-decode.git
cd Disaggregated-prefill-decode
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0
nvidia-smi && nvidia-smi topo -m
```

### C.2 CPU Correctness Suite
```bash
python tools/make_tiny_model.py /tmp/tiny-llama
TEST_MODEL=/tmp/tiny-llama TEST_DEVICE=cpu TEST_DTYPE=float32 python tests/test_engine.py
# Live 50-request check: start baseline.py (--device cpu --dtype float32) & launch_split.py (--cpu --dtype float32), then:
python verify_correctness.py --concurrency 50 --max-new-tokens 32
```

### C.3 Full GPU Benchmark Commands (`g6e.12xlarge`, 2 GPUs)
```bash
# 1. Phase physics
CUDA_VISIBLE_DEVICES=0 python profile_phases.py --model $MODEL --dtype bfloat16 --out results/phases.json

COMMON_C="--mode concurrency --concurrencies 1,10,25,50 --mixed-prompts --max-new-tokens 128"
COMMON_P="--mode poisson --rates 1,2,4,8,16 --ttft-slo-ms 350 --tpot-slo-ms 40 --mixed-prompts --max-new-tokens 128"

# 2. Fair 2-GPU colocated control (GPUs 0 & 1)
CUDA_VISIBLE_DEVICES=0 python baseline.py --model $MODEL --dtype bfloat16 --port 8000 &
CUDA_VISIBLE_DEVICES=1 python baseline.py --model $MODEL --dtype bfloat16 --port 8010 &
python baseline_lb.py --backends http://127.0.0.1:8000,http://127.0.0.1:8010 --port 8020 &
python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu $COMMON_C --num-gpus 2 --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010
python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu $COMMON_P --num-gpus 2 --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010
# Stop baseline processes before starting split

# 3. Disaggregated split (repeat for --transfer-mode nccl, nccl --no-layerwise, and http)
python launch_split.py --model $MODEL --dtype bfloat16 --prefill-gpu 0 --decode-gpu 1 --transfer-mode nccl &
python benchmark.py --url http://127.0.0.1:8003 --label split_nccl $COMMON_C --num-gpus 2 --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002
python benchmark.py --url http://127.0.0.1:8003 --label split_nccl $COMMON_P --num-gpus 2 --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002

# 4. Tables & 6-panel plots
python plot_results.py --input-glob "results/*_concurrency.json" --chart-out results/concurrency_chart.png --table-out results/concurrency_table.md
python plot_results.py --input-glob "results/*_poisson.json"     --chart-out results/goodput_chart.png     --table-out results/goodput_table.md
```

### C.4 Multi-Node Option (`2× g6e.xlarge`, NCCL over VPC TCP)
Open TCP ports `8001, 8002, 8003, 29500` and ephemeral NCCL ports between Node A (Prefill) and Node B (Decode):
```bash
# Node B:
CUDA_VISIBLE_DEVICES=0 python decode_worker.py --model $MODEL --dtype bfloat16 --host 0.0.0.0 --port 8002 --transfer-mode nccl --master-addr <NODE_A_IP> --master-port 29500
# Node A:
CUDA_VISIBLE_DEVICES=0 python prefill_worker.py --model $MODEL --dtype bfloat16 --host 0.0.0.0 --port 8001 --decode-url http://<NODE_B_IP>:8002 --transfer-mode nccl --master-addr <NODE_A_IP> --master-port 29500
python router.py --host 0.0.0.0 --port 8003 --prefill-url http://127.0.0.1:8001 --decode-url http://<NODE_B_IP>:8002
```

---

## Appendix D: References

1. Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving," *USENIX OSDI*, 2024. arXiv:2401.09670.
2. P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, and R. Bianchini, "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," *ACM/IEEE ISCA*, 2024. arXiv:2311.18677.
3. A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," *USENIX OSDI*, 2024. arXiv:2403.02310.
4. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," *ACM SOSP*, 2023. arXiv:2309.06180.
5. L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, "SGLang: Efficient Execution of Structured Language Model Programs," *NeurIPS*, 2024. arXiv:2312.07104.
6. R. Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," *USENIX FAST*, 2025. arXiv:2406.18565.
7. A. K. Kamath et al., "POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference," *ACM ASPLOS*, 2025. arXiv:2410.18038.
8. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," *USENIX OSDI*, 2022.
9. Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," *ICML*, 2023. arXiv:2211.17192.
10. J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, and S. Sanghai, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," *EMNLP*, 2023. arXiv:2305.13245.
11. S. Williams, A. Waterman, and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Communications of the ACM*, 52(4):65–76, 2009.
12. NVIDIA Corporation, *NVIDIA L40S GPU Datasheet* (48 GB GDDR6 ECC, 864 GB/s, 362 TFLOP/s dense BF16 / 733 TFLOP/s FP8, PCIe Gen4 x16), 2023–2024.
13. Amazon Web Services, *Amazon EC2 G6e Instances Documentation* (`g6e.xlarge`, `g6e.12xlarge`, EFA and network specs).
14. P. Zhang, G. Zeng, T. Wang, and W. Lu, "TinyLlama: An Open-Source Small Language Model," arXiv:2401.02385, 2024.
15. vLLM Project, *Quantized KV Cache (`--kv-cache-dtype fp8`)* and *Disaggregated Prefilling / NixlConnector Documentation*, docs.vllm.ai.
16. NVIDIA Corporation / PyTorch, *CUDA Graphs for Low-Latency Inference Execution*, developer.nvidia.com.
17. NVIDIA Corporation, *NIXL: NVIDIA Inference Xfer Library* (UCX/Libfabric RDMA KV transfer for disaggregated serving), github.com/ai-dynamo/nixl.
