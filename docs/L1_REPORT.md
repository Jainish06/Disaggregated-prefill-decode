# L1 Report & Approach: Disaggregated Prefill / Decode LLM Inference

**Hardware Tested So Far:** AWS `g6.xlarge` (1 × **NVIDIA L4**, 24 GB VRAM, Ada Lovelace)  
**Model:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`bfloat16`)  
**Progress Status:** **Completed through Step 2** (GPU bring-up, Phase Physics profiling, 1-GPU Colocated Baseline benchmarks, and Split Pipeline live deployment + correctness setup).

---

## 1. The Big Idea (Explained in Plain Language)

When you send a prompt to an AI model (an **LLM**), the GPU actually does **two completely different kinds of work**:

1. **Prefill ("Reading the Prompt"):**  
   The model reads your entire input prompt all at once in one big parallel burst and produces the **first output token**.  
   - *Think of it like:* **Heavy batch math.** All GPU cores stay busy crunching big matrix multiplications. It is **compute-bound** (limited by how fast the GPU can do math).
2. **Decode ("Writing the Answer"):**  
   The model writes the rest of the reply **one token at a time**. To generate each single new token, the GPU must read all ~2.2 GB of model weights plus the stored conversation memory (**KV cache**) from memory.  
   - *Think of it like:* **A low-latency streaming API waiting on memory.** Most math cores sit idle waiting for bytes to arrive from GPU memory (**HBM**). It is **memory-bandwidth-bound**.

### Why Running Both on One GPU Hurts
Running Prefill and Decode on the same GPU is like running a **heavy video-rendering batch job** on the exact same server as a **live chat API**:
- Whenever a new user sends a long prompt, the GPU pauses everyone else's smooth word-by-word streaming to finish that heavy prefill math.
- Users who are mid-answer suddenly experience **stutters (tail-latency spikes)**.

**Our Goal (DistServe Approach):**  
Separate Prefill onto **Prefill Worker(s)** and Decode onto **Decode Worker(s)**, pass the **KV cache** asynchronously between them, and measure whether latency, smoothness, and **SLO Goodput** improve under load (10–50 concurrent users).

![Colocated Baseline vs Disaggregated Split Architecture](../results/l1_architecture_diagram.png)

---

## 2. Abbreviations & Terms Explained Simply

Every acronym and systems term used in this report and codebase:

### A. LLM Inference Basics
| Term / Abbrev | Stands For | Plain-Language Meaning |
| :--- | :--- | :--- |
| **LLM** | Large Language Model | Neural network that predicts text token by token (here: `TinyLlama-1.1B`). |
| **Token** | — | A chunk of text (~¾ of an English word on average). |
| **Prefill** | Prompt Processing Phase | First step: processes all `S` input tokens in parallel, builds the initial **KV cache**, and emits token #1. |
| **Decode** | Token Generation Phase | Loop after token #1: generates 1 token per step per user, reusing the **KV cache**. |
| **KV Cache** | Key–Value Cache | Saved attention states from earlier tokens so the GPU does not re-read the entire prompt on every new token. For TinyLlama-1.1B (`bfloat16`), 1 token of KV = ~22 KB (a 600-token prompt ≈ **13.5 MB**). |
| **GQA** | Grouped-Query Attention | Memory-saving attention design where multiple query heads share fewer Key/Value heads (TinyLlama has 32 Q heads sharing 4 KV heads), making KV caches 8× smaller and much faster to copy. |
| **SSE** | Server-Sent Events | HTTP streaming format (`text/event-stream`) that sends each token to the client immediately as it is created instead of waiting for the whole paragraph. |

### B. Latency, Smoothness & Goodput Metrics
| Term / Abbrev | Stands For | Plain-Language Meaning |
| :--- | :--- | :--- |
| **TTFT** | Time to First Token | How long the user waits from clicking "Send" until **token #1** appears (`queue + prefill + network`). Lower is better. |
| **TPOT** | Time Per Output Token | Average time per generated token *after* token #1: `(t_last - t_first) / (tokens - 1)`. Lower is better. |
| **ITL** | Inter-Token Latency | Every individual gap between consecutive tokens. Average TPOT can look okay while **p95/p99 ITL** exposes annoying freezes/stutters! |
| **p50 / p95 / p99** | 50th / 95th / 99th Percentile | `p50` = typical median user; `p95` = worst 5% experience; `p99` = worst 1% tail spike. |
| **SLO** | Service-Level Objective | Target latency contract users expect (in our tests: **TTFT ≤ 350 ms** and **TPOT ≤ 40 ms**). |
| **Dual-SLO Attainment** | — | Percentage of requests that satisfy **both** the TTFT SLO and the TPOT SLO at the same time. |
| **Goodput** | Good Throughput (`req/s`) | **DistServe's headline metric:** requests per second that *actually meet both SLOs* (typically evaluated where ≥ 90% of requests pass). |
| **tok/s** & **tok/s/GPU** | Tokens per Second | Raw output generation speed. Reporting **per GPU** (`tok/s/GPU`) keeps 1-GPU vs 2-GPU comparisons honest. |

### C. GPU Hardware & Physics Terms
| Term / Abbrev | Stands For | Plain-Language Meaning |
| :--- | :--- | :--- |
| **HBM / VRAM** | High-Bandwidth Memory | Fast on-chip GPU memory holding model weights and KV caches (L4 has 24 GB GDDR6 at **300 GB/s** peak). |
| **FLOPs / TFLOP/s** | Floating-Point Operations | Amount of math work (L4 peak BF16 Tensor Core rate = **121 TFLOP/s**). |
| **AI** | Arithmetic Intensity | `FLOPs ÷ Bytes moved from GPU memory`. High AI = math-limited; low AI = memory-limited. |
| **Ridge Point** | Compute/Memory Crossover | `Peak FLOP/s ÷ Peak Memory BW`. For the NVIDIA L4: `121 TB/s-equiv ÷ 300 GB/s ≈ 403 FLOP/byte`. Prompts longer than ~400 tokens cross this ridge into compute saturation. |
| **MFU** | Model FLOPs Utilization | `% of peak GPU math speed` actually used for useful (non-padding) math. High MFU is the goal for **Prefill**. |
| **MBU** | Memory Bandwidth Utilization | `% of peak GPU memory speed` used. This is the right efficiency metric for **Decode**. |

### D. Scheduling & Communication Terms
| Term / Abbrev | Stands For | Plain-Language Meaning |
| :--- | :--- | :--- |
| **Colocated** | — | Running both Prefill and Decode on the **same GPU**. |
| **Disaggregated** | — | Running Prefill and Decode on **separate GPUs** (also called P/D split). |
| **Continuous Batching** | Iteration-Level Batching | Adding new users into a running decode batch and dropping finished users *after every single token step*, instead of waiting for the slowest user in a batch to finish. |
| **Left Padding** | — | Aligning prompts of different lengths on the right by adding empty pad tokens on the left, so every row's newest token is in the last column. |
| **Padding Waste (%)** | — | Fraction of tokens in a prefill batch that were empty pads instead of real prompt tokens. |
| **CUDA Stream** | GPU Work Queue | Independent lane of work on the GPU. Putting KV copy on a **side stream** lets data transfer overlap with math on the main stream. |
| **Pinned Memory** | Page-Locked Host RAM | CPU memory locked so the GPU DMA engine can copy tensors directly out of VRAM without extra CPU staging copies. |
| **Async Hand-Off** | Asynchronous Transfer | Prefill sends token #1 to the user *immediately* while copying the KV cache to Decode in the background (`kv_wait_s` measures if Decode ever had to wait for it). |
| **NCCL** | NVIDIA Collective Comm. Library | Fast GPU-to-GPU communication library (uses NVLink, PCIe P2P, or RDMA/InfiniBand). Falls back to **Gloo** on CPU. |
| **Layer-wise Pipelining** | — | Sending transformer layer $\ell$'s KV cache while layer $\ell+1$ is still computing, hiding copy latency behind compute. |
| **P:D Ratio** | Prefill : Decode GPU Ratio | How many GPUs are assigned to Prefill vs. Decode (e.g., `1:1` on 2 GPUs, or `2:1` / `1:2` in larger clusters). |

---

## 3. What Has Been Done So Far (Steps 0 → 2)

| Step | Action Completed | Output / Result |
| :--- | :--- | :--- |
| **Setup** | Installed NVIDIA 595 driver (`CUDA 13.2`) on the `g6.xlarge` (`NVIDIA L4 24 GB`) and verified `.venv` with PyTorch + `TinyLlama-1.1B-Chat-v1.0` (`bfloat16`). | `NVIDIA L4` detected (`121 TFLOP/s`, `300 GB/s`). |
| **Step 0** | Ran `profile_phases.py` on GPU 0 to measure real L4 prefill & decode physics. | Saved `results/phases.json` and `results/phases.png`. |
| **Step 1** | Started colocated `baseline.py` on GPU 0 (`:8000`) and ran mixed-prompt **Concurrency** (`1–50`) and **Poisson** (`1–16 req/s`) sweeps. | Saved `results/baseline_1gpu_concurrency.json` & `baseline_1gpu_poisson.json`. |
| **Step 2** | Launched the 3-process split cluster (`prefill_worker :8001`, `decode_worker :8002`, `router :8003`) over HTTP KV hand-off on GPU 0 alongside baseline for live parity check (`verify_correctness.py`). | All workers healthy on GPU 0 (`nvidia-smi` shows `prefill_worker`, `decode_worker`, and `baseline` loaded). |

---

## 4. L1 Findings Report (Measured Data on NVIDIA L4)

### Finding 1: Proof of Two Distinct Physics Regimes (`results/phases.png`)

![Single-GPU Phase Physics on NVIDIA L4](../results/phases.png)

**Prefill Sweep (`batch = 1`, varying prompt length `S`):**

| Prompt Length (`S`) | Latency | Achieved TFLOP/s | MFU % | Arithmetic Intensity | Regime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `64` tokens | `17.70 ms` | `7.04` | `5.8%` | `60.1 FLOP/B` | Launch / memory bound |
| `128` tokens | `17.81 ms` | `14.01` | `11.6%` | `120.5 FLOP/B` | Rising toward ridge |
| `256` tokens | `18.37 ms` | `27.34` | `22.6%` | `242.0 FLOP/B` | Transitional |
| `512` tokens | `28.31 ms` | `35.89` | **`29.7%`** | `488.3 FLOP/B` | **Crossed L4 ridge (~403)** |
| `1024` tokens | `55.62 ms` | `37.38` | **`30.9%`** | `993.8 FLOP/B` | **Compute-bound plateau** |

**Decode Sweep (`context = 512`, varying continuous batch size `B`):**

| Batch Size (`B`) | Step Time | Output Speed | Memory BW | MBU % | MFU % |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `16.62 ms` | `60.2 tok/s` | `125.2 GB/s` | `41.7%` | `0.11%` |
| `4` | `17.18 ms` | `232.8 tok/s` | `123.2 GB/s` | `41.1%` | `0.42%` |
| `16` | `17.50 ms` | `914.4 tok/s` | `129.0 GB/s` | `43.0%` | `1.63%` |
| `32` | `17.37 ms` | `1,841.9 tok/s` | `140.8 GB/s` | `46.9%` | `3.29%` |
| `64` | `19.97 ms` | `3,204.2 tok/s` | `141.3 GB/s` | **`47.1%`** | `5.73%` |
| `128` | `32.47 ms` | `3,942.2 tok/s` | `110.2 GB/s` | `36.7%` | `7.05%` |

> **What this proves in plain words:**  
> Decoding 32 users at once takes almost the **exact same time per step (`17.37 ms`)** as decoding 1 user (`16.62 ms`), giving **30.6× higher output speed** (`1,842 vs 60 tok/s`). Meanwhile, reading a single 1,024-token prompt takes **`55.6 ms`**—more than **3× longer** than an entire 32-user decode step!

---

### Finding 2: Colocated Interference Under Concurrency (`1 → 50` Users)

![Baseline 1-GPU Concurrency Sweep on NVIDIA L4](../results/l1_baseline_concurrency.png)

*Workload: Mixed short (~100 tok) and long (~600 tok) prompts, `max_new_tokens=128`, SLO: TTFT ≤ 350 ms & TPOT ≤ 40 ms.*

| Concurrency | Requests | Output (`tok/s`) | TTFT p50 / p95 (ms) | TPOT p50 (ms) | ITL p50 / p95 / p99 (ms) | Dual-SLO Met | Goodput (`req/s`) | Prefill MFU / Decode MBU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `4` | `57.1` | `25.9 / 31.6` | `17.3` | `17.1 / 18.3 / 24.9` | **100%** | `1.00` | `27.5% / 40.4%` |
| `10` | `40` | `359.7` | `86.2 / 449.6` | `23.0` | `19.6 / 40.1 / 86.8` | **77.5%** | `4.61` | `20.1% / 38.5%` |
| `25` | `100` | `611.2` | `369.1 / 997.4` | `32.1` | `21.1 / 87.4 / 374.5` | **46.0%** | `4.92` | `17.9% / 40.4%` |
| `50` | `200` | `829.5` | `477.1 / 1,973.8` | `48.0` | `23.3 / 132.3 / 745.5` | **7.0%** | `0.98` | `17.3% / 43.4%` |

> **The Smoking Gun at 50 Concurrent Users:**  
> Typical token-to-token speed (`ITL p50`) is still fast at **`23.3 ms`**, yet **`ITL p99` explodes 32× to `745.5 ms`**, **`TTFT p95` hits nearly 2 seconds (`1,973.8 ms`)**, and **93% of requests fail their SLO**.  
> Why? Server telemetry shows GPU 0 spent **`7.52 s` out of `14.24 s` wall time** running 34 batched prefills (`39.6%` padding waste), repeatedly freezing the ~43-user decode batch whenever new prompts arrived.

---

### Finding 3: Goodput Saturation Cliff in Open-Loop Poisson Load

![Baseline 1-GPU Poisson Goodput Sweep on NVIDIA L4](../results/l1_baseline_poisson.png)

*Workload: Requests arrive randomly via a Poisson process over 30-second windows.*

| Arrival Rate | Requests | Output (`tok/s`) | TTFT p50 / p95 (ms) | TPOT p50 (ms) | ITL p95 / p99 (ms) | Dual-SLO Met | Goodput (`req/s`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1 req/s` | `34` | `68.0` | `36.0 / 48.8` | `19.8` | `20.9 / 51.2` | **100%** | `1.13` |
| `2 req/s` | `66` | `135.3` | `34.4 / 50.3` | `20.5` | `26.4 / 51.8` | **100%** | `2.18` |
| `4 req/s` | `121` | `222.8` | `40.1 / 78.9` | `22.1` | `41.2 / 72.5` | **100%** | `3.93` |
| `8 req/s` | `229` | `446.6` | `40.2 / 88.4` | `26.0` | `54.3 / 107.7` | **100%** | **`7.34`** |
| `16 req/s` | `449` | `848.3` | `85.6 / 713.3` | `55.4` | `179.8 / 296.1` | **4.7%** | **`0.63`** |

> **Key Takeaway:**  
> Notice the **Throughput Illusion**: raw `tok/s` almost doubled from `446.6` (`8 req/s`) to `848.3 tok/s` (`16 req/s`)—so looking only at raw `tok/s` makes `16 req/s` look "faster." In reality, **Goodput collapsed from `7.34 req/s` to `0.63 req/s`** because 95.3% of users missed their TTFT/TPOT latency SLOs!

---

## 5. Engineering Approach (How Our System Works)

To make sure any speedup comes purely from **disaggregation** (and not from unequal code), both the baseline and the split system run on the exact same inference engine (`kv_utils.py` + `scheduling.py`):

1. **Fair Engine Parity (`baseline.py` vs `prefill_worker.py` + `decode_worker.py`):**
   - **Token-Budget Batched Prefill:** Queued prompts are packed into one prefill forward pass up to `--max-prefill-tokens 8192` with `logits_to_keep=1` (skipping unnecessary output vocabulary projections on prompt tokens).
   - **Persistent `DecodeBatch`:** Instead of re-padding every user's KV cache on every single token, KV tensors stay in a persistent contiguous GPU batch buffer and are only rebuilt when a user joins or finishes.
   - **Vectorized Sampling:** One GPU→CPU sync per batch step instead of one per user.
2. **Async KV Hand-Off & Side CUDA Streams:**
   - As soon as `prefill_worker` finishes computing token #1, it immediately sends token #1 back via `router.py` so **TTFT does not wait for the KV copy**.
   - Meanwhile, the flat packed KV buffer (`[L, 2, 1, H_kv, S_i, D]`) moves to `decode_worker` on a **side CUDA stream** (pinned host memory + HTTP bytes, or NCCL P2P bulk / layer-wise pipelined).
   - Any time `decode_worker` actually has to wait for KV arrival is measured transparently as `kv_wait_s`.
3. **Fair 2-GPU Normalization (`baseline_lb.py`):**
   - On a 2-GPU host (`g6e.12xlarge` or `2 × g6e.xlarge`), comparing 2 split GPUs against 1 baseline GPU isn't fair on raw `tok/s`. Therefore, we benchmark **2 colocated baseline replicas behind `baseline_lb.py`** and compare every metric **per GPU** (`tok/s/GPU` and `Goodput/GPU`).

---

## 6. Next Steps (Finishing Step 3 & Scaling to 2 Physical GPUs)

1. **Finish Step 3 on Current `g6.xlarge` (1 × L4):**
   - Stop the idle `baseline.py` process (`kill 2929`) so only the split workers occupy GPU 0.
   - Run `benchmark.py` against `:8003` with `--label split_http_1gpu` (both concurrency and Poisson) and plot `baseline_1gpu` vs `split_http_1gpu` via `plot_results.py`.
   - *Expected honest result on 1 GPU:* validates end-to-end streaming and quantifies HTTP KV-copy overhead (`kv_wait_p95_ms`), while still sharing GPU 0 compute/HBM.
2. **Run Real 2-GPU Disaggregation (`g6e.12xlarge` or 2 × `g6e.xlarge`):**
   - Run `baseline_2gpu` (`baseline_lb.py`), `split_nccl` (layer-wise pipelined P2P), `split_nccl_bulk` (`--no-layerwise`), and `split_http`.
   - Compare **p95/p99 ITL**, **Dual-SLO Goodput/GPU**, **Prefill MFU%**, **Decode MBU%**, and **`kv_wait_p95_ms`**.
