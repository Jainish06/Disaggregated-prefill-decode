# Executive R&D Technical Report: Disaggregated Prefill/Decode Characterization, Model Scaling, Token Geometry, and Scheduler Optimization on NVIDIA L4

**Prepared For:** Accelerator & Inference Systems Architecture Review (NVIDIA / AMD)  
**Testbed Platform:** Single-Node GPU Host (`1 × NVIDIA L4`, Ada Lovelace AD104, `24 GB GDDR6 ECC`, `121 TFLOP/s` BF16 Tensor Core peak, `300 GB/s` memory bandwidth, `72 W` TDP, PCIe Gen4 ×16)  
**Precision & Models Evaluated:** `bfloat16` across `Qwen2.5-0.5B-Instruct`, `TinyLlama-1.1B-Chat-v1.0`, and `Qwen2.5-3B-Instruct`  
**Empirical Scope & Service-Level Objectives (SLOs):** Dual latency targets defined as `TTFT <= 350 ms` and `TPOT <= 40 ms`. All measurements are direct empirical captures on a single NVIDIA L4; hardware-direct multi-GPU KV transport (NVLink, GPUDirect RDMA, UALink, Infinity Fabric) is analyzed purely from architectural transfer physics as the downstream scale-out target.

---

## 1. Executive Summary

Autoregressive transformer serving combines two fundamentally incompatible computational kernels inside a single request lifecycle: **Prefill** (compute-intensive `GEMM` over all input tokens, governing Time to First Token, `TTFT`) and **Decode** (memory-bandwidth-bound `GEMV` across model weights and accumulated Key-Value history, governing Time Per Output Token, `TPOT`, and step-to-step Inter-Token Latency, `ITL`). Co-locating both phases behind a unified scheduler causes severe resource contention and head-of-line interference under mixed prompt lengths.

This R&D evaluation quantifies inference behavior **before disaggregation** (monolithic co-located continuous batching) and **after disaggregation** (asynchronous Prefill-to-Decode split with early first-token emission and asynchronous KV cache hand-off) across `1 × NVIDIA L4`, varying concurrency, arrival rate, parameter count (`0.5B → 3B`), prompt/output token geometry, and scheduler admission budgets:

1. **Co-Location Tail-Latency Collapse (Before Disaggregation):** At `50` concurrent users on `TinyLlama-1.1B`, co-located serving maintains a fast median step cadence (`ITL p50 = 23.3 ms`), yet prompt prefill preemption drives `ITL p95` to `132.3 ms` and `ITL p99` to `745.5 ms` (**32×** above median). Dual-SLO attainment collapses to **7.0%**, limiting Goodput to **0.98 req/s**.
2. **Asynchronous Split Eliminates Decode Stalls While Exposing Transport Overhead (After 1-GPU HTTP Split):** Decoupling prefill admission from persistent decode looping reduces `25`-user `ITL p95` by **35.1%** (`87.4 → 56.7 ms`) and `50`-user `ITL p95` by **32.6%** (`132.3 → 89.1 ms`), raising `C = 25` dual-SLO attainment from **46.0% → 68.0%** and Goodput by **38.4%** (`4.92 → 6.81 req/s`). However, staging the KV cache over HTTP (Device-to-Host → CPU serialization → Host-to-Device) alongside single-device time-slicing introduces **320.8–502.3 ms** of KV wait latency at heavy load, reducing peak raw throughput (`829.5 → 729.6 tok/s` at `C = 50` and `0%` SLO at `16 req/s` Poisson load).
3. **Architectural Operating Regimes Across Model Scale (`0.5B → 3B`):** Phase profiling proves that small models (`0.5B` at `~17.1–29.6% MBU` and `1.1B` up to `B = 32`) are bottlenecked by a **~17–20 ms host kernel-launch floor** rather than silicon bandwidth, whereas `Qwen2.5-3B` saturates real L4 hardware limits (**69.6% decode MBU**, `208.8 GB/s` realized bandwidth, and **39.2% prefill MFU**, `47.5 TFLOP/s`). Across models, HTTP KV wait scales nearly monotonically with GQA KV payload size and prefill latency (`167.2 ms` on `0.5B` at `12 KiB/tok` → `312.4 ms` on `1.1B` at `22 KiB/tok` → `806.2 ms` on `3B` at `36 KiB/tok`).
4. **Workload Token Geometry Governs Phase Sensitivity:** Prompt-heavy workloads (`~2,100 in → 32 out`) collapse `3B` co-located throughput to **88.5 tok/s** (`TTFT p95 = 7,363.5 ms`) and split throughput to **56.7 tok/s** (`TTFT p95 = 12,568.6 ms`), whereas output-heavy workloads (`~90 in → 384 out`) amortize prefill and KV transfer costs across 384 decode iterations, achieving **672.9 tok/s** co-located and **623.3 tok/s** split (**92.6%** parity with nearly identical `ITL p95`: `38.5 vs. 39.6 ms`).
5. **Admission & Batching Budgets Deliver the Highest Immediate Single-GPU Gain:** Widening `3B` scheduler admission caps from `(1024 prefill tokens, 8 decode slots)` to `(8192 prefill tokens, 64 decode slots)` unlocks a **2.29× throughput speedup** (`191.9 → 439.0 tok/s`) and a **6.5× tail TTFT reduction** (`14,538.2 → 2,241.2 ms`) at `C = 25`, trading only **+5.9 ms** in `ITL p95` (`34.7 → 40.6 ms`).

---

## 2. Inference Physics & Architectural Mechanics: Before vs. After Disaggregation

### 2.1 Dual-Phase Roofline Physics & KV Cache Geometry

Transformer inference executes two mechanically distinct phases whose hardware footprints sit on opposite ends of the Roofline model:

* **Prefill Phase (Prompt Ingestion — Compute-Bound):** All prompt tokens $S$ are evaluated simultaneously via causal self-attention and large Matrix-Matrix Multiplications (`GEMM`). Because weight matrices loaded from GPU memory are reused across all $S$ tokens, arithmetic intensity ($I = \text{FLOPs} / \text{Bytes}$) scales approximately linearly with $S$. Once $I$ crosses the accelerator's **Roofline Ridge Point** ($I_{\text{ridge}} = \text{Peak TFLOP/s} / \text{Peak GB/s} = 121{,}000 / 300 = \mathbf{403.3\text{ FLOP/Byte}}$ on NVIDIA L4 in BF16), Tensor Core / Matrix Core compute throughput—not memory bandwidth—bounds `TTFT`. Attention cost also introduces an $O(S^2)$ term that dominates latency at long contexts (`2K–4K+`).
* **Decode Phase (Autoregressive Token Generation — Memory-Bandwidth-Bound):** After token #1 is emitted, each decode step generates one token per active sequence in batch $B$ via Matrix-Vector (`GEMV`) / narrow-matrix kernels. Nearly every byte of model weights plus all historical KV cache tensors across all active requests must stream from GPU DRAM into SRAM for just $2B$ MAC operations per weight parameter. At small batch sizes ($B = 1 \text{ to } 16$), arithmetic intensity stays between **1.0 and 15.6 FLOP/Byte**, leaving **>95% of Tensor Cores idle**. Decode throughput and `TPOT` are bounded either by **HBM/GDDR6 bandwidth** or, for sub-2B models, by **CPU-to-GPU kernel dispatch overhead**.

The KV cache memory footprint transferred during generation—and physically migrated during disaggregation—depends strictly on transformer depth ($L$), Key-Value head count under Grouped-Query Attention ($H_{\text{kv}}$), head dimension ($D_h$), and precision bytes per element ($b = 2$ for BF16):

$$\text{KV Bytes per Token} = 2 \times L \times H_{\text{kv}} \times D_h \times b$$

| Model | Transformer Layers ($L$) | Attention Geometry ($H_q : H_{\text{kv}}$, $D_h$) | Weight Size (BF16) | KV Cache / Token | 2,048-Token KV Payload | Concurrent 25× Mixed KV Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B-Instruct** | 24 | GQA 14:2 ($D_h = 64$) | `~1.0 GB` | **`12.0 KiB/tok`** | `24.0 MiB` | `~176 MiB` |
| **TinyLlama-1.1B-Chat-v1.0** | 22 | GQA 32:4 ($D_h = 64$) | `~2.2 GB` | **`22.0 KiB/tok`** | `44.0 MiB` | `~323 MiB` |
| **Qwen2.5-3B-Instruct** | 36 | GQA 16:2 ($D_h = 128$) | `~6.2 GB` | **`36.0 KiB/tok`** | `72.0 MiB` | `~527 MiB` |

Although `Qwen2.5-3B` uses an aggressive `8:1` GQA ratio ($H_{\text{kv}} = 2$), its deeper 36-layer stack and `128`-wide heads produce **3×** the KV traffic per token (`36.0 KiB/tok`) of `0.5B` and **1.64×** that of `1.1B`. This exact multiplier explains the cross-model KV transfer bottlenecks observed under disaggregation.

---

### 2.2 Detailed Walkthrough of Figure 1: Topology & Micro-Timeline Comparison

![Architectural Topology and Micro-Timeline Before vs. After Disaggregation](figures/exec_fig1_before_after_arch.png)
*Figure 1: End-to-end architectural state transition from Stage 0 (monolithic co-located continuous batching before disaggregation) to Stage 1 (asynchronous Prefill/Decode split with immediate Token #1 delivery), paired with temporal execution timelines.*

#### Panel A — Architectural Topology Comparison (Before vs. After)
* **STAGE 0 — Before Disaggregation (Monolithic Co-Located Engine):** Incoming requests from both closed- and open-loop clients enter a single **Prefill-First Scheduler** managing one contiguous KV tensor pool on `1 × NVIDIA L4`. The scheduler greedily groups newly arrived prompts into prefill batches (exhibiting up to **40.6% padding waste** under variable mixed prompt lengths) and preempts any ongoing decode step on the **Shared GPU Execution Engine**. Because Prefill (`GEMM`) and Decode (`GEMV`) share identical Streaming Multiprocessors (SMs) and GDDR6 controllers, each heavy prefill execution monopolizes the entire GPU pipeline. Active decode users experience deterministic freezes measured directly in our tail metrics (`TinyLlama-1.1B` at `C = 50`: `ITL p50 = 23.3 ms` jumping to `ITL p99 = 745.5 ms`).
* **STAGE 1 — After Async Prefill / Decode Split (Measured 1-GPU HTTP Split vs. Scale-Out Architecture):** Requests arrive at an **Async Router** that cleanly bifurcates the lifecycle into three asynchronous steps:
  1. The router dispatches the prompt exclusively to the **Prefill Engine**, which computes batched prompt attention and **immediately emits Token #1** back to the router and client stream (`TTFT` clock stops here, decoupled from decode slot queueing).
  2. Concurrently, on a non-blocking CUDA stream, the Prefill Engine copies the newly computed KV state out to the **KV Transport Plane** and signals a handle ID to the **Decode Engine**.
  3. Once KV materialization completes, the Decode Engine admits the request into its persistent `DecodeBatch` loop and streams tokens #2…N smoothly without waiting behind incoming prompt prefills.
* **Critical Transport Distinction (1-GPU HTTP vs. Industry Production Scale-Out):** On this single-L4 testbed, the **HTTP KV Plane** must execute a triple hop (`GPU VRAM → Host Pinned RAM [D2H] → Python/HTTP payload serialization → Host RAM → GPU VRAM [H2D]`) while Prefill and Decode processes simultaneously contend for the same L4 hardware contexts and memory bus. This explains why 1-GPU HTTP split successfully cures decode ITL jitter (`-35% ITL p95`), yet introduces `321–806 ms` of background KV wait latency and halves effective `MBU` at saturation. In multi-GPU production stacks—such as **NVIDIA Dynamo + NIXL (GPUDirect RDMA / NVLink)** and **AMD ROCm + vLLM + Mooncake Transfer Engine (HIP `dmabuf` / RoCEv2 / Infinity Fabric)**—the transport plane shifts tensors directly VRAM-to-VRAM with zero host CPU bounce and can even overlap per-layer KV transfers during prefill execution (**layer-wise pipelining**).

#### Panel B — Micro-Timeline Causality (Why ITL Spikes Disappear After Split)
* **Top Track (`Before — Colocated GPU 0`):** Notice how Request `A` emits four crisp ~17 ms decode tokens (`D`), then pauses completely for an entire prefill duration (`P(Req B,C Heavy)`) before emitting token #5, and pauses again during `P(Req D)`. That preemption window equals the observed tail gap (`ITL p95 = 132.3 ms`, `p99 = 745.5 ms`). Moreover, at mixed prompt distributions, padding shorter prompts to the longest prompt in the prefill batch wastes **32.4–40.6%** of prefill Tensor Core work.
* **Bottom Three Tracks (`After — 1-GPU Async HTTP Split`):** Prefill runs `P(A) → Tok#1`, immediately followed by `P(B,C) → Tok#1` and `P(D) → Tok#1`. Meanwhile, on the orange **HTTP KV Plane**, Request `A`'s KV cache traverses D2H → CPU → H2D; the Decode Worker displays a `KV Wait (Req A)` gap *before* Request `A`'s decode loop runs (`kv_wait_p95`), after which Request `A`—followed smoothly by `B, C, D`—steps continuously on the green Decode track (`D`). Crucially, once Request `B` is in decode, `P(D)` no longer interrupts Decode batch execution cleanly except via residual 1-GPU context sharing.

---

## 3. Empirical Roofline & Phase Characterization on NVIDIA L4

To separate algorithmic overhead from true hardware saturation prior to running full serving workloads, isolated micro-benchmarks were captured across prompt lengths $S \in [64, 4096]$ (prefill) and decode batch sizes $B \in [1, 128]$ for all three models on `1 × NVIDIA L4` (`121 TFLOP/s` BF16 peak, `300 GB/s` memory bandwidth, **Ridge Point `403.3 FLOP/Byte`**).

![Empirical NVIDIA L4 Roofline Analysis and Step Latency Floor](figures/exec_fig2_l4_roofline.png)
*Figure 2: Panel A maps measured prefill (dashed lines, circles) and decode (solid lines, squares) TFLOP/s across all three models directly onto the NVIDIA L4 roofline ceiling. Panel B plots measured decode step latency versus batch size, isolating the CPU kernel-launch floor from true memory-bandwidth scaling.*

### Detailed Interpretation of Figure 2 & Measured Phase Regimes

| Model | Prefill `S=64` (ms / MFU) | Prefill `S=512` (ms / MFU) | Prefill `S=2048` (ms / MFU) | Prefill `S=4096` (ms / MFU) | Decode `B=1` (ms / GB/s / MBU) | Decode `B=32` (ms / tok/s / MBU) | Decode `B=128` (ms / tok/s / MBU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `20.4 ms` (`1.9%`) | `20.6 ms` (`15.2%`) | `44.2 ms` (`30.8%`) | `101.6 ms` (`29.7%`) | `19.4 ms` (`51.2 GB/s`, `17.1%`) | `20.4 ms` (`1,567`, `19.5%`) | `20.4 ms` (`6,270`, `29.6%`) |
| **TinyLlama-1.1B** | `17.7 ms` (`5.8%`) | `28.3 ms` (`29.7%`) | `55.6 ms` @1K (`30.9%`)* | N/A (`max_pos=2048`) | `16.6 ms` (`125.2 GB/s`, `41.7%`) | `17.4 ms` (`1,842`, `46.9%`) | `32.5 ms` (`3,942`, `36.7%`) |
| **Qwen2.5-3B** | `33.5 ms` (`8.8%`) | `66.9 ms` (`35.6%`) | **`252.4 ms` (`39.2%`)** | **`550.9 ms` (`37.8%`)** | `29.7 ms` (**`208.8 GB/s`**, **`69.6%`**) | `38.3 ms` (`836`, `59.1%`) | `65.8 ms` (`1,945`, `43.8%`) |

*\*TinyLlama-1.1B has a native 2,048-token context limit; peak isolated prefill was measured up to `S = 1024` (`55.62 ms`, `37.38 TFLOP/s`, `30.90% MFU`).*

1. **Panel A — Roofline Zone Crossing & Model Hierarchy:**
   * All **decode curves (squares)** lie strictly left of the vertical `403.3 FLOP/Byte` ridge point (`I = 1.02` at `B = 1` up to `73–94 FLOP/Byte` at `B = 128`). Even at batch `128`, decode never exits the memory-bandwidth-bound triangle.
   * **Prefill curves (circles)** cross the ridge point between `S = 256` and `S = 512` (`I = 380–488 FLOP/Byte` at `S = 512` and `940–994 FLOP/Byte` at `S = 1024`), transitioning onto the horizontal `121 TFLOP/s` compute plateau. Realized prefill `MFU` peaks at **30.8% (`0.5B`)**, **30.9% (`1.1B`)**, and **39.2% (`3B`, `47.48 TFLOP/s`)**, consistent with standard BF16 Transformer forward passes under non-fused eager execution where layernorm/RoPE/softmax memory ops and short residual shapes cap utilization below dense GEMM peak.
2. **Panel B — The `17–20 ms` Host Kernel-Launch Wall (`0.5B` & `1.1B` vs. `3B`):**
   * Look closely at the flat teal (`0.5B`) and blue (`1.1B`) decode traces in **Figure 2B**: increasing `Qwen2.5-0.5B` batch size **128×** (`B = 1 → 128`) changes per-step latency by almost nothing (`19.42 ms → 20.41 ms`) while realized bandwidth climbs from `51.2 GB/s` (`17.1% MBU`) to `88.7 GB/s` (`29.6% MBU`). Why? Eager Python/PyTorch operator dispatch across 24–36 transformer layers incurs a fixed **~17–20 ms CPU launch floor** per forward step that exceeds raw DRAM transfer time (`1 GB / 300 GB/s = 3.3 ms` ideal for `0.5B`). Consequently, **host launch orchestration—not GPU bandwidth—controls `0.5B` and small-batch `1.1B` latency**, directly proving why **CUDA Graphs (NVIDIA) / HIP Graphs (AMD)** would deliver multi-fold `TPOT` speedups on `<2B` models.
   * By contrast, `Qwen2.5-3B` loads `~6.2 GB` of BF16 parameters plus KV tensors every decode step (`6.2 GB / 300 GB/s ≈ 20.7 ms` physical transfer floor), pushing actual step time to `29.65 ms` at `B = 1` (**69.6% MBU**, `208.8 GB/s`) and driving a steep monotonic slope past `B = 16`, crossing the **`40 ms TPOT SLO` line between `B = 32` (`38.27 ms`) and `B = 64` (`45.30 ms`)**. Thus, `3B` genuinely saturates NVIDIA L4 memory bandwidth at `B <= 32` and serves as the decisive hardware-bound benchmark.

---

## 4. Before vs. After Disaggregation Under Load (`TinyLlama-1.1B`, `1 × NVIDIA L4`)

Both architectures—**Before Disaggregation (`baseline_1gpu`)** and **After Async Split (`split_http_1gpu`)**—were benchmarked identically using mixed prompt lengths (`~450` words mean, `128` generated tokens) under two complementary load generators: **Closed-Loop Concurrency** (holds $C$ requests constantly in flight) and **Open-Loop Poisson Arrivals** (injects stochastic bursts independently at rate $\lambda$, avoiding coordinated-omission bias).

### 4.1 Closed-Loop Concurrency Sweep (`C = 1 → 50`)

![TinyLlama-1.1B Concurrency Sweep Baseline vs 1-GPU HTTP Split](../results/concurrency_chart.png)
*Figure 3: Six-panel empirical comparison of co-located Baseline (blue circles) vs. 1-GPU HTTP Split (orange squares) on TinyLlama-1.1B across `C = 1, 10, 25, 50` concurrent clients.*

| Configuration | Conc ($C$) | Output tok/s/GPU | TTFT p50 / p95 (ms) | Queue p50 (ms) | Prefill Compute p50 (ms) | TPOT p50 (ms) | ITL p50 / p95 / p99 (ms) | KV Wait p95 (ms) | Dual-SLO Met | Goodput (req/s) | Prefill MFU | Decode MBU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Before)** | 1 | `57.1` | `25.9 / 31.6` | `0.8` | `23.6` | `17.3` | `17.1 / 18.3 / 24.9` | `0.0` | `100.0%` | `1.00` | `27.5%` | `40.4%` |
| **Split HTTP (After)** | 1 | `56.8` | `28.6 / 34.7` | `0.0` | `24.0` | `17.4` | `16.7 / 17.6 / 26.3` | `57.1` | `100.0%` | `1.00` | `26.9%` | `41.7%` |
| **Baseline (Before)** | 10 | `359.7` | `86.2 / 449.6` | `19.9` | `62.0` | `23.0` | `19.6 / 40.1 / 86.8` | `0.0` | `77.5%` | `4.61` | `20.1%` | `38.5%` |
| **Split HTTP (After)** | 10 | `315.0` | `62.5 / 727.8` | `0.0` | `57.2` | `25.1` | `19.9 / 38.4 / 70.4` | `367.0` | `77.5%` | `3.92` | `12.4%` | `32.2%` |
| **Baseline (Before)** | 25 | `611.2` | `369.1 / 997.4` | `20.3` | `343.0` | `32.1` | `21.1 / 87.4 / 374.5` | `0.0` | `46.0%` | `4.92` | `17.9%` | `40.4%` |
| **Split HTTP (After)** | 25 | `569.4` | **`243.6` / `1,365.8`** | `22.6` | `185.1` | `36.2` | `26.7 /` **`56.7`** `/ 130.9` | `320.8` | **`68.0%`** | **`6.81`** | `11.3%` | `27.9%` |
| **Baseline (Before)** | 50 | **`829.5`** | `477.1 / 1,973.8` | `31.4` | `424.9` | `48.0` | `23.3 / 132.3 /` **`745.5`** | `0.0` | `7.0%` | `0.98` | `17.3%` | `43.4%` |
| **Split HTTP (After)** | 50 | `729.6` | `455.1 / 3,271.7` | `80.4` | `324.6` | `55.3` | `47.8 /` **`89.1`** `/ 198.5` | `321.2` | `7.0%` | `0.87` | `10.2%` | `23.1%` |

#### Panel-by-Panel Engineering Breakdown of Figure 3
1. **Top-Left (`TTFT p95`): Median Drops While Tail Expands Under HTTP Split:** Notice the divergence between median and tail: at `C = 25`, Split improves median `TTFT p50` from `369.1 ms → 243.6 ms` (`-34.0%`) because the Prefill Worker batches prompts in smaller, faster bursts (`prefill_avg_batch = 1.9 vs. 5.6`, `prefill_compute_p50 = 185.1 vs. 343.0 ms`) and emits token #1 immediately without joining the decode loop. However, **tail `TTFT p95`** degrades (`997.4 → 1,365.8 ms` at `C = 25`, `1,973.8 → 3,271.7 ms` at `C = 50`) because background D2H/H2D HTTP serialization steals host CPU GIL/threads and PCIe/memory cycles on the shared L4 (`queue_p50` jumps `31.4 → 80.4 ms` at `C = 50`).
2. **Top-Middle (`ITL p95`): Smooth Token Streaming Without Prefill Freezes:** This panel captures the primary benefit of disaggregation. In Baseline, prefill batches periodically stall active decoders (`ITL p95 = 87.4 ms` and `p99 = 374.5 ms` at `C = 25`; `132.3 ms` and `745.5 ms` at `C = 50`). Removing prefill stalls inside the Decode Worker cuts `ITL p95` by **35.1% at `C = 25`** (`56.7 ms`, `p99 = 130.9 ms`) and **32.6% at `C = 50`** (`89.1 ms`, `p99 = 198.5 ms`).
3. **Top-Right (`Output tok/s per GPU`): Shared-Device Overhead Cost (~7–12%):** Baseline reaches `829.5 tok/s` at `C = 50`, whereas 1-GPU Split reaches `729.6 tok/s` (`-12.0%`). Running two independent PyTorch workers on one GPU lowers average effective decode batch (`decode_avg_batch = 32.8 vs. 42.5`) because requests sit idle in **320.8–367.0 ms of `KV Wait`** before Decode can batch them.
4. **Bottom-Left (`Dual-SLO Attainment`) & Goodput Crossover (`C = 25`):** At `C = 25`, Baseline fails the `TTFT <= 350 ms` check on the median (`369.1 ms`), dropping dual-SLO attainment to `46.0%`. Split passes the `350 ms` TTFT SLO for most requests (`243.6 ms` p50) while holding `TPOT p50 = 36.2 ms` under the `40 ms` SLO, lifting attainment to **68.0%** and delivering peak **Goodput = `6.81 req/s`** (**+38.4%** vs. Baseline `4.92 req/s`). Above `C = 25`, both single-GPU configurations violate the `40 ms` TPOT ceiling (`48.0–55.3 ms` at `C = 50`), dropping SLO attainment to `7.0%`.
5. **Bottom-Middle (`Prefill MFU`) & Bottom-Right (`Decode MBU`): Hardware Contention Visibility:** Co-located Baseline sustains **17.3–20.1% Prefill MFU** and rises smoothly in Decode MBU (`38.5% → 43.4%`) as batch size reaches `42.5`. In Split HTTP, both metrics fall cleanly (`Prefill MFU: 12.4% → 10.2%`, `Decode MBU: 32.2% → 23.1%`) because Prefill and Decode streams time-slice the same SM/GDDR6 engine and lose wall-time during host HTTP copies. Note that **padding waste** during mixed prefill (`prefill_pad_waste_pct = 32.4%–40.6%` in Baseline, `19.3%–38.8%` in Split) represents unmasked Tensor Core cycles wasted on `<PAD>` tokens in dense non-ragged batches.

---

### 4.2 Open-Loop Poisson Arrival Sweep (`1 → 16 Requests/Sec`)

Closed-loop benchmarks throttle new submissions when replies slow down, masking runaway queues. Open-loop Poisson testing fires requests at fixed mean rates $\lambda \in \{1, 2, 4, 8, 16\}\text{ req/s}$ regardless of server backlog.

![TinyLlama-1.1B Open-Loop Poisson Goodput and Latency Sweep](../results/goodput_chart.png)
*Figure 4: Open-loop Poisson arrival sweep (`1–16 req/s`) comparing Baseline (blue) vs. 1-GPU HTTP Split (orange) across latency tails, throughput, Goodput/SLO attainment, and hardware utilization.*

| Configuration | Rate ($\lambda$) | Output tok/s/GPU | TTFT p50 / p95 (ms) | Queue p50 (ms) | TPOT p50 (ms) | ITL p50 / p95 / p99 (ms) | KV Wait p95 (ms) | Dual-SLO Met | Goodput (req/s) | Decode MBU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Before)** | `1 req/s` | `68.0` | `36.0 / 48.8` | `10.2` | `19.8` | `19.1 / 20.9 / 51.2` | `0.0` | `100.0%` | `1.13` | `38.8%` |
| **Split HTTP (After)** | `1 req/s` | `70.6` | `36.4 / 66.5` | `0.0` | `20.1` | `19.1 / 27.9 / 45.0` | `27.9` | `100.0%` | `1.13` | `37.8%` |
| **Baseline (Before)** | `4 req/s` | `222.8` | `40.1 / 78.9` | `12.5` | `22.1` | `19.7 / 41.2 / 72.5` | `0.0` | `100.0%` | `3.93` | `37.3%` |
| **Split HTTP (After)** | `4 req/s` | `226.0` | `58.7 / 115.6` | `0.0` | `22.8` | `19.8 / 35.5 / 57.4` | `33.9` | `100.0%` | `3.92` | `34.1%` |
| **Baseline (Before)** | `8 req/s` | `446.6` | `40.2 / 88.4` | `11.5` | `26.0` | `20.4 / 54.3 / 107.7` | `0.0` | **`100.0%`** | **`7.34`** | `38.5%` |
| **Split HTTP (After)** | `8 req/s` | `435.1` | `65.3 / 249.7` | `0.1` | `27.5` | `22.3 /` **`46.3`** `/ 70.9` | `44.6` | **`99.6%`** | **`7.21`** | `31.7%` |
| **Baseline (Before)** | `16 req/s` | **`848.3`** | `85.6 / 713.3` | `21.9` | `55.4` | `28.4 / 179.8 / 296.1` | `0.0` | `4.7%` | `0.63` | `40.5%` |
| **Split HTTP (After)** | `16 req/s` | `758.5` | `1,685.4 /` **`2,419.3`** | **`744.1`** | `70.9` | `57.6 / 174.6 / 481.7` | **`502.3`** | `0.0%` | `0.00` | N/A |

#### Engineering Analysis of Figure 4 (Queuing Collapse at $\lambda = 16\text{ req/s}$)
* **Healthy Operating Regime (`1 → 8 req/s`):** Below saturation (`avg_batch <= 11.3`), both systems handle stochastic bursts seamlessly (`99.6–100%` SLO attainment; Goodput tracks arrival rate linearly up to **`7.34 vs. 7.21 req/s`**). Even under moderate bursts at `8 req/s`, Split again cuts `ITL p95` (**`54.3 → 46.3 ms`**, `-14.7%`, and `ITL p99` `107.7 → 70.9 ms`, `-34.2%`) while holding `KV wait p95` benign at `44.6 ms`.
* **Overload Tipping Point (`16 req/s`):** Once arrival rate exceeds sustainable SLO capacity (`decode_avg_batch` climbs toward `42.0` on Baseline), HTTP serialization pushes Split across the stability cliff: `kv_wait_p95` surges **11×** (`44.6 → 502.3 ms`), stalling CPU/GPU worker queues so severely that `queue_p50` erupts from `0.1 ms` to **`744.1 ms`** and `TTFT p95` hits **`2,419.3 ms`** (`3.4×` Baseline `713.3 ms`). Baseline stays above queue meltdown longer (`TTFT p50 = 85.6 ms`, `713.3 ms` p95), though both systems breach the `40 ms TPOT` threshold (`55.4–70.9 ms`), leaving negligible SLO compliance (`4.7%` vs. `0.0%`). **Architectural Conclusion:** Single-GPU HTTP disaggregation trades peak overload stability for sub-saturation tail decode smoothness; eliminating that `502.3 ms` stall requires physical node separation plus zero-copy GPU-Direct KV transport.

---

## 5. Model Parameter Scaling Study (`0.5B` vs. `1.1B` vs. `3B`)

To isolate how parameter memory pressure, KV payload per token, and compute density shift disaggregation behavior, `Qwen2.5-0.5B`, `TinyLlama-1.1B`, and `Qwen2.5-3B` were evaluated across identical mixed prompts (`~450` words mean, `128` output tokens) at `C = 1, 10, 25` (2× concurrency sweeps).

![Model Size Comparison on NVIDIA L4 across 0.5B, 1.1B, and 3B](../results/model_compare/model_size_comparison.png)
*Figure 5: Top row shows isolated Prefill MFU (A) and Decode MBU (B) physics across `0.5B`, `1.1B`, and `3B`. Bottom row compares end-to-end Mixed-Workload Output Throughput (C) and Tail TTFT p95 (D) at `C = 25` for Baseline vs. 1-GPU HTTP Split.*

| Model | KV Bytes / Tok | `C=1` Base vs Split tok/s | `C=10` Base vs Split tok/s | `C=25` Base tok/s (TTFT p95 / TPOT p50) | `C=25` Split tok/s (TTFT p95 / TPOT p50) | `C=25` KV Wait p95 | `C=25` Base vs Split SLO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `12.0 KiB` | `50.4 vs 51.7` | `421.0 vs 395.2` | **`943.8`** (`401.7 / 24.0 ms`) | `848.7` (`616.4 / 26.3 ms`) | `167.2 ms` | `66.0% vs 52.0%` |
| **TinyLlama-1.1B** | `22.0 KiB` | `57.4 vs 54.4` | `312.6 vs 257.6` | **`564.2`** (`1,008.8 / 29.5 ms`) | `478.3` (`1,679.9 / 36.8 ms`) | `312.4 ms` | `10.0% vs` **`32.0%`** |
| **Qwen2.5-3B** | `36.0 KiB` | `33.5 vs 32.6` | `244.8 vs 198.4` | **`446.6`** (`2,179.7 / 46.7 ms`) | `350.4` (`3,906.3 / 51.7 ms`) | **`806.2 ms`** | `0.0% vs 0.0%` |

### Cross-Panel Engineering Analysis of Figure 5
1. **Top Row (Panels A & B — Phase Physics Separation):** Notice in Panel A (`Prefill MFU`) how scaling parameters from `0.5B → 3B` systematically shifts the curve upward at every prompt length (`S = 512`: `15.2% → 29.7% → 35.6%`). Larger hidden dimensions generate denser GEMMs that amortize launch overhead early (`3B` hits `25.6%` MFU by `S = 256`, whereas `0.5B` sits at `7.5%`). Conversely, Panel B (`Decode MBU`) shows the exact divergence between **launch-bound (`0.5B`, flat 17–30% MBU)** and **bandwidth-bound (`3B`, 69.6% MBU at `B=1`)**. Notice how `3B` MBU slopes *downward* cleanly above `B = 16` (`65.1% → 43.8%` at `B = 128`) as attention over cached KV sequences competes with dense linear projections.
2. **Bottom-Left (Panel C — Mixed Throughput Scaling):** Moving from `0.5B → 3B` lowers Baseline `C = 25` throughput by **52.7%** (`943.8 → 446.6 tok/s`) because weight streaming grows `6.2×` (`1.0 → 6.2 GB`) on a fixed `300 GB/s` bus. Across every model, 1-GPU HTTP Split incurs a growing relative throughput tax: **`-10.1%` (`0.5B`)**, **`-15.2%` (`1.1B`)**, and **`-21.5%` (`3B`)**.
3. **Bottom-Right (Panel D — Why `KV Wait` Tracks KV Byte Geometry):** At `C = 25`, HTTP KV wait (`167.2 → 312.4 → 806.2 ms`) scales faster than raw `KiB/tok` (`12 → 22 → 36 KiB/tok`) because two effects multiply simultaneously on `3B`: **(a)** each prompt emits **3× larger tensor payloads** across PCIe/CPU HTTP serialization than `0.5B`, and **(b)** `6.2 GB` of resident `3B` weights duplicated across two independent worker processes leaves far tighter shared VRAM/cache headroom and heavier GDDR6 bus contention. That contention inflates `3B` Split `TTFT p95` from `2,179.7 ms → 3,906.3 ms` (**+79.2%**).
4. **Why `TinyLlama-1.1B` Uniquely Gains SLO Under Split (`10% → 32%`) Here:** At `C = 25`, `0.5B` runs fast enough that Baseline keeps `TTFT p50 = 285.1 ms < 350 ms` (`66%` SLO), while HTTP overhead pushes Split slightly past threshold (`349.7 ms` p50, `52%` SLO). On `3B`, even `C = 10` exceeds `350 ms` TTFT on L4 (`851.8 ms`). Right in the middle (`1.1B`), Baseline violates TTFT p50 (`464.4 ms`, `10%` SLO) because prompts block behind decode, whereas Split moves median TTFT closer (`393.8 ms`) and raises `1.1B` SLO compliance **3.2×** (`10% → 32%`, Goodput `0.96 → 2.53 req/s`).

---

## 6. Workload Token Geometry & Scheduler Budget Sensitivity

Production LLM traffic rarely matches uniform average lengths. We tested four structurally distinct input/output token shapes across `0.5B` and `3B` at `C = 1, 10, 25`, plus a controlled scheduler capacity sweep on `3B`.

![Token Shape and Scheduler Parameter Sensitivity on NVIDIA L4](../results/model_compare/token_and_params_comparison.png)
*Figure 6: Impact of prompt-vs-output token shapes (`Small`, `Mixed`, `Huge Prompt`, `Huge Output`) at `C = 25` across throughput (A), `3B` tail TTFT log-scale (B), and `3B` tail ITL (C). Panel D isolates `3B` scheduler cap tuning (`1024/8` vs. `8192/64`).*

### 6.1 Four Token Regimes: Small vs. Mixed vs. Huge Prompt vs. Huge Output (`C = 25`)

| Model | Workload Shape | Base tok/s | Split tok/s | Base TTFT p50 / p95 (ms) | Split TTFT p50 / p95 (ms) | Base TPOT p50 (ms) | Split TPOT p50 (ms) | Base ITL p95 / p99 (ms) | Split ITL p95 / p99 (ms) | KV Wait p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.5B** | Small (`~90 → 32`) | `953.9` | `791.7` | `98.7 / 107.6` | `121.4 / 201.6` | `24.2` | `27.3` | `24.8 / 44.9` | `30.3 / 168.7` | `94.7` |
| **0.5B** | Huge Prompt (`~2100 → 32`) | `396.8` | `284.2` | `681.0 / 1,278.1` | `293.8 / 2,068.5` | `42.9` | `65.4` | `26.7 / 798.2` | `158.8 / 318.2` | `271.0` |
| **0.5B** | Huge Output (`~90 → 384`) | **`1,059.6`** | **`1,023.7`** | `102.2 / 108.2` | `126.3 / 189.5` | `23.4` | `24.1` | `25.1 / 30.7` | **`24.7 / 30.5`** | `28.5` |
| **3.0B** | Small (`~90 → 32`) | `547.3` | `373.8` | `362.5 / 366.0` | `643.6 / 659.4` | `36.1` | `48.3` | `38.7 / 52.4` | `79.5 / 359.9` | `242.2` |
| **3.0B** | Huge Prompt (`~2100 → 32`) | **`88.5`** | **`56.7`** | `3,814.2 / 7,363.5` | `9,515.5 / 12,568.6` | `167.3` | `110.8` | `56.3 /` **`4,519.7`** | `370.9 / 901.2` | **`786.9`** |
| **3.0B** | Huge Output (`~90 → 384`) | **`672.9`** | **`623.3`** | `359.3 / 377.9` | `654.3 / 672.0` | `36.7` | `38.7` | `38.5 / 44.7` | **`39.6 / 50.0`** | `257.6` |

#### Deep Diagnostic Reading of Panels A, B, and C (Figure 6)
1. **Huge Prompt Regime (`~2,100 → 32`, Prefill:Decode ratio `~66:1`) Causes Extreme Pipeline Collapse:**
   * Notice in **Panel A** how `3B` throughput falls **6.2×** (`547.3 → 88.5 tok/s` co-located) and **6.6×** (`373.8 → 56.7 tok/s` split) between `Small` and `Huge Prompt` because `98.5%` of all tokens processed are prompt prefill tokens emitting zero counted output throughput while saturating `100%` of Tensor Core cycles (`~252 ms` per individual 2K prompt).
   * Look closely at **Before vs. After Tail Jitter (`ITL p99`)**: In `3B Huge Prompt` Baseline (Before), queuing 2,100-token prefills ahead of decoding users explodes **`ITL p99` to `4,519.7 ms` (4.5 seconds between tokens!)** and `0.5B Huge Prompt` `ITL p99` to `798.2 ms`. Split cuts `ITL p99` by **80%** (`4,519.7 → 901.2 ms` on `3B`; `798.2 → 318.2 ms` on `0.5B`) and even lowers `3B TPOT p50` from `167.3 → 110.8 ms` (`-33.8%`), proving that isolating long-prompt prefill prevents multi-second decode freezes. However, transferring a **`~76 MiB` KV cache per 2,100-token request** (`786.9 ms KV wait`) over single-GPU HTTP crashes Split `TTFT p95` to **`12,568.6 ms`** (Panel B). This is precisely the regime requiring **Chunked Prefill** (on 1 GPU) or **Hardware-Direct RDMA/NIXL** (on 2+ GPUs).
2. **Huge Output Regime (`~90 → 384`, Decode-Dominated `4.3:1`) Achieves Maximum Efficiency & Split Parity:**
   * When output lengths extend to `384` tokens, decode runs persistently at `batch ≈ 25` (`db = 25.0`), amortizing KV hand-off (`28.5 ms` KV wait on `0.5B`, `257.6 ms` on `3B`) over nearly 400 generated steps.
   * Consequently, **Panel A** shows peak measured throughput across the entire study (**`1,059.6 tok/s` Base / `1,023.7 tok/s` Split on `0.5B`**; **`672.9 tok/s` Base / `623.3 tok/s` Split on `3B`**), while **Panel C** shows Split nearly matching Baseline on `ITL p95` (`25.1 vs. 24.7 ms` on `0.5B`; `38.5 vs. 39.6 ms` on `3B`).

---

### 6.2 Scheduler Admission & Batching Parameter Sweep (`3B` Mixed Prompts, Panel D)

To quantify software configuration impact independent of model or hardware changes, `Qwen2.5-3B` co-located baseline was benchmarked under restrictive batching caps (`Small Caps`: `1024` max prefill tokens per batch, `8` max decode slots) versus unlocked batching caps (`Large Caps`: `8192` max prefill tokens, `64` max decode slots).

| Batching Profile (`Qwen2.5-3B`) | `C=1` tok/s (TTFT p95) | `C=10` tok/s (TTFT p95 / Queue p50) | `C=25` tok/s | `C=25` TTFT p50 / p95 (Queue p50) | `C=25` TPOT p50 / ITL p95 | `C=25` Decode Avg Batch | `C=25` Prefill Avg Batch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small Caps (`1024 / 8`)** | `33.4` (`82.8 ms`) | `180.1` (`4,962.8` / `311.3 ms`) | `191.9` | `9,871.1 / 14,538.2 ms` (`9,786.9 ms`) | `35.4 /` **`34.7 ms`** | `7.1` (Starved) | `1.1` |
| **Large Caps (`8192 / 64`)** | `32.8` (`82.9 ms`) | **`239.8`** (`905.3` / `73.7 ms`) | **`439.0` (`2.29×`)** | `1,247.1 /` **`2,241.2 ms` (`6.5× faster`)** (`76.8 ms`) | `47.7 / 40.6 ms` | **`25.0` (Full)** | **`8.3`** |

#### Why Panel D Shows the Steepest Knee in the Entire Benchmark Suite
* Under **Small Caps (`1024 / 8`)**, clamping concurrent decode slots to `8` forces `17` of the `25` active clients to stall behind admission locks (`queue_p50` erupts from `76.8 ms` to **`9,786.9 ms`** — nearly 10 seconds of pure software wait!). Worse, capping prefill batch tokens at `1,024` allows only `~1.1` prompts per prefill pass (`prefill_avg_batch = 1.1`), wasting batchable Tensor Core parallelism and flattening throughput at **`191.9 tok/s`** regardless of concurrency growth (`10 → 25` adds only `+11.8 tok/s`).
* Simply unlocking **Large Caps (`8192 / 64`)** matches batch depth cleanly to concurrency (`decode_avg_batch = 25.0`, `prefill_avg_batch = 8.3`), producing an immediate **2.29× throughput jump (`439.0 tok/s`)** and a **6.5× tail TTFT collapse (`14,538.2 → 2,241.2 ms`)**, while raising `ITL p95` by just **`+5.9 ms`** (`34.7 → 40.6 ms`). **Engineering Takeaway:** Before deploying multi-node complexity, tuning continuous-batching admission budgets yields multi-fold capacity gains for zero hardware cost—while setting `max_decode_batch` according to the Roofline step-latency knee (`B ≈ 32` for `3B` on L4) bounds `TPOT`.

---

## 7. Optimization Roadmap Mapped to Empirical Bottlenecks

Each optimization below targets a specific hardware or queueing bottleneck quantified directly in our NVIDIA L4 dataset, ranked by engineering ROI across both **NVIDIA CUDA/TensorRT-LLM/Dynamo** and **AMD ROCm/vLLM** deployment stacks:

| Priority & Technique | Bottleneck Quantified in Our L4 Data | Underlying Hardware / Systems Mechanism | Target Metric & Expected Engineering Gain | Hardware Scope |
| :--- | :--- | :--- | :--- | :---: |
| **1. CUDA Graphs / HIP Graphs + Static KV** | `0.5B` (`19.4 ms`) & `1.1B` (`16.6 ms`) decode locked on `~17–20 ms` CPU dispatch floor (`17–47% MBU`). | Captures an entire decoder step as a single static GPU command graph (`cudaGraphLaunch` / `hipGraphLaunch`), replacing thousands of eager Python kernel dispatches. | **2×–4× lower TPOT / ITL** on `<2B` models; saturates true L4 `300 GB/s` bus (~3–7 ms/step floor). | 1 GPU (CUDA & ROCm) |
| **2. Chunked Prefill (`Sarathi-Serve`)** | Co-located prefill stalls cause `ITL p99 = 745.5 ms` (`1.1B @ C=50`) and `4,519.7 ms` (`3B` huge prompt). | Slices long `2K–4K` prompts into bounded chunks (e.g., `512` tokens) fused with active decode steps under a fixed token budget per iteration ("stall-free batching"). | **70%–90% lower tail ITL** without adding a 2nd GPU or incurring HTTP/PCIe KV-copy latency. | 1+ GPUs (vLLM / TRT-LLM) |
| **3. RadixAttention Prefix Caching** | `3B` huge prompts collapse throughput to `88.5 tok/s` (`7.4 s TTFT p95`); redundant prefill compute dominates. | Maintains a paged Radix Tree mapping reusable prompt prefixes (system instructions, RAG templates, chat history) directly to live KV blocks via zero-copy pointers. | **80%–95% lower TTFT** & massive prefill FLOP reduction on repeated system/agent prefixes. | 1+ GPUs (SGLang / vLLM) |
| **4. FP8 Quantization (Weights + KV)** | `3B` saturates `69.6% MBU` (`208.8 GB/s`); `36 KiB/tok` KV creates `806.2 ms` HTTP wait & doubles TTFT p95. | Halves byte traffic from GDDR6/HBM and across interconnects using native Ada Lovelace (`242.5 TFLOP/s` FP8) or Instinct `MI300X` FP8 engines. | **~1.5×–2× higher decode tok/s**, **~2× faster KV hand-off**, and doubled effective VRAM KV capacity. | 1+ GPUs (L4 / Hopper / MI300X) |
| **5. Paged KV Blocks (`PagedAttention`)** | Mixed prompts suffer **32.4%–40.6% prefill pad waste**; contiguous tensor rebuilds stall decode batching. | Virtualizes KV cache into non-contiguous fixed token blocks (eliminating internal/external fragmentation and dynamic tensor reallocation copies). | Eliminates batch rebuild stalls & enables higher `max_decode_batch` density inside `24 GB` VRAM. | 1+ GPUs (vLLM / TRT-LLM) |
| **6. Shortest-Job-First Queue + Aging** | `90`-tok prompts wait behind `2,100`-tok prompts (`TTFT p95` escalates `366 ms → 7.4 s` on `3B`). | Schedules short prompts ahead of queued huge prompts while aging starved long requests upward so median responsiveness stays sub-SLO. | Sharp **p50 TTFT** reduction and higher small-request **Goodput** under mixed workloads. | 1+ GPUs (Scheduler) |
| **7. Speculative Decoding (`EAGLE-3 / MTP`)** | `3B` single-user streaming (`B = 1`) is bandwidth-capped at `29.7 ms/step` (`33.7 tok/s`). | Uses a tiny draft head/model (`<0.2B`) to hypothesize 4–5 future tokens verified in parallel by `3B` in one forward pass (trading surplus Tensor Core FLOPs for HBM bytes). | **2×–3× single-stream speedup** (`65–95 tok/s` per user at low concurrency `C = 1–4`). | 1+ GPUs (Low Concurrency) |
| **8. Hardware-Direct Multi-GPU Disaggregation** | 1-GPU HTTP KV transport adds **`321–806 ms` KV wait** and splits GDDR6/SM residency across two workers. | Dedicated Prefill & Decode GPU pools connected via NVLink, PCIe P2P (`NCCL`/`RCCL`), or GPUDirect RDMA / RoCEv2 (`NVIDIA NIXL`, `AMD Mooncake` via `dmabuf`), plus layer-wise pipelining & asymmetric `P:D` scaling. | Completely decouples Prefill FLOPs from Decode BW while reducing KV transfer to **<1–5 ms**, maximizing Dual-SLO Goodput at `3B–70B+` scale. | 2+ GPUs / Multi-Node |

---

## 8. Engineering Conclusions & Deployment Guidance

1. **Disaggregation Efficacy at Small-to-Medium Scale on Single Accelerator (`0.5B–3B`):** Architectural splitting with asynchronous Token #1 emission consistently resolves co-location head-of-line blocking—cutting high-concurrency `ITL p95` by **32.6%–35.1%** and raising `25`-user Goodput by **38.4%** on `TinyLlama-1.1B` (`4.92 → 6.81 req/s`). However, without dedicated GPUs and zero-copy DMA transport, host-staged HTTP KV transfer reintroduces **321–806 ms of tail latency** that penalizes models with larger KV footprints (`Qwen2.5-3B` at `36 KiB/tok`) and prompt-dominated traffic (`~2,100` tokens in).
2. **Immediate Single-GPU Production Blueprint (Highest Efficiency per Dollar / Watt):** When serving `0.5B–3B` models on standalone `24 GB` inference accelerators (such as `NVIDIA L4`), deploy **Continuous Batching with High Admission Budgets (`8192 / 64` or workload-matched decode SLO cap)** paired with **Chunked Prefill**, **CUDA/HIP Graphs** (essential below `2B`), **Paged KV Blocks**, **Radix Prefix Caching**, and **FP8 Quantization**. This combination removes the `17–20 ms` CPU floor and prevents prefill stalls locally without paying inter-process KV serialization taxes.
3. **When Physical Multi-GPU Disaggregation Becomes Mandatory:** Once traffic scales to `3B–70B+` models, `4K–32K+` context lengths, or strict simultaneous **Dual-SLO** guarantees under heterogeneous prompt mixes, co-located GPUs hit irreducible SM and memory-bandwidth ceilings (`88.5 tok/s` / `4.5 s` ITL spikes on `3B` huge prompts). At that tier, **dedicated Prefill and Decode GPU pools linked via hardware-direct zero-copy transports (`NVIDIA Dynamo + NIXL / GPUDirect RDMA` or `AMD ROCm + vLLM + Mooncake`) with tuned `P:D` node ratios** become essential to scale Goodput linearly without sacrificing either TTFT or streaming fluency.
