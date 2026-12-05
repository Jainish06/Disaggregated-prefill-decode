# 2-GPU Multi-Model, Token-Shape & Scheduler Budget Comparison (`2 × NVIDIA L4`)

Measured on **`2 × NVIDIA L4` (`24 GB GDDR6 ECC`, `121 TFLOP/s` BF16, `300 GB/s` memory bandwidth, PCIe Gen4 / `NODE` NUMA interconnect)** using `bfloat16` across three model sizes (**`Qwen2.5-0.5B`**, **`TinyLlama-1.1B`**, **`Qwen2.5-3B`**), three `Qwen2.5-3B` workload token shapes (**mixed**, **huge prompt**, **huge output**), and four 2-GPU scheduler admission budget profiles on `TinyLlama-1.1B`.

*(Control: `baseline_2gpu` = 2 independent colocated `baseline.py` replicas on GPU 0 and GPU 1 behind `baseline_lb.py`; Disaggregated: `split_nccl` = Prefill on GPU 0 + Layer-Wise Pipelined NCCL P2P + Decode on GPU 1. Every configuration uses `num_gpus = 2`.)*

---

## 1. Model-Size Comparison on 2 GPUs: `0.5B` vs `1.1B` vs `3B` (`bfloat16`)

![Model Scaling and Scheduler Budget Ablation on 2x NVIDIA L4](figures/2gpu_model_scaling_and_ablation.png)

### A. Single-GPU L4 Phase Physics (`profile_phases.py`, `GPU 0`)
| Model | Params | Weights (BF16) | KV / Token | Prefill `S=512` (ms / MFU) | Prefill `S=2048` (ms / MFU) | Decode `B=1` (ms / tok/s / MBU) | Decode `B=64` (ms / tok/s / MBU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.5B | ~1.0 GB | `12.0 KiB` | `19.86 ms` / `15.7%` | `46.74 ms` / `29.1%` | `19.10 ms` / `52.4` / `17.4%` | `20.15 ms` / `3,176.8` / `23.2%` |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1.1B | ~2.2 GB | `22.0 KiB` | `29.94 ms` / `28.0%` | *max_pos=2048* (`57.76 ms` @1024, `29.7%`) | `17.30 ms` / `57.8` / `40.1%` | `20.28 ms` / `3,156.5` / `46.4%` |
| `Qwen/Qwen2.5-3B-Instruct` | 3.0B | ~6.2 GB | `36.0 KiB` | `71.89 ms` / `33.1%` | `269.65 ms` / **`36.7%`** | `29.19 ms` / `34.3` / **`70.7%`** | `46.20 ms` / `1,385.2` / `53.4%` |

### B. 2-GPU Mixed-Prompt Workload (`~450` words mixed, `max_new_tokens=128`) at `C=10` and `C=25` (plus `C=50` for `0.5B` & `1.1B`)
| Model | Mode (2 GPUs) | `C=10` tok/s | `C=10` TTFT p95 | `C=10` ITL p95 | `C=25` tok/s | `C=25` TTFT p95 | `C=25` ITL p95 / p99 | `C=25` SLO | `C=25` KV wait p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.5B** | `baseline_2gpu` | `453.1` | `140.8 ms` | `22.6 ms` | **`1,068.7`** | `215.4 ms` | `22.9 / 26.5 ms` | **`100.0%`** | `0.0 ms` |
| **0.5B** | `split_nccl` | `409.0` | `240.1 ms` | `24.6 ms` | `962.3` | `425.3 ms` | `25.8 / 34.5 ms` | `89.0%` *(82.0% @ C=50 vs 60.0%)* | **`0.0 ms`** |
| **1.1B** | `baseline_2gpu` | `417.8` | `169.2 ms` | `21.4 ms` | **`852.6`** | `547.2 ms` | `25.8 / 126.8 ms` | `78.0%` | `0.0 ms` |
| **1.1B** | `split_nccl` | `371.8` | `476.3 ms` | `26.1 ms` | `803.4` | `1,058.5 ms` | `30.5 /` **`43.2 ms`** | `76.0%` | **`0.0 ms`** |
| **3.0B** | `baseline_2gpu` | `283.2` | `424.0 ms` | `33.8 ms` | **`568.3`** | `1,173.4 ms` | `35.6 / 39.5 ms` | `24.0%` | `0.0 ms` |
| **3.0B** | `split_nccl` | `237.9` | `946.0 ms` | `36.1 ms` | `471.4` | `2,277.3 ms` | `40.9 / 56.2 ms` | `2.0%` | **`0.0 ms`** |

**Key Scaling Insights:**
1. **Layer-Wise NCCL P2P Eliminates KV Wait Across All Sizes:** On the previous 1-GPU HTTP split, `C=25` `KV wait p95` exploded from `167.2 ms` (`0.5B`) → `312.4 ms` (`1.1B`) → `806.2 ms` (`3B`). On 2 GPUs with layer-wise NCCL P2P, **`KV wait p95` is `0.0 ms` for all three models**.
2. **Where `split_nccl` Wins on Dual-SLO at `C=50` (`0.5B`):** At `C=50` on `Qwen2.5-0.5B`, `split_nccl` achieves **`82.0%` Dual-SLO attainment (`5.62 req/s/GPU` goodput)** vs. `baseline_2gpu` **`60.0%` (`4.49 req/s/GPU`)** because Prefill GPU 0 is only `22.6%` busy and emits Token #1 in `163.2 ms` median (vs. `284.7 ms`).
3. **Why `baseline_2gpu` Leads on `3B` Mixed (`1:1` P:D):** At `3B` (`C=25`), `split_nccl` decode GPU 1 hits **`96.2%` busy** at `B ≈ 25` (`TPOT p50 = 40.2 ms`, right on the 40 ms SLO edge), while Prefill GPU 0 is only **`32.8%` busy**—yet `baseline_2gpu` splits decode across two GPUs (`B ≈ 12.5` each, `TPOT p50 = 35.2 ms`) and uses both GPUs for prefill (`TTFT p95 = 1,173.4 vs 2,277.3 ms`).

---

## 2. `Qwen2.5-3B` Workload Token Geometry (`2 × NVIDIA L4`, `C=25`)

![Qwen2.5-3B Workload Geometry and 1:1 Resource Imbalance](figures/2gpu_3b_workloads.png)

| Workload Shape | Mode (2 GPUs) | System tok/s | TTFT p50 / p95 (ms) | TPOT p50 (ms) | ITL p95 / p99 (ms) | KV Wait p95 | GPU 0 / GPU 1 Busy % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mixed** (`~450w → 128`) | `baseline_2gpu` | **`568.3`** | `1,020.7 / 1,173.4` | `35.2` | `35.6 / 39.5` | `0.0 ms` | Shared |
| **Mixed** (`~450w → 128`) | `split_nccl` | `471.4` | `1,181.9 / 2,277.3` | `40.2` | `40.9 / 56.2` | **`0.0 ms`** | `32.8% / 96.2%` |
| **Huge Prompt** (`1600w → 32`) | `baseline_2gpu` | **`150.1`** | `2,222.3 / 4,025.3` | `88.4` | `44.1 /` **`2,151.9`** | `0.0 ms` | Shared |
| **Huge Prompt** (`1600w → 32`) | `split_nccl` | `96.7` | `6,155.5 / 7,485.7` | **`40.2`** | `47.7 /` **`74.4`** | **`0.0 ms`** | `92.6% / 96.3%` |
| **Huge Output** (`64w → 384`) | `baseline_2gpu` | **`730.1`** | `196.6 / 217.5` | `33.4` | `35.1 / 36.0` | `0.0 ms` | Shared |
| **Huge Output** (`64w → 384`) | `split_nccl` | `659.8` | `375.1 / 388.8` | `36.9` | `38.2 / 41.2` | **`0.0 ms`** | **`2.6%` / `96.3%`** |

**Takeaways:**
1. **Huge Prompt (`1,600` words → `32` tokens) Proves Decode Isolation:** Colocated `baseline_2gpu` freezes active decodes behind `~270 ms` 2K prefills, exploding **`ITL p99` to `2,151.9 ms` (`2.15 s` stall!)** and `TPOT p50` to `88.4 ms`. `split_nccl` slashes **`ITL p99` by `28.9×` (`2,151.9 → 74.4 ms`)** and **`TPOT p50` by `2.2×` (`88.4 → 40.2 ms`)** with **`0.0 ms` KV wait**—even while sending `~75 MiB` KV tensors per request!
2. **Rigid `1:1` `P:D` Imbalance:** On `huge_output`, GPU 0 sits **`97.4%` idle** (`2.6%` busy) while GPU 1 is `96.3%` saturated; on `huge_prompt`, GPU 0 saturates at `92.6%` busy so `TTFT p95` doubles (`4,025 → 7,486 ms`). Asymmetric `P:D` pooling (`1P:2D` / `2P:1D`) is therefore mandatory on 3+ GPUs.

---

## 3. Scheduler Budget Ablation on 2-GPU `split_nccl` (`TinyLlama-1.1B`)

| Budget Profile (`max_prefill_tokens / max_batch_size`) | `C=10` SLO (Goodput/GPU) | `C=25` tok/s (TTFT p50 / p95) | `C=25` SLO (Goodput/GPU) | `C=50` tok/s (TTFT p50 / p95) | `C=50` ITL p95 / p99 | `C=50` SLO (Goodput/GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_2gpu` Control (`8192 / 64`)** | `100.0%` (`3.27`) | `852.6` (`172.5 / 547.2`) | `78.0%` (`5.71`) | `1,187.1` (`427.3 / 822.8`) | `29.9 / 299.8 ms` | `36.5%` (`3.70`) |
| **`split_nccl` (`2048 / 64`) — Tuned** | `92.5%` (`2.82`) | `816.8` (**`48.9`** `/ 844.4`) | **`82.0%` (`5.90`)** | **`1,289.7`** (**`332.2`** `/ 1,570.8`) | `36.0 /` **`51.6 ms`** | **`57.5%` (`6.36`)** |
| **`split_nccl` (`8192 / 64`) — Default** | `77.5%` (`2.29`) | `803.4` (`102.5 / 1,058.5`) | `76.0%` (`5.22`) | `1,050.8` (`561.3 / 2,076.4`) | `36.2 / 69.2 ms` | `32.0%` (`2.88`) |
| **`split_nccl` (`16384 / 64`)** | `77.5%` (`2.33`) | `816.3` (`127.9 / 1,052.6`) | `76.0%` (`5.47`) | `1,150.6` (`736.3 / 2,123.1`) | `33.5 / 72.0 ms` | `12.0%` (`1.19`) |
| **`split_nccl` (`8192 / 16`) — Starved Decode** | `77.5%` (`2.29`) | `610.3` (`64.5 / 1,058.2`) | `67.0%` (`3.52`) | `654.7` (`86.0 / 2,093.8`) | `31.0 / 2,636.7 ms` | `0.5%` (`0.03`) |

**Takeaway:** Tuning `--max-prefill-tokens 2048` on `split_nccl` breaks prefill bursts into smaller, faster steps (`pf50 = 114.5 ms` vs `429.9 ms` at `C=50`), feeding Decode GPU 1 smoothly (`decode_avg_batch = 34.0` vs `27.2`) and flipping `split_nccl` from behind `baseline_2gpu` to **`+71.9%` higher Goodput/GPU (`6.36 vs 3.70 req/s/GPU`)** and **`+8.6%` higher throughput (`1,289.7 vs 1,187.1 tok/s`)** with **5.8× lower `ITL p99` (`51.6 vs 299.8 ms`)**!
