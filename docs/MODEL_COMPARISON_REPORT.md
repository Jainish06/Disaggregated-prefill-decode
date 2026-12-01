# Multi-Model, Token-Shape & Parameter Comparison (NVIDIA L4)

Measured on **NVIDIA L4 (24 GB VRAM, 121 TFLOP/s BF16, 300 GB/s HBM)** across three model sizes (**0.5B, 1.1B, 3B**), four prompt/output token shapes (**small, mixed, huge prompt, huge output**), and two batching parameter profiles (**small vs. large caps**).

*(Note: All split runs here share GPU 0 over HTTP KV copy because this host has 1 GPU; 2-GPU NCCL results require 2 physical GPUs.)*

---

## 1. Model-Size Comparison: `0.5B` vs `1.1B` vs `3B` (`bfloat16`)

![Model Size Comparison on NVIDIA L4](../results/model_compare/model_size_comparison.png)

### A. Single-GPU Physics Comparison
| Model | Params | Weights (BF16) | KV / Token | Prefill `S=512` (ms / MFU) | Prefill `S=2048` (ms / MFU) | Decode `B=1` (ms / tok/s / MBU) | Decode `B=64` (ms / tok/s / MBU) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.5B | ~1.0 GB | ~12 KB | `20.6 ms` / `15.2%` | `44.2 ms` / `30.8%` | `19.4 ms` / `51.5` / `17.1%` | `20.4 ms` / `3,140` / `22.9%` |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1.1B | ~2.2 GB | ~22 KB | `28.3 ms` / `29.7%` | *max_pos=2048* (`55.6 ms` @1024) | `16.6 ms` / `60.2` / `41.7%` | `20.0 ms` / `3,204` / `47.1%` |
| `Qwen/Qwen2.5-3B-Instruct` | 3.0B | ~6.2 GB | ~36 KB | `66.9 ms` / `35.6%` | `252.4 ms` / **`39.2%`** | `29.7 ms` / `33.7` / **`69.6%`** | `45.3 ms` / `1,413` / `54.5%` |

### B. Mixed-Prompt Workload (`450 words` mixed, `max_new_tokens=128`) at `C=10` and `C=25`
| Model | Mode | `C=10` tok/s | `C=10` TTFT p95 | `C=10` ITL p95 | `C=25` tok/s | `C=25` TTFT p95 | `C=25` ITL p95 | `C=25` KV wait p95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.5B** | Baseline | `421.0` | `221.6 ms` | `22.9 ms` | `943.8` | `401.7 ms` | `24.2 ms` | `0.0 ms` |
| **0.5B** | Split HTTP (1 GPU) | `395.2` | `306.8 ms` | `23.1 ms` | `848.7` | `616.4 ms` | `28.3 ms` | `167.2 ms` |
| **1.1B** | Baseline | `312.6` | `423.9 ms` | `21.7 ms` | `564.2` | `1,008.8 ms` | `25.6 ms` | `0.0 ms` |
| **1.1B** | Split HTTP (1 GPU) | `257.6` | `737.2 ms` | `40.9 ms` | `478.3` | `1,679.9 ms` | `60.9 ms` | `312.4 ms` |
| **3.0B** | Baseline | `244.8` | `872.2 ms` | `34.7 ms` | `446.6` | `2,179.7 ms` | `40.3 ms` | `0.0 ms` |
| **3.0B** | Split HTTP (1 GPU) | `198.4` | `1,612.8 ms` | `45.6 ms` | `350.4` | `3,906.3 ms` | `84.8 ms` | `806.2 ms` |

**Takeaway:** Moving from `0.5B` → `3B` shifts the L4 from **launch-bound** (`17%` decode MBU on `0.5B`) to **bandwidth/compute-bound** (`69.6%` decode MBU and `39.2%` prefill MFU on `3B`). At `S=4096`, `3B` prefill takes **`550.9 ms`** (vs. `101.6 ms` on `0.5B`)—showing why larger models create massive prefill interference and benefit most from true 2-GPU disaggregation.

---

## 2. Token-Shape & Batching-Parameter Comparison

![Token Shapes and Batching Parameters on NVIDIA L4](../results/model_compare/token_and_params_comparison.png)

### A. Small vs. Huge Token Shapes (`C=25`, Baseline vs Split HTTP on 1 GPU)
| Model | Token Shape | Base tok/s | Split tok/s | Base TTFT p95 | Split TTFT p95 | Base ITL p95 | Split ITL p95 | Split KV wait p95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.5B** | Small (`~90 → 32`) | `953.9` | `791.7` | `107.6 ms` | `201.6 ms` | `24.8 ms` | `30.3 ms` | `94.7 ms` |
| **0.5B** | Huge Prompt (`~2100 → 32`) | `396.8` | `284.2` | `1,278.1 ms` | `2,068.5 ms` | `26.7 ms` | `158.8 ms` | `271.0 ms` |
| **0.5B** | Huge Output (`~90 → 384`) | `1,059.6` | `1,023.7` | `108.2 ms` | `189.5 ms` | `25.1 ms` | `24.7 ms` | `28.5 ms` |
| **3.0B** | Small (`~90 → 32`) | `547.3` | `373.8` | `366.0 ms` | `659.4 ms` | `38.7 ms` | `79.5 ms` | `242.2 ms` |
| **3.0B** | Huge Prompt (`~2100 → 32`) | `88.5` | `56.7` | `7,363.5 ms` | `12,568.6 ms` | `56.3 ms` | `370.9 ms` | `786.9 ms` |
| **3.0B** | Huge Output (`~90 → 384`) | `672.9` | `623.3` | `377.9 ms` | `672.0 ms` | `38.5 ms` | `39.6 ms` | `257.6 ms` |

### B. Batching Parameter Sweep on `Qwen2.5-3B-Instruct` (Mixed Workload)
| Parameter Profile | `C=10` tok/s | `C=10` TTFT p95 | `C=25` tok/s | `C=25` TTFT p95 | `C=25` ITL p95 | `C=25` Prefill MFU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Small Caps** (`max_prefill_tokens=1024`, `max_batch=8`) | `180.1` | `4,962.8 ms` | `191.9` | **`14,538.2 ms`** | `34.7 ms` | `28.1%` |
| **Large Caps** (`max_prefill_tokens=8192`, `max_batch=64`) | `239.8` | `905.3 ms` | **`439.0`** (`2.29×`) | **`2,241.2 ms`** (`6.5×` faster) | `40.6 ms` | `18.7%` |

**Takeaways:**
1. **Huge Prompt vs Huge Output:** On `3B`, `huge_prompt` (`~2100 → 32`) slashes throughput to **`88.5 tok/s`** and drives `KV wait p95` to **`786.9 ms`** over HTTP—proving that long-context disaggregation requires **2 GPUs + NCCL P2P** rather than CPU/HTTP serialization. Conversely, `huge_output` (`~90 → 384`) achieves peak decode efficiency (**`672.9 tok/s` on 3B**, **`1,059.6 tok/s` on 0.5B**) with almost identical ITL (`38.5 vs 39.6 ms`).
2. **Batching Parameters Matter:** Restricting `max_batch_size` to `8` and `max_prefill_tokens` to `1024` causes **14.5 s TTFT p95** queueing at `C=25` (`191.9 tok/s`), whereas `8192 / 64` cuts `TTFT p95` **6.5×** and boosts throughput **2.29×**.
