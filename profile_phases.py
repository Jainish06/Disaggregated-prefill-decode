"""Characterise the two 'physics' of inference on ONE GPU (run this first; it motivates everything else).

  prefill sweep: batch=1, prompt length S in [64..4096]  -> latency, achieved TFLOP/s, MFU
  decode sweep : context=512, batch B in [1..128]       -> step time, achieved GB/s, MBU, MFU

Expected shape: prefill MFU rises with S and plateaus (compute-bound); decode step time is ~flat
in B while B is small (memory-bound: every step streams all weights), so MFU grows ~linearly with B
and MBU stays the meaningful utilisation metric.

    CUDA_VISIBLE_DEVICES=0 python profile_phases.py --dtype bfloat16 --out results/phases.json
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import torch

from config import SETTINGS
from kv_utils import (
    DecodeBatch, hardware_peaks, load_model_and_tokenizer, model_spec, resolve_device, run_batched_prefill, sync_device,
)


def timed(fn, iters: int, device) -> float:
    fn()
    sync_device(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync_device(device)
    return (time.perf_counter() - t0) / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=SETTINGS.model_name)
    ap.add_argument("--dtype", default=SETTINGS.dtype)
    ap.add_argument("--device", default=None)
    ap.add_argument("--prompt-lens", default="64,128,256,512,1024,2048,4096")
    ap.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--decode-ctx", type=int, default=512)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default="results/phases.json")
    a = ap.parse_args()

    device = resolve_device(a.device)
    model, tok = load_model_and_tokenizer(a.model, a.dtype, device)
    spec = model_spec(model)
    peak_f, peak_bw, gpu = hardware_peaks(device)
    max_pos = getattr(model.config, "max_position_embeddings", 4096)
    vocab_hi = min(spec.vocab, 30000)
    print(f"{gpu}: peak {peak_f and peak_f/1e12} TFLOP/s, {peak_bw and peak_bw/1e9} GB/s; "
          f"ridge = {peak_f/peak_bw:.0f} FLOP/byte" if peak_f and peak_bw else gpu)

    prefill = []
    for s in [int(x) for x in a.prompt_lens.split(",") if int(x) < max_pos]:
        ids = torch.randint(3, vocab_hi, (s,)).tolist()
        dt = timed(lambda: run_batched_prefill(model, spec, [ids], [0.0], tok.pad_token_id, device), a.iters, device)
        tf = spec.prefill_flops(s) / dt / 1e12
        prefill.append({"prompt_len": s, "latency_ms": dt * 1e3, "tflops": tf,
                        "mfu_pct": 100 * tf * 1e12 / peak_f if peak_f else None,
                        "arith_intensity": spec.prefill_flops(s) / (spec.weight_bytes_per_step + s * spec.kv_bytes_per_token)})
        print(f"prefill S={s:5d}: {dt*1e3:8.2f} ms  {tf:7.2f} TFLOP/s  MFU={prefill[-1]['mfu_pct']}")

    decode = []
    ctx_ids = torch.randint(3, vocab_hi, (a.decode_ctx,)).tolist()
    res = run_batched_prefill(model, spec, [ctx_ids], [0.0], tok.pad_token_id, device)
    for b in [int(x) for x in a.batch_sizes.split(",")]:
        batch = DecodeBatch(model, spec, device)
        batch.add([{"kv_pairs": res.request_kv(0), "seq_len": res.lens[0], "cur_token": 5, "temperature": 0.0}
                   for _ in range(b)])
        steps = []

        def one():
            _, busy, flops, nbytes = batch.step()
            steps.append((busy, flops, nbytes))
        try:
            dt = timed(one, a.iters, device)
        except torch.cuda.OutOfMemoryError:
            print(f"decode B={b}: OOM, stopping")
            break
        _, flops, nbytes = steps[-1]
        gbs, tf = nbytes / dt / 1e9, flops / dt / 1e12
        decode.append({"batch": b, "step_ms": dt * 1e3, "tok_per_s": b / dt, "gbs": gbs, "tflops": tf,
                       "mbu_pct": 100 * gbs * 1e9 / peak_bw if peak_bw else None,
                       "mfu_pct": 100 * tf * 1e12 / peak_f if peak_f else None,
                       "arith_intensity": flops / nbytes})
        print(f"decode  B={b:4d}: {dt*1e3:8.2f} ms/step  {b/dt:9.1f} tok/s  {gbs:7.1f} GB/s  MBU={decode[-1]['mbu_pct']}")
        del batch

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"gpu": gpu, "model": a.model, "peak_tflops": peak_f and peak_f / 1e12,
               "peak_gbs": peak_bw and peak_bw / 1e9, "prefill": prefill, "decode": decode}, open(a.out, "w"), indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    blue, orange, ink2 = "#257de0", "#f47230", "#666666"
    ax = axes[0]
    ax.plot([p["prompt_len"] for p in prefill], [p["mfu_pct"] or p["tflops"] for p in prefill], color=blue, marker="o", lw=2)
    ax.set(xscale="log", xlabel="Prompt length (tokens)", ylabel="MFU %" if peak_f else "TFLOP/s",
           title="Prefill: compute-bound, MFU rises with S")
    ax = axes[1]
    ax.plot([d["batch"] for d in decode], [d["step_ms"] for d in decode], color=orange, marker="s", lw=2)
    ax.set(xscale="log", xlabel="Decode batch size", ylabel="ms / step", title="Decode: step time ~flat in B (memory-bound)")
    ax.set_ylim(bottom=0)
    ax = axes[2]
    ax.plot([d["batch"] for d in decode], [d["mbu_pct"] or d["gbs"] for d in decode], color=orange, marker="s", lw=2,
            label="Decode MBU %" if peak_bw else "Decode GB/s")
    ax.set(xscale="log", xlabel="Decode batch size", ylabel="MBU %" if peak_bw else "GB/s", title="Decode HBM bandwidth utilisation")
    ax.set_ylim(bottom=0)
    for ax in axes:
        ax.grid(True, color="#e6e6e6")
        ax.title.set_fontsize(10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"{a.model} on {gpu}", color=ink2, fontsize=9)
    fig.tight_layout()
    png = os.path.splitext(a.out)[0] + ".png"
    fig.savefig(png, dpi=160)
    print(f"-> {a.out}, {png}")


if __name__ == "__main__":
    main()
