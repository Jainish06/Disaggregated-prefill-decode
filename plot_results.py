"""Benchmark table (markdown) + 6-panel chart comparing configs across load levels."""

import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
from tabulate import tabulate

# Fixed categorical order (never cycled); markers give a non-colour second encoding.
SERIES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D"), ("#6a4ce2", "v")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

PANELS = [
    ("ttft_p95_ms", "TTFT p95 (ms)", "lower is better"),
    ("itl_p95_ms", "Inter-token latency p95 (ms)", "lower is better"),
    ("tok_per_s_per_gpu", "Output tokens/s per GPU", "higher is better"),
    ("slo_attainment_pct", "Dual-SLO attainment (%)", "higher is better"),
    ("prefill_mfu_pct", "Prefill MFU (% of peak, busy time)", "higher is better"),
    ("decode_mbu_pct", "Decode MBU (% of peak HBM BW)", "higher is better"),
]


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", default="results/*_concurrency.json")
    ap.add_argument("--chart-out", default="results/benchmark_chart.png")
    ap.add_argument("--table-out", default="results/benchmark_table.md")
    a = ap.parse_args()

    runs = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(a.input_glob))]
    if not runs:
        raise SystemExit(f"no files match {a.input_glob}")
    x_label = "Concurrent requests" if runs[0]["mode"] == "concurrency" else "Arrival rate (req/s)"

    rows = []
    for run in runs:
        for r in run["rows"]:
            rows.append([run["label"], run.get("num_gpus", 1), fmt(r["load_value"], 0), fmt(r["ttft_p50_ms"]),
                         fmt(r["ttft_p95_ms"]), fmt(r["tpot_p50_ms"]), fmt(r["itl_p95_ms"]), fmt(r["system_tok_per_s"]),
                         fmt(r["tok_per_s_per_gpu"]), f"{r['slo_attainment_pct']:.0f}%", fmt(r["goodput_rps_per_gpu"], 2),
                         fmt(r.get("prefill_mfu_pct")), fmt(r.get("decode_mbu_pct")), fmt(r.get("prefill_avg_batch")),
                         fmt(r.get("decode_avg_batch")), fmt(r.get("kv_wait_p95_ms"))])
    headers = ["Config", "GPUs", "Load", "TTFT p50", "TTFT p95", "TPOT p50", "ITL p95", "tok/s", "tok/s/GPU", "SLO",
               "Goodput/GPU", "Prefill MFU%", "Decode MBU%", "Prefill B", "Decode B", "KV wait p95"]
    md = tabulate(rows, headers=headers, tablefmt="github")
    os.makedirs(os.path.dirname(a.table_out) or ".", exist_ok=True)
    with open(a.table_out, "w", encoding="utf-8") as f:
        f.write("# Benchmark results\n\nLatencies in ms. MFU/MBU are over each worker's busy time; "
                "baseline numbers are the shared GPU's prefill / decode phases.\n\n" + md + "\n")
    print(md)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (key, title, hint) in zip(axes.flat, PANELS):
        drew = False
        for i, run in enumerate(runs):
            pts = [(r["load_value"], r.get(key)) for r in run["rows"] if r.get(key) is not None]
            if not pts:
                continue
            color, marker = SERIES[i % len(SERIES)]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, marker=marker, markersize=6, linewidth=2, label=run["label"])
            drew = True
        if key == "slo_attainment_pct":
            ax.axhline(90, color=TEXT2, linestyle=":", linewidth=1)
            ax.text(ax.get_xlim()[0], 91, " 90% target", color=TEXT2, fontsize=8, va="bottom")
            ax.set_ylim(0, 105)
        if not drew:
            ax.text(0.5, 0.5, "no data: run benchmark with --stats-urls\n(on unknown GPUs/CPU set PEAK_TFLOPS / PEAK_MEM_BW_GBS)",
                    ha="center", va="center", color=TEXT2, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(f"{title}\n", loc="left", fontsize=10, fontweight="bold")
        ax.text(0, 1.02, hint, transform=ax.transAxes, color=TEXT2, fontsize=8)
        ax.set_xlabel(x_label)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if drew:
            ax.set_ylim(bottom=0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.chart_out, dpi=160)
    print(f"\nchart -> {a.chart_out}\ntable -> {a.table_out}")


if __name__ == "__main__":
    main()
