"""Build docs/RESEARCH_REPORT.pdf with LaTeX-rendered equations, figures, verbatim code, and TBD tables."""

import os
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DOCS = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(DOCS, "figures")
OUT_PDF = os.path.join(DOCS, "RESEARCH_REPORT.pdf")

BLUE = colors.HexColor("#1d4ed8")
DARK = colors.HexColor("#111827")
MUTED = colors.HexColor("#4b5563")
LIGHT_BG = colors.HexColor("#f8fafc")
CODE_BG = colors.HexColor("#f3f4f6")
TBD_BG = colors.HexColor("#fefce8")
CALLOUT_BG = colors.HexColor("#eff6ff")
BORDER = colors.HexColor("#cbd5e1")
HEADER_BG = colors.HexColor("#1e293b")

PAGE_W, PAGE_H = letter
MARGIN = 0.62 * inch
USABLE_W = PAGE_W - 2 * MARGIN


def make_styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "RTitle", parent=ss["Title"], fontName="Times-Bold",
            fontSize=16.5, leading=20.5, textColor=DARK, spaceAfter=6, alignment=1,
        ),
        "meta": ParagraphStyle(
            "RMeta", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.2, leading=13, textColor=MUTED, alignment=1, spaceAfter=10,
        ),
        "abs_hdr": ParagraphStyle(
            "AbsHdr", parent=ss["Normal"], fontName="Times-Bold",
            fontSize=10.5, leading=14, textColor=DARK, alignment=1, spaceAfter=3,
        ),
        "abs": ParagraphStyle(
            "Abs", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.0, leading=12.6, textColor=DARK, leftIndent=18, rightIndent=18, spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "RH1", parent=ss["Heading1"], fontName="Times-Bold",
            fontSize=12.5, leading=16, textColor=BLUE, spaceBefore=12, spaceAfter=5, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "RH2", parent=ss["Heading2"], fontName="Times-Bold",
            fontSize=10.8, leading=14, textColor=DARK, spaceBefore=8, spaceAfter=3, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "RBody", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.5, leading=13.2, textColor=DARK, spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "RBullet", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.4, leading=13.0, textColor=DARK, leftIndent=14, firstLineIndent=-9, spaceAfter=3.5,
        ),
        "caption": ParagraphStyle(
            "RCap", parent=ss["Normal"], fontName="Times-Italic",
            fontSize=8.4, leading=11.2, textColor=MUTED, alignment=1, spaceBefore=3, spaceAfter=8,
        ),
        "th": ParagraphStyle(
            "RTH", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=7.8, leading=10.0, textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "RTD", parent=ss["Normal"], fontName="Helvetica",
            fontSize=7.7, leading=10.2, textColor=DARK,
        ),
        "code": ParagraphStyle(
            "RCode", parent=ss["Normal"], fontName="Courier",
            fontSize=7.3, leading=9.6, textColor=DARK,
        ),
        "eq_num": ParagraphStyle(
            "REqNum", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.5, leading=12, textColor=DARK, alignment=2,
        ),
        "ref": ParagraphStyle(
            "RRef", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=8.5, leading=11.5, textColor=DARK, leftIndent=18, firstLineIndent=-18, spaceAfter=3,
        ),
    }


def scaled_img(path: str, max_w: float, max_h: float = 3.5 * inch) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(path, width=iw * ratio, height=ih * ratio)


def eq_block(eq_name: str, num: int, st) -> Table:
    img = scaled_img(os.path.join(FIGS, f"{eq_name}.png"), USABLE_W - 0.75 * inch, max_h=0.58 * inch)
    t = Table([[img, Paragraph(f"({num})", st["eq_num"])]], colWidths=[USABLE_W - 0.55 * inch, 0.55 * inch])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def code_box(snippet: str, st) -> Table:
    p = Preformatted(snippet, st["code"])
    t = Table([[p]], colWidths=[USABLE_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, BLUE),
        ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def tbl(headers: list[str], rows: list[list[str]], widths: list[float], st, bg=colors.white) -> Table:
    data = [[Paragraph(h, st["th"]) for h in headers]] + [[Paragraph(str(c), st["td"]) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [bg, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, PAGE_H - 0.38 * inch, "Disaggregated Prefill and Decode for LLM Inference (TinyLlama-1.1B / L40S)")
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.38 * inch, "Technical Report")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.45)
    canvas.line(MARGIN, PAGE_H - 0.44 * inch, PAGE_W - MARGIN, PAGE_H - 0.44 * inch)
    canvas.line(MARGIN, 0.44 * inch, PAGE_W - MARGIN, 0.44 * inch)
    canvas.drawString(MARGIN, 0.30 * inch, "Source: docs/RESEARCH_REPORT.md | Status: CPU Correctness Verified, GPU Benchmarks TBD")
    canvas.drawRightString(PAGE_W - MARGIN, 0.30 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build():
    st = make_styles()
    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=letter,
        leftMargin=MARGIN, rightMargin=MARGIN, topMargin=0.56 * inch, bottomMargin=0.56 * inch,
        title="Disaggregated Prefill and Decode for LLM Inference",
    )
    s = []

    # Title & Abstract
    s.append(Paragraph("Disaggregated Prefill and Decode for LLM Inference: Design, Implementation, and Evaluation Plan on 2-GPU PCIe Systems", st["title"]))
    s.append(Paragraph(
        "<b>Repository:</b> disaggregated-prefill-decode &nbsp;|&nbsp; <b>Model:</b> TinyLlama-1.1B-Chat-v1.0 (BF16) &nbsp;|&nbsp; "
        "<b>Hardware:</b> AWS g6e.xlarge (dev) &amp; g6e.12xlarge / 2× g6e.xlarge (planned L40S benchmarks)",
        st["meta"],
    ))
    s.append(Paragraph("Abstract", st["abs_hdr"]))
    s.append(Paragraph(
        "Large Language Model (LLM) inference comprises two phases with opposing hardware bottlenecks: prompt <b>prefill</b> is "
        "compute-bound, whereas autoregressive token <b>decode</b> is memory-bandwidth-bound. Colocating both phases on a single GPU "
        "causes prefill batches to stall ongoing decode iterations—spiking tail inter-token latency (ITL)—while forcing shared batching "
        "policies. We present a modular 2-GPU disaggregated serving prototype in Python and PyTorch targeting TinyLlama-1.1B (bfloat16). "
        "Both the split pipeline (<i>prefill_worker.py</i>, <i>decode_worker.py</i>, <i>router.py</i>) and colocated controls "
        "(<i>baseline.py</i>, <i>baseline_lb.py</i>) execute identical token-budget batched prefill and persistent continuous decode "
        "batching (<i>DecodeBatch</i>), with side-stream asynchronous Key–Value (KV) hand-off (HTTP pinned DMA, bulk NCCL P2P, and "
        "layer-wise pipelined NCCL P2P) and Model FLOPs / Memory Bandwidth Utilization (MFU/MBU) telemetry. We verify bit-identical greedy "
        "token equivalence up to 50 concurrent requests on CPU across all four transfer modes, derive an analytical NVIDIA L40S roofline, "
        "and define a reproducible <i>TBD</i> benchmark protocol against a fair 2-replica control.",
        st["abs"],
    ))

    # 2. Introduction
    s.append(Paragraph("1. Introduction", st["h1"]))
    s.append(Paragraph(
        "Interactive LLM serving must simultaneously satisfy tight <b>Time to First Token (TTFT)</b> targets after prompt submission and "
        "smooth <b>Time Per Output Token (TPOT)</b> / <b>Inter-Token Latency (ITL)</b> during streaming. Colocating prefill and decode on "
        "shared GPUs creates severe <b>prefill–decode interference</b>: a single compute-heavy prefill batch freezes every active decode "
        "request for its duration, spiking tail ITL and violating Dual Service-Level Objectives (SLOs) [1, 3].",
        st["body"],
    ))
    s.append(Paragraph(
        "<b>Hypothesis &amp; Scope.</b> Physically isolating prefill (GPU 0) from decode (GPU 1) with asynchronous side-stream KV "
        "hand-off eliminates cross-phase stalls and raises <b>Dual-SLO Goodput per GPU</b> under mixed workloads. Conversely, on a 1.1B "
        "model in eager PyTorch, host kernel-launch tax and fixed 1:1 Prefill-to-Decode (P:D) partitioning may reduce raw per-GPU throughput "
        "versus two colocated replicas. Our contributions are: (1) a same-engine fair comparison testbed, (2) three async KV transports "
        "(HTTP, bulk NCCL, layer-wise NCCL), (3) MFU/MBU/Goodput instrumentation, and (4) verified 50-request CPU parity plus a "
        "reproducible L40S evaluation plan (with no fabricated GPU numbers).",
        st["body"],
    ))

    # 3. Background
    s.append(Paragraph("2. Background and Roofline Physics", st["h1"]))
    s.append(Paragraph(
        "Decoder-only Transformers compute prompt <b>prefill</b> in one parallel pass over <i>S</i> tokens (producing Key/Value tensors and "
        "token 1 via <i>logits_to_keep=1</i>), then run <b>decode</b> iteratively one token per step per request. Under <b>Grouped-Query "
        "Attention (GQA)</b> [10], <i>H_q</i> query heads share <i>H_kv &lt;&lt; H_q</i> Key/Value heads across <i>L</i> layers with head "
        "dimension <i>d_head</i> and element size <i>b</i> bytes:",
        st["body"],
    ))
    s.append(eq_block("eq_01", 1, st))
    s.append(Paragraph(
        "Counting useful (non-padding) operations as implemented in <i>ModelSpec</i> (<i>kv_utils.py</i>), prefill FLOPs for prompt length "
        "<i>S</i> (with <i>N_body</i> non-embedding/head parameters, vocabulary <i>V</i>, hidden width <i>d</i>) and per-token decode FLOPs at context <i>C</i> are:",
        st["body"],
    ))
    s.append(eq_block("eq_02", 2, st))
    s.append(eq_block("eq_03", 3, st))
    s.append(Paragraph(
        "Each forward pass streams weights <i>W_step</i> plus KV tensors from GPU memory. <b>Arithmetic Intensity (AI)</b> and the hardware "
        "<b>Roofline Model</b> [11] (peak compute <i>F_peak</i>, memory bandwidth <i>BW_peak</i>, ridge point <i>I_ridge</i>) are:",
        st["body"],
    ))
    s.append(eq_block("eq_04", 4, st))
    s.append(eq_block("eq_05", 5, st))
    s.append(Paragraph(
        "On the <b>NVIDIA L40S</b> (48 GB GDDR6 ECC, <i>F_peak = 362 TFLOP/s</i> dense BF16, <i>BW_peak = 864 GB/s</i>) [12], "
        "<i>I_ridge ≈ 419 FLOP/byte</i>. As shown analytically in Figure 3, TinyLlama-1.1B decode batches (<i>B = 1..64</i>, AI = 1.04–49.0) "
        "remain strictly memory-bandwidth-bound, whereas prefill prompts with <i>S &gt;= 512</i> (AI = 488.3) cross into the compute ceiling.",
        st["body"],
    ))
    s.append(KeepTogether([
        scaled_img(os.path.join(FIGS, "fig3_roofline.png"), USABLE_W, max_h=2.55 * inch),
        Paragraph("Figure 3: Analytical Roofline Estimate for TinyLlama-1.1B (BF16) on NVIDIA L40S (362 TFLOP/s dense BF16, 864 GB/s) [12].", st["caption"]),
    ]))

    # 4. Related Work
    s.append(Paragraph("3. Related Work", st["h1"]))
    s.append(tbl(
        ["System / Paper", "Core Mechanism", "Relevance to This Prototype"],
        [
            ["<b>DistServe</b> (OSDI '24) [1]", "Disaggregates prefill & decode pools with independent TP/PP placement; maximizes Dual-SLO Goodput.", "Primary blueprint: phase separation, Goodput evaluation, and P:D isolation."],
            ["<b>Splitwise</b> (ISCA '24) [2]", "Phase splitting across specialized / heterogeneous GPUs (e.g., H100 prefill + cheaper decode).", "Motivates matching phase physics to GPU SKUs (L40S / H100 cost/perf)."],
            ["<b>Sarathi-Serve</b> (OSDI '24) [3]", "Chunked prefills + stall-free mixed batching on colocated GPUs.", "Main colocated alternative; complementary chunking for long prompts (Sec. 10)."],
            ["<b>vLLM / PagedAttention</b> (SOSP '23) [4, 15]", "Non-contiguous paged KV blocks; NixlConnector for disaggregated serving.", "Contrasts with our eager contiguous left-padded DecodeBatch."],
            ["<b>SGLang / RadixAttention</b> (NeurIPS '24) [5]", "Radix-tree LRU prefix KV caching across requests + PD disaggregation.", "87–96.5% TTFT reduction on shared prefixes; directly composable (Sec. 10)."],
            ["<b>Mooncake</b> (FAST '25) [6]", "KV-cache-centric disaggregation pooling cluster DRAM/SSD + overload rejection.", "Inspires decoupling KV storage/transfer from compute scheduling."],
            ["<b>POD-Attention</b> (ASPLOS '25) [7]", "Fused SM-level kernel executing prefill & decode attention concurrently.", "Intra-SM colocated overlap alternative when network BW is constrained."],
            ["<b>Orca</b> (OSDI '22) [8]", "Iteration-level (continuous) scheduling & selective batching.", "Directly realized via shared scheduling.py and DecodeBatch."],
        ],
        [1.45 * inch, 2.75 * inch, USABLE_W - 4.20 * inch],
        st,
    ))

    # 5. System Design
    s.append(KeepTogether([
        Paragraph("4. System Design", st["h1"]),
        scaled_img(os.path.join(FIGS, "fig1_architecture.png"), USABLE_W, max_h=3.15 * inch),
        Paragraph("Figure 1: Disaggregated split pipeline (A) and same-engine colocated controls (B).", st["caption"]),
    ]))
    s.append(Paragraph(
        "<b>Request Lifecycle &amp; Transfer Modes.</b> Clients call <i>POST /generate</i> on <i>router.py</i>, which dispatches "
        "<i>/prefill</i> to <i>prefill_worker.py</i>. Once prefill finishes computing token #0, default async hand-off returns token #0 "
        "immediately to the client via SSE (keeping KV copy out of TTFT; <i>--sync-transfer</i> reverses this for A/B ablation) while "
        "shipping the KV cache in the background via one of three transports: (1) <b>http</b> (packed flat buffer via pinned RAM on "
        "<i>xfer_stream</i> to <i>/register_kv_batch</i>), (2) <b>nccl bulk</b> (one <i>dist.send</i> per batch under FIFO <i>nccl_lock</i>), "
        "or (3) <b>nccl layer-wise</b> (forward hook streams layer <i>l</i> while layer <i>l+1</i> computes). <i>decode_worker.py</i> "
        "tracks arrival delay as <i>kv_wait_s</i>, admits slots into <i>DecodeBatch</i>, and streams tokens via <i>/decode_stream</i>.",
        st["body"],
    ))
    s.append(KeepTogether([
        scaled_img(os.path.join(FIGS, "fig2_timeline.png"), USABLE_W, max_h=2.55 * inch),
        Paragraph("Figure 2: Colocated execution (A) stalls decode during prefills; disaggregation (B) overlaps prefill, side-stream KV copy, and decode.", st["caption"]),
    ]))

    # 6. Implementation
    s.append(Paragraph("5. Implementation (Verbatim Key Code Paths)", st["h1"]))
    s.append(Paragraph(
        "<b>Token-Budget Batched Prefill (<i>kv_utils.py</i>):</b> <i>take_prefill_batch</i> caps padded tokens per batch "
        "(<i>B * max_len &lt;= max_tokens</i>), while <i>run_batched_prefill</i> computes <i>lm_head</i> only on the last token via "
        "<i>_logits_to_keep_kwargs</i> and performs a single host sync in <i>sample_tokens</i>:",
        st["body"],
    ))
    s.append(code_box(
        "# kv_utils.py — take_prefill_batch()\n"
        "def take_prefill_batch(queue: list[dict], max_tokens: int, max_batch: int) -> list[dict]:\n"
        "    batch: list[dict] = []\n"
        "    longest = 0\n"
        "    while queue and len(batch) < max_batch:\n"
        "        n = len(queue[0][\"prompt_ids\"])\n"
        "        new_longest = max(longest, n)\n"
        "        if batch and new_longest * (len(batch) + 1) > max_tokens:\n"
        "            break\n"
        "        batch.append(queue.pop(0))\n"
        "        longest = new_longest\n"
        "    return batch",
        st,
    ))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "<b>Persistent Continuous Decode Batch (<i>kv_utils.py</i>, <i>scheduling.py</i>):</b> <i>DecodeBatch</i> eliminates per-step KV "
        "re-padding by keeping a persistent left-padded <i>DynamicCache</i> across iterations (rebuilt only on <i>add()</i> / <i>remove()</i> "
        "and aliased via <i>cache_from_pairs</i>). Both <i>baseline.py</i> and <i>decode_worker.py</i> share <i>decode_iteration()</i>:",
        st["body"],
    ))
    s.append(code_box(
        "# kv_utils.py — DecodeBatch.step()\n"
        "    def step(self) -> tuple[list[int], float, float, float]:\n"
        "        t0 = time.perf_counter()\n"
        "        bsz, w = len(self.slots), self.width\n"
        "        with torch.inference_mode():\n"
        "            ar = torch.arange(w + 1, device=self.device)\n"
        "            attn = (ar.unsqueeze(0) >= (w - self.lens).unsqueeze(1)).long()\n"
        "            out = self.model(input_ids=self.cur.unsqueeze(1), attention_mask=attn,\n"
        "                             position_ids=self.lens.unsqueeze(1), use_cache=True, **{self._cache_kw: self.cache})\n"
        "            self.cache = _out_cache(out)\n"
        "            toks = sample_tokens(out.logits[:, -1, :], self.temps)",
        st,
    ))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "<b>Layer-Wise Pipelined NCCL &amp; MFU/MBU Telemetry (<i>prefill_worker.py</i>, <i>kv_utils.py</i>):</b> Inside "
        "<i>_compute()</i>, a forward hook waits on the default stream, protects tensor lifetime via <i>record_stream(xfer)</i>, and "
        "launches <i>dist.send</i> while the next layer computes; <i>StatsBoard.snapshot()</i> exposes busy-time and wall-clock MFU/MBU:",
        st["body"],
    ))
    s.append(code_box(
        "# prefill_worker.py — _compute() layer hook\n"
        "            def hook(cache, idx):\n"
        "                k, v = get_layer_kv(cache, idx)\n"
        "                kv = torch.stack([k, v], 0)  # [2, B, H_kv, S_pad, D]\n"
        "                if is_cuda:\n"
        "                    with torch.cuda.stream(xfer):\n"
        "                        xfer.wait_stream(torch.cuda.default_stream(device))\n"
        "                        kv.record_stream(xfer)\n"
        "                        dist.send(kv, dst=1)\n"
        "                else:\n"
        "                    dist.send(kv, dst=1)",
        st,
    ))

    # 7. Correctness
    s.append(Paragraph("6. Correctness Methodology and Results (Verified on CPU)", st["h1"]))
    s.append(Paragraph(
        "Strict greedy-token equivalence (<i>temperature=0.0</i>, <i>float32</i>) was verified on CPU using a synthetic 4-layer GQA "
        "Llama model (<i>tools/make_tiny_model.py /tmp/tiny-llama</i>, <i>vocab=315</i>). Unit tests in <i>tests/test_engine.py</i> passed "
        "all three checks (<i>test_batched_prefill_matches_single</i>, <i>test_flat_pack_roundtrip</i>, and "
        "<i>test_decode_batch_matches_generate_with_joins_and_leaves</i> vs. HF <i>model.generate</i>). Live end-to-end "
        "<i>verify_correctness.py --concurrency 50 --max-new-tokens 32</i> checks (<i>baseline.py</i> vs. <i>launch_split.py --cpu</i>) "
        "passed across all four transfer modes:",
        st["body"],
    ))
    s.append(tbl(
        ["Split Transfer Mode", "Concurrency", "Tokens Checked", "Wall Time", "Outcome"],
        [
            ["HTTP async (<i>--transfer-mode http</i>)", "50", "1,600", "1.57 s", "<b>PASS</b> (100% identical)"],
            ["HTTP sync (<i>--transfer-mode http --sync-transfer</i>)", "50", "1,600", "1.53 s", "<b>PASS</b> (100% identical)"],
            ["P2P bulk (<i>--transfer-mode nccl --no-layerwise</i>, Gloo)", "50", "1,600", "1.35 s", "<b>PASS</b> (100% identical)"],
            ["P2P layer-wise (<i>--transfer-mode nccl</i>, Gloo)", "50", "1,600", "1.38 s", "<b>PASS</b> (100% identical)"],
        ],
        [2.90 * inch, 0.85 * inch, 1.00 * inch, 0.80 * inch, USABLE_W - 5.55 * inch],
        st,
    ))

    # 8. Experimental Methodology
    s.append(Paragraph("7. Experimental Methodology (Planned L40S Benchmark Protocol)", st["h1"]))
    s.append(Paragraph(
        "<b>Hardware &amp; Controls:</b> Benchmarks target AWS <b>g6e.12xlarge</b> (4× NVIDIA L40S, 48 GB GDDR6 each, PCIe Gen4, 48 vCPUs, "
        "384 GiB RAM, 100 Gbps network) [12, 13] using GPUs 0 and 1, and optionally <b>2× g6e.xlarge</b> (NCCL over 20 Gbps VPC TCP). "
        "Model: <i>TinyLlama/TinyLlama-1.1B-Chat-v1.0</i> (<i>bfloat16</i>). Controls include <i>baseline_1gpu</i> and a fair 2-GPU "
        "control <i>baseline_2gpu</i> (two independent <i>baseline.py</i> replicas behind <i>baseline_lb.py</i>), with throughput and "
        "Goodput normalized <b>per GPU</b>. All runs use mixed prompts (50% ~450 words, 50% ~75 words), <i>max_new_tokens=128</i>, "
        "closed-loop concurrency <i>C in {1, 10, 25, 50}</i>, open-loop Poisson arrivals <i>rate in {1, 2, 4, 8, 16}</i> req/s (30 s windows), "
        "Dual-SLOs (TTFT &lt;= 350 ms, TPOT &lt;= 40 ms, 90% target), warmup before measurement, and median over &gt;=3 repetitions.",
        st["body"],
    ))
    s.append(eq_block("eq_06", 6, st))
    s.append(eq_block("eq_07", 7, st))
    s.append(eq_block("eq_08", 8, st))
    s.append(eq_block("eq_09", 9, st))

    # 9. Results (Placeholders)
    s.append(Paragraph("8. Results (TBD — Pending L40S Hardware Execution)", st["h1"]))
    s.append(Paragraph("<b>8.1 Single-GPU Phase Physics:</b> Run <i>CUDA_VISIBLE_DEVICES=0 python profile_phases.py --model $MODEL --dtype bfloat16 --out results/phases.json</i>", st["body"]))
    s.append(tbl(
        ["Phase", "Point", "Latency / Step (ms)", "Throughput", "MFU %", "MBU %", "Analytical L40S Ceiling (Estimate)"],
        [
            ["Prefill", "S = 64", "TBD", "TBD TFLOP/s", "TBD", "—", "Est: ~0.27 ms @ 52.0 TFLOP/s (14% MFU)"],
            ["Prefill", "S = 512", "TBD", "TBD TFLOP/s", "TBD", "—", "Est: ~2.81 ms @ 362 TFLOP/s (ridge)"],
            ["Prefill", "S = 1024", "TBD", "TBD TFLOP/s", "TBD", "—", "Est: ~5.74 ms @ 362 TFLOP/s (compute-bound)"],
            ["Decode", "B = 1 (ctx=512)", "TBD", "TBD tok/s", "TBD", "TBD", "Est: ~2.41 ms/step (~415 tok/s) @ 864 GB/s"],
            ["Decode", "B = 32 (ctx=512)", "TBD", "TBD tok/s", "TBD", "TBD", "Est: ~2.82 ms/step (~11,350 tok/s) @ 864 GB/s"],
        ],
        [0.62 * inch, 0.98 * inch, 0.95 * inch, 0.85 * inch, 0.55 * inch, 0.55 * inch, USABLE_W - 4.50 * inch],
        st, bg=TBD_BG,
    ))
    s.append(Spacer(1, 5))
    s.append(Paragraph("<b>8.2 Concurrency &amp; Goodput Comparison:</b> Run <i>benchmark.py</i> (Appendix C) then <i>plot_results.py</i> to populate <i>results/concurrency_table.md</i> and <i>results/goodput_table.md</i>.", st["body"]))
    s.append(tbl(
        ["Config", "GPUs", "Load Sweep", "TTFT p50/p95", "ITL p95 (ms)", "tok/s / GPU", "SLO %", "Goodput / GPU", "P MFU / D MBU", "KV wait p95"],
        [
            ["baseline_1gpu", "1", "C=1..50 / 1..16 rps", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD", "0.0 ms"],
            ["baseline_2gpu", "2", "C=1..50 / 1..16 rps", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD", "0.0 ms"],
            ["split_nccl (layerwise)", "2", "C=1..50 / 1..16 rps", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["split_nccl_bulk", "2", "C=1..50 / 1..16 rps", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
            ["split_http (async/sync)", "2", "C=1..50 / 1..16 rps", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD", "TBD"],
        ],
        [1.12 * inch, 0.44 * inch, 0.92 * inch, 0.72 * inch, 0.66 * inch, 0.68 * inch, 0.48 * inch, 0.78 * inch, 0.76 * inch, USABLE_W - 6.56 * inch],
        st, bg=TBD_BG,
    ))
    s.append(Paragraph(
        "<i>Interpretation Guide:</i> Compare <i>ITL p95</i> of <i>split_nccl</i> vs. <i>baseline_2gpu</i> at high load to verify decode isolation; "
        "compare <i>kv_wait_p95_ms</i> across <i>nccl</i>, <i>nccl_bulk</i>, and <i>http</i> (plus <i>--sync-transfer</i>) to measure transfer hiding; "
        "compare <i>Goodput/GPU</i> and <i>gpu_busy_pct</i> to assess P:D balance.",
        st["body"],
    ))

    # 10. Discussion
    s.append(Paragraph("9. Discussion: When Disaggregation Wins vs. Loses at 1B Scale", st["h1"]))
    s.append(Paragraph(
        "<b>Expected Wins:</b> Under mixed short/long prompts and tight TPOT SLOs (&lt;= 40 ms), isolating decode eliminates prefill-induced "
        "ITL tail spikes and permits aggressive prefill token batching on GPU 0. <b>Expected Trade-Offs at 1.1B:</b> A 600-token TinyLlama "
        "prompt produces ~13.5 MB KV (~0.5–1 ms PCIe P2P, ~5–20 ms HTTP) and takes only ~3–6 ms analytical prefill on L40S, while eager "
        "Python launch overhead (~5–15 ms/step) keeps 1B decode launch-bound and fixed 1:1 partitioning restricts prefill bursts to 1 GPU "
        "(vs. 2 GPUs in <i>baseline_2gpu</i>). <b>Threats to Validity:</b> Eager launch tax, fixed 1:1 P:D ratio, left-padding waste "
        "(<i>padding_waste_pct</i>), PCIe Gen4 vs. 20 Gbps multi-node TCP differences, and BF16 argmax tie sensitivity.",
        st["body"],
    ))

    # 11. Optimization Roadmap
    s.append(Paragraph("10. Optimization Roadmap (Composable with Disaggregation)", st["h1"]))
    s.append(tbl(
        ["Technique", "Mechanism & Target Metric", "Literature Gains", "1B / L40S Fit & Repo Effort"],
        [
            ["<b>Chunked Prefill</b> [3]", "Splits huge prompts into bounded chunks; improves TTFT p95/p99 & queue balance.", "Eliminates >90% long-prompt stall bubbles (Sarathi-Serve) [3].", "Moderate (S >= 2048); Medium (~150 LOC in prefill_worker)."],
            ["<b>Prefix Caching</b> [5]", "Radix-tree LRU reuse of shared system/few-shot KV blocks; improves TTFT & MFU.", "<b>87–96.5% TTFT drop</b> at 50–90% cache hit rates (SGLang) [5].", "High for chat/agent templates; Medium–High effort."],
            ["<b>SJF Scheduling</b>", "Orders short prompts ahead of long ones in prefill queue; cuts mean/p50 TTFT.", "Substantial queueing reduction in skewed prompt mixes.", "High under mixed prompts (add aging); Low (~20 LOC)."],
            ["<b>CUDA Graphs / Static KV</b> [16]", "Replays decode kernels in 1 CPU launch using fixed static cache; improves TPOT/ITL & MBU.", "Removes <b>70–80%</b> small-batch host launch overhead [16].", "<b>Very High</b> (#1 win for 1B eager decode); Medium effort."],
            ["<b>FP8 Weights &amp; KV</b> [15]", "8-bit weights & e4m3 KV cache on Ada; cuts KV transfer 2x & raises tok/s/GPU.", "Halves KV VRAM; <b>up to 2–2.5x</b> throughput under memory load [15].", "<b>Very High</b> (L40S 733 TFLOP/s FP8 [12]); Medium–High effort."],
            ["<b>Speculative Decoding</b> [9]", "Draft model proposes tokens verified in 1 parallel target pass; improves TPOT/ITL.", "<b>2x–3x</b> wall-clock speedup at identical distribution [9].", "Moderate (needs ultra-tiny draft for 1.1B); High effort."],
            ["<b>Paged KV Cache</b> [4]", "Fixed-size non-contiguous KV blocks; improves max batch size & zero pad waste.", "Near-zero KV fragmentation; unlocks large batches [4].", "Moderate at 48 GB L40S, critical at scale; High effort."],
            ["<b>P:D Ratio Tuning</b> [1, 2]", "Independent P/D replica scaling (e.g., 2P:1D or 1P:2D); maximizes Goodput/GPU.", "<b>2x–7.4x</b> Goodput gains matched to workload (DistServe) [1].", "High on 4-GPU g6e.12xlarge (2P:2D/3P:1D); Low (router pool)."],
            ["<b>RDMA / NIXL</b> [17]", "Direct GPU-to-GPU RDMA KV transfer over UCX/AWS EFA; cuts kv_wait & TTFT.", "Wire-speed 100–400 Gbps transfer without CPU staging [17].", "High for multi-node 2× g6e.xlarge / EFA; Medium effort."],
        ],
        [1.18 * inch, 2.02 * inch, 1.80 * inch, USABLE_W - 5.00 * inch],
        st,
    ))

    # 12. Conclusion
    s.append(Paragraph("11. Conclusion and Future Work", st["h1"]))
    s.append(Paragraph(
        "We built and verified a same-engine 2-GPU disaggregated prefill/decode prototype supporting token-budget batched prefill, "
        "persistent continuous decode batching, side-stream async KV transfers (HTTP, bulk NCCL, and layer-wise NCCL), and Goodput/MFU/MBU "
        "telemetry. CPU equivalence tests pass 100% across all modes up to 50 concurrent requests. Next steps are executing the L40S "
        "benchmark matrix on <i>g6e.12xlarge</i> and <i>2× g6e.xlarge</i>, adding CUDA graphs to remove 1B launch overhead, and enabling "
        "multi-replica <i>P:D</i> routing across 4 GPUs.",
        st["body"],
    ))

    # Appendix A: Glossary
    s.append(Paragraph("Appendix A: Glossary of Terms and Abbreviations", st["h1"]))
    s.append(tbl(
        ["Term / Abbrev.", "Definition"],
        [
            ["<b>AI / Ridge</b>", "Arithmetic Intensity (FLOPs/byte). Ridge point I_ridge = F_peak / BW_peak (~419 FLOP/B on L40S) separates memory-bound from compute-bound [11, 12]."],
            ["<b>Async Hand-Off</b>", "Returning token #1 right after prefill compute while copying KV cache on a background task / side CUDA stream."],
            ["<b>BF16 (bfloat16)</b>", "16-bit Brain Floating Point format natively accelerated on NVIDIA Ada Lovelace (L40S)."],
            ["<b>Continuous Batching</b>", "Iteration-level scheduling where sequences join and leave the decode batch after any token step [8]."],
            ["<b>CUDA Stream</b>", "Asynchronous GPU command queue allowing memory copies (xfer_stream, copy_stream) to overlap compute."],
            ["<b>Decode / Prefill</b>", "Prefill processes all S prompt tokens in parallel (compute-bound); Decode generates 1 token/step/request (memory-bound)."],
            ["<b>EFA / RDMA / NIXL</b>", "AWS Elastic Fabric Adapter [13], Remote Direct Memory Access, and NVIDIA Inference Xfer Library [17] for NIC-to-GPU KV transfer."],
            ["<b>Goodput</b>", "Maximum requests/s (per GPU) satisfying both TTFT and TPOT SLOs (>=90% attainment) [1]."],
            ["<b>GQA</b>", "Grouped-Query Attention: shares H_kv KV heads across H_q query heads to reduce KV cache footprint [10]."],
            ["<b>HBM / GDDR6</b>", "High-bandwidth GPU memory (864 GB/s GDDR6 ECC on NVIDIA L40S [12])."],
            ["<b>ITL / TPOT / TTFT</b>", "Inter-Token Latency (t_k - t_{k-1}), average Time Per Output Token, and Time to First Token."],
            ["<b>KV Cache</b>", "Saved per-layer Key and Value attention projections (22,528 B/tok for TinyLlama-1.1B BF16)."],
            ["<b>MFU / MBU</b>", "Model FLOPs Utilization (% of F_peak) and Memory Bandwidth Utilization (% of BW_peak)."],
            ["<b>NCCL / Gloo / P2P</b>", "PyTorch distributed backends (GPU P2P over PCIe/NVLink/TCP vs CPU Gloo) and Peer-to-Peer direct memory copy."],
            ["<b>P:D Ratio / SLO / SSE</b>", "Prefill-to-Decode GPU ratio; Service-Level Objective; HTTP Server-Sent Events streaming."],
        ],
        [1.45 * inch, USABLE_W - 1.45 * inch],
        st,
    ))

    # Appendix B: Worked Examples
    s.append(Paragraph("Appendix B: Worked TinyLlama-1.1B / NVIDIA L40S Calculations", st["h1"]))
    s.append(Paragraph(
        "Constants from <i>model_spec()</i> for <i>TinyLlama-1.1B</i> (BF16, <i>b=2</i>): <i>L=22, d=2048, H_q=32, H_kv=4, d_head=64, "
        "V=32,000, N_body=968,976,384, W_step=2,069,024,768 B (2.069 GB)</i>. L40S specs: <i>F_peak=362 TFLOP/s, BW_peak=864 GB/s</i> [12].",
        st["body"],
    ))
    s.append(tbl(
        ["Metric (Eq.)", "Variable Substitution & Worked Result (Analytical L40S Estimate)"],
        [
            ["KV/tok — Eq. (1)", "2 * 22 * 4 * 64 * 2 = <b>22,528 B/tok</b> (22.0 KiB/tok). For S=600 prompt: 600 * 22,528 = 13.52 MB (12.89 MiB)."],
            ["Prefill FLOPs — Eq. (2)", "At S=512: 2(968,976,384)(512) + 2(22)(512^2)(2048) + 2(32,000)(2048) = <b>1.0160 TFLOP</b>."],
            ["Decode FLOPs — Eq. (3)", "At C=512: 2(968,976,384) + 2(32,000)(2048) + 4(22)(512)(2048) = <b>2.1613 GFLOP/tok</b>."],
            ["AI & Ridge — Eqs. (4–5)", "L40S I_ridge = 362e12 / 864e9 = <b>419.0 FLOP/B</b>. Prefill S=512: AI = 1.016e12 / 2.0806e9 = <b>488.3 FLOP/B</b> (P_att = 362 TFLOP/s). Decode B=1, C=512: AI = <b>1.039 FLOP/B</b>; B=32: AI = <b>28.36 FLOP/B</b>."],
            ["MFU & MBU — Eq. (6)", "If S=512 prefill takes T=4.0 ms: MFU = 1.016e12 / (0.004 * 362e12) = <b>70.2%</b>. If B=32 decode takes T=5.0 ms: MBU = 2.4388e9 / (0.005 * 864e9) = <b>56.5%</b>."],
            ["TTFT / TPOT / ITL — Eqs. (7–8)", "With T_queue=2 ms, T_prefill=4 ms, T_net=0.8 ms, async (I_sync=0): TTFT = <b>6.8 ms</b> (vs 18.8 ms if T_xfer=12 ms sync). If 128 tokens span 2.54 s after tok #0: TPOT = 2.54/127 = <b>20.0 ms</b>; a 120 ms stall yields ITL_k = <b>120.0 ms</b>."],
            ["Goodput/GPU — Eq. (9)", "If G=2 GPUs serve 240 reqs in 30 s and 228 meet both SLOs (95%): Goodput_GPU = 228 / (2 * 30) = <b>3.80 req/s/GPU</b>."],
        ],
        [1.55 * inch, USABLE_W - 1.55 * inch],
        st,
    ))

    # Appendix C: Reproduction Guide
    s.append(Paragraph("Appendix C: Reproduction Guide (AWS g6e.12xlarge & 2× g6e.xlarge)", st["h1"]))
    s.append(code_box(
        "# 1. Setup\n"
        "git clone https://github.com/Jainish06/Disaggregated-prefill-decode.git && cd Disaggregated-prefill-decode\n"
        "python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt\n"
        "export MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0\n\n"
        "# 2. Physics + Fair 2-GPU Control (baseline_2gpu on g6e.12xlarge)\n"
        "CUDA_VISIBLE_DEVICES=0 python profile_phases.py --model $MODEL --dtype bfloat16 --out results/phases.json\n"
        "CUDA_VISIBLE_DEVICES=0 python baseline.py --model $MODEL --dtype bfloat16 --port 8000 &\n"
        "CUDA_VISIBLE_DEVICES=1 python baseline.py --model $MODEL --dtype bfloat16 --port 8010 &\n"
        "python baseline_lb.py --backends http://127.0.0.1:8000,http://127.0.0.1:8010 --port 8020 &\n"
        "python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu --mode concurrency \\\n"
        "  --concurrencies 1,10,25,50 --mixed-prompts --num-gpus 2 --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010\n"
        "python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu --mode poisson \\\n"
        "  --rates 1,2,4,8,16 --mixed-prompts --num-gpus 2 --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010\n\n"
        "# 3. Disaggregated Split (stop baselines first; repeat for nccl, nccl --no-layerwise, http)\n"
        "python launch_split.py --model $MODEL --dtype bfloat16 --prefill-gpu 0 --decode-gpu 1 --transfer-mode nccl &\n"
        "python benchmark.py --url http://127.0.0.1:8003 --label split_nccl --mode concurrency \\\n"
        "  --concurrencies 1,10,25,50 --mixed-prompts --num-gpus 2 --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002\n"
        "python benchmark.py --url http://127.0.0.1:8003 --label split_nccl --mode poisson \\\n"
        "  --rates 1,2,4,8,16 --mixed-prompts --num-gpus 2 --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002\n"
        "python plot_results.py --input-glob 'results/*_concurrency.json' \\\n"
        "  --chart-out results/concurrency_chart.png --table-out results/concurrency_table.md\n"
        "python plot_results.py --input-glob 'results/*_poisson.json' \\\n"
        "  --chart-out results/goodput_chart.png --table-out results/goodput_table.md",
        st,
    ))

    # Appendix D: References
    s.append(Paragraph("Appendix D: References", st["h1"]))
    refs = [
        "[1] Y. Zhong et al., \"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving,\" <i>USENIX OSDI</i>, 2024. arXiv:2401.09670.",
        "[2] P. Patel et al., \"Splitwise: Efficient Generative LLM Inference Using Phase Splitting,\" <i>ACM/IEEE ISCA</i>, 2024. arXiv:2311.18677.",
        "[3] A. Agrawal et al., \"Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve,\" <i>USENIX OSDI</i>, 2024. arXiv:2403.02310.",
        "[4] W. Kwon et al., \"Efficient Memory Management for Large Language Model Serving with PagedAttention,\" <i>ACM SOSP</i>, 2023. arXiv:2309.06180.",
        "[5] L. Zheng et al., \"SGLang: Efficient Execution of Structured Language Model Programs,\" <i>NeurIPS</i>, 2024. arXiv:2312.07104.",
        "[6] R. Qin et al., \"Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving,\" <i>USENIX FAST</i>, 2025. arXiv:2406.18565.",
        "[7] A. K. Kamath et al., \"POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference,\" <i>ACM ASPLOS</i>, 2025. arXiv:2410.18038.",
        "[8] G.-I. Yu et al., \"Orca: A Distributed Serving System for Transformer-Based Generative Models,\" <i>USENIX OSDI</i>, 2022.",
        "[9] Y. Leviathan, M. Kalman, and Y. Matias, \"Fast Inference from Transformers via Speculative Decoding,\" <i>ICML</i>, 2023. arXiv:2211.17192.",
        "[10] J. Ainslie et al., \"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints,\" <i>EMNLP</i>, 2023. arXiv:2305.13245.",
        "[11] S. Williams, A. Waterman, and D. Patterson, \"Roofline: An Insightful Visual Performance Model for Multicore Architectures,\" <i>Commun. ACM</i>, 52(4):65–76, 2009.",
        "[12] NVIDIA Corporation, <i>NVIDIA L40S GPU Datasheet</i> (48 GB GDDR6 ECC, 864 GB/s, 362 TFLOP/s dense BF16, 733 TFLOP/s FP8, PCIe Gen4 x16), 2023–2024.",
        "[13] Amazon Web Services, <i>Amazon EC2 G6e Instances Documentation</i> (g6e.xlarge, g6e.12xlarge, EFA and networking specifications).",
        "[14] P. Zhang et al., \"TinyLlama: An Open-Source Small Language Model,\" arXiv:2401.02385, 2024.",
        "[15] vLLM Project, <i>Quantized KV Cache (FP8) and Disaggregated Prefilling / NixlConnector Documentation</i>, docs.vllm.ai.",
        "[16] NVIDIA Corporation / PyTorch, <i>Accelerating Inference with CUDA Graphs</i>, developer.nvidia.com.",
        "[17] NVIDIA Corporation, <i>NIXL: NVIDIA Inference Xfer Library</i>, github.com/ai-dynamo/nixl.",
    ]
    for r in refs:
        s.append(Paragraph(r, st["ref"]))

    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Built {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")


if __name__ == "__main__":
    build()
