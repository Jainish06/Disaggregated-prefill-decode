"""Build docs/FINAL_REPORT_2GPU.pdf from measured 2-GPU NVIDIA L4 results."""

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
ROOT = os.path.dirname(DOCS)
FIGS = os.path.join(DOCS, "figures")
R2 = os.path.join(ROOT, "results", "2gpu")
OUT_PDF = os.path.join(DOCS, "FINAL_REPORT_2GPU.pdf")

BLUE = colors.HexColor("#1d4ed8")
GREEN = colors.HexColor("#15803d")
DARK = colors.HexColor("#111827")
MUTED = colors.HexColor("#4b5563")
LIGHT_BG = colors.HexColor("#f8fafc")
CODE_BG = colors.HexColor("#f3f4f6")
CALLOUT_BG = colors.HexColor("#eff6ff")
BORDER = colors.HexColor("#cbd5e1")
HEADER_BG = colors.HexColor("#1e293b")

PAGE_W, PAGE_H = letter
MARGIN = 0.58 * inch
USABLE_W = PAGE_W - 2 * MARGIN


def make_styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "RTitle", parent=ss["Title"], fontName="Times-Bold",
            fontSize=15.5, leading=19.5, textColor=DARK, spaceAfter=5, alignment=1,
        ),
        "meta": ParagraphStyle(
            "RMeta", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=8.8, leading=12.4, textColor=MUTED, alignment=1, spaceAfter=8,
        ),
        "abs_hdr": ParagraphStyle(
            "AbsHdr", parent=ss["Normal"], fontName="Times-Bold",
            fontSize=10.5, leading=14, textColor=DARK, alignment=1, spaceAfter=3,
        ),
        "abs": ParagraphStyle(
            "Abs", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=8.9, leading=12.4, textColor=DARK, leftIndent=14, rightIndent=14, spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "RH1", parent=ss["Heading1"], fontName="Times-Bold",
            fontSize=12.2, leading=15.5, textColor=BLUE, spaceBefore=10, spaceAfter=4, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "RH2", parent=ss["Heading2"], fontName="Times-Bold",
            fontSize=10.5, leading=13.5, textColor=DARK, spaceBefore=7, spaceAfter=3, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "RBody", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.3, leading=12.8, textColor=DARK, spaceAfter=4.5,
        ),
        "bullet": ParagraphStyle(
            "RBullet", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.1, leading=12.6, textColor=DARK, leftIndent=12, firstLineIndent=-8, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "RCap", parent=ss["Normal"], fontName="Times-Italic",
            fontSize=8.2, leading=10.8, textColor=MUTED, alignment=1, spaceBefore=2, spaceAfter=7,
        ),
        "th": ParagraphStyle(
            "RTH", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=7.4, leading=9.5, textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "RTD", parent=ss["Normal"], fontName="Helvetica",
            fontSize=7.3, leading=9.6, textColor=DARK,
        ),
        "code": ParagraphStyle(
            "RCode", parent=ss["Normal"], fontName="Courier",
            fontSize=7.0, leading=9.2, textColor=DARK,
        ),
        "eq_num": ParagraphStyle(
            "REqNum", parent=ss["Normal"], fontName="Times-Roman",
            fontSize=9.2, leading=12, textColor=DARK, alignment=2,
        ),
    }


def scaled_img(path: str, max_w: float, max_h: float = 3.6 * inch) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(path, width=iw * ratio, height=ih * ratio)


def eq_block(eq_name: str, num: int, st) -> Table:
    img = scaled_img(os.path.join(FIGS, f"{eq_name}.png"), USABLE_W - 0.75 * inch, max_h=0.52 * inch)
    t = Table([[img, Paragraph(f"({num})", st["eq_num"])]], colWidths=[USABLE_W - 0.55 * inch, 0.55 * inch])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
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
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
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
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
    ]))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, PAGE_H - 0.36 * inch, "2-GPU Disaggregated Prefill/Decode Characterization (2 x NVIDIA L4, BF16)")
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.36 * inch, "Final R&D Technical Report")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.45)
    canvas.line(MARGIN, PAGE_H - 0.42 * inch, PAGE_W - MARGIN, PAGE_H - 0.42 * inch)
    canvas.line(MARGIN, 0.42 * inch, PAGE_W - MARGIN, 0.42 * inch)
    canvas.drawString(MARGIN, 0.28 * inch, "Source: docs/FINAL_REPORT_2GPU.md | Results: results/2gpu/")
    canvas.drawRightString(PAGE_W - MARGIN, 0.28 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build():
    st = make_styles()
    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=letter,
        leftMargin=MARGIN, rightMargin=MARGIN, topMargin=0.52 * inch, bottomMargin=0.52 * inch,
        title="2-GPU Disaggregated Prefill and Decode Final Report (NVIDIA L4)",
    )
    s = []

    # Title & Metadata
    s.append(Paragraph(
        "Executive R&amp;D Technical Report: 2-GPU Disaggregated Prefill/Decode Characterization, "
        "NCCL P2P Transport Ablations, Model Scaling, and Scheduler Tuning on NVIDIA L4",
        st["title"],
    ))
    s.append(Paragraph(
        "<b>Platform:</b> 2 x NVIDIA L4 (GPU 0 &amp; GPU 1, 24 GB GDDR6 ECC, 121 TFLOP/s BF16, 300 GB/s, PCIe NODE NUMA-0) &nbsp;|&nbsp; "
        "<b>Models:</b> Qwen2.5-0.5B, TinyLlama-1.1B, Qwen2.5-3B (BF16)<br/>"
        "<b>SLOs:</b> TTFT &lt;= 350 ms, TPOT &lt;= 40 ms &nbsp;|&nbsp; "
        "<b>Control:</b> Fair 2-Replica Colocated Proxy (baseline_2gpu via baseline_lb.py) &nbsp;|&nbsp; "
        "<b>Correctness:</b> 3/3 Unit Tests + 30-Req Live Parity (960/960 tokens)",
        st["meta"],
    ))

    # 1. Executive Summary
    s.append(Paragraph("1. Executive Summary", st["h1"]))
    s.append(Paragraph(
        "Evaluating disaggregated LLM serving on <b>two physical NVIDIA L4 GPUs (GPU 0 Prefill, GPU 1 Decode)</b> replaces "
        "single-GPU loopback time-slicing with genuine hardware isolation and PCIe peer-to-peer KV transport. Using the exact same "
        "inference engine across both colocated controls (<i>baseline_1gpu</i>, <i>baseline_2gpu</i>) and split workers "
        "(<i>split_nccl</i>, <i>split_nccl_bulk</i>, <i>split_http</i>, <i>split_nccl_sync</i>) yields four central empirical findings:",
        st["body"],
    ))
    bullets = [
        "<b>1. Layer-Wise NCCL P2P Completely Hides KV Transfer (0.0 ms Exposed Wait):</b> On 2 GPUs, HTTP serialization still adds "
        "<b>302.9–365.8 ms</b> of decode <i>kv_wait_p95</i> on TinyLlama-1.1B; bulk NCCL cuts this 23x to <b>3.6–15.7 ms</b>; default "
        "<b>layer-wise pipelined NCCL</b> reduces <i>kv_wait_p95</i> to <b>0.0 ms</b> across every model (0.5B, 1.1B, and 3B)—even for "
        "2,100-token 3B prompts (~75 MiB KV per request).",
        "<b>2. Decode Isolation Eliminates Tail Streaming Freezes (4.3x–28.9x Lower ITL p99):</b> Against fair 2-replica <i>baseline_2gpu</i>, "
        "<i>split_nccl</i> cuts TinyLlama C=50 <b>ITL p99 from 299.8 ms to 69.2 ms (4.3x)</b> and 16 req/s Poisson <b>ITL p95 from 55.5 to 32.5 ms (-41.4%)</b>. "
        "On Qwen2.5-3B <i>huge_prompt</i> (C=25), <i>baseline_2gpu</i> suffers 2.15 s token stalls (<i>ITL p99 = 2,151.9 ms</i>), while <i>split_nccl</i> "
        "slashes <b>ITL p99 by 28.9x to 74.4 ms</b> and halves <b>TPOT p50 (88.4 -&gt; 40.2 ms)</b>.",
        "<b>3. Rigid 1:1 P:D Partitioning vs. 2-Replica Control:</b> With default 8192/64 caps, <i>baseline_2gpu</i> retains lower TTFT p95 "
        "(547.2 vs. 1,058.5 ms at 1.1B C=25) and higher 3B throughput (568.3 vs. 471.4 tok/s) because both GPUs assist prefill and halve per-GPU "
        "decode batch size. Worker telemetry exposes the 1:1 imbalance on 3B: Prefill GPU 0 is only <b>2.6% busy</b> on <i>huge_output</i> vs. "
        "<b>92.6% busy</b> on <i>huge_prompt</i> while Decode GPU 1 sits at <b>96.2%–96.3% busy</b>.",
        "<b>4. Tuning --max-prefill-tokens 2048 Flips 1:1 Split Into a Strict Goodput Winner (+71.9% at C=50):</b> Capping prefill batches at "
        "2,048 padded tokens breaks up large bursts, cutting TinyLlama C=50 <i>TTFT p50</i> from 561.3 to <b>332.2 ms</b> (&lt;=350 ms SLO), "
        "lifting Dual-SLO attainment from <b>32.0% -&gt; 57.5%</b> (vs. 36.5% on <i>baseline_2gpu</i>), raising Goodput/GPU by <b>+71.9% "
        "(6.36 vs. 3.70 req/s/GPU)</b>, and beating <i>baseline_2gpu</i> in raw throughput (<b>1,289.7 vs. 1,187.1 tok/s</b>) at <b>51.6 ms ITL p99</b>.",
    ]
    for b in bullets:
        s.append(Paragraph("&bull; " + b, st["bullet"]))

    # 2. System Architecture & Physics
    s.append(KeepTogether([
        Paragraph("2. 2-GPU Architecture, KV Transports &amp; Roofline Equations", st["h1"]),
        scaled_img(os.path.join(FIGS, "2gpu_before_after_arch.png"), USABLE_W, max_h=3.65 * inch),
        Paragraph("Figure 1: Fair 2-replica colocated control (baseline_lb.py over GPU 0 &amp; GPU 1, top) vs. 2-GPU disaggregated split with layer-wise NCCL P2P (bottom).", st["caption"]),
    ]))
    s.append(Paragraph(
        "<b>KV Geometry &amp; Roofline Accounting:</b> For transformer layers <i>L</i>, query/KV heads <i>H_q : H_kv</i>, head width <i>d_head</i>, "
        "and BF16 byte width <i>b = 2</i>, per-token KV size, prefill/decode useful FLOPs, and Arithmetic Intensity (AI) follow:",
        st["body"],
    ))
    s.append(eq_block("eq_01", 1, st))
    s.append(eq_block("eq_02", 2, st))
    s.append(eq_block("eq_03", 3, st))
    s.append(tbl(
        ["Model (BF16)", "L", "GQA (H_q:H_kv, d_head)", "Weights", "KV / Token", "2,048-Tok KV", "25x Mixed KV"],
        [
            ["Qwen2.5-0.5B-Instruct", "24", "14 : 2 (64)", "~1.0 GB", "12.0 KiB/tok", "24.0 MiB", "~176 MiB"],
            ["TinyLlama-1.1B-Chat-v1.0", "22", "32 : 4 (64)", "~2.2 GB", "22.0 KiB/tok", "44.0 MiB", "~323 MiB"],
            ["Qwen2.5-3B-Instruct", "36", "16 : 2 (128)", "~6.2 GB", "36.0 KiB/tok", "72.0 MiB", "~527 MiB"],
        ],
        [1.75 * inch, 0.35 * inch, 1.30 * inch, 0.72 * inch, 0.90 * inch, 0.88 * inch, USABLE_W - 5.90 * inch],
        st,
    ))

    # 3. Empirical Roofline & Phase Physics
    s.append(KeepTogether([
        Paragraph("3. Empirical NVIDIA L4 Phase Physics (0.5B, 1.1B, 3B)", st["h1"]),
        scaled_img(os.path.join(FIGS, "2gpu_l4_roofline.png"), USABLE_W, max_h=2.75 * inch),
        Paragraph("Figure 2: Measured L4 roofline (121 TFLOP/s BF16, 300 GB/s, ridge 403.3 FLOP/B) and decode step latency floor across 0.5B, 1.1B, and 3B.", st["caption"]),
    ]))
    s.append(tbl(
        ["Model", "Prefill S=64", "Prefill S=512", "Prefill S=2048", "Prefill S=4096", "Decode B=1 (BW / MBU)", "Decode B=32 (tok/s / MBU)", "Decode B=128 (tok/s / MBU)"],
        [
            ["Qwen2.5-0.5B", "20.0 ms (1.9%)", "19.9 ms (15.7%)", "46.7 ms (29.1%)", "107.5 ms (28.1%)", "19.1 ms (52.1 GB/s, 17.4%)", "19.8 ms (1,614 / 20.1%)", "19.8 ms (6,462 / 30.5%)"],
            ["TinyLlama-1.1B", "18.0 ms (5.7%)", "29.9 ms (28.0%)", "57.8 ms @1K (29.7%)", "N/A (max 2048)", "17.3 ms (120.3 GB/s, 40.1%)", "18.2 ms (1,758 / 44.8%)", "32.6 ms (3,930 / 36.6%)"],
            ["Qwen2.5-3B", "34.0 ms (8.7%)", "71.9 ms (33.1%)", "<b>269.7 ms (36.7%)</b>", "588.4 ms (35.4%)", "<b>29.2 ms (212.1 GB/s, 70.7%)</b>", "38.9 ms (822 / 58.1%)", "66.7 ms (1,918 / 43.1%)"],
        ],
        [0.92 * inch, 0.78 * inch, 0.80 * inch, 0.88 * inch, 0.80 * inch, 1.12 * inch, 1.02 * inch, USABLE_W - 6.32 * inch],
        st,
    ))

    # 4. 2-GPU Concurrency & Transport Ablation
    s.append(KeepTogether([
        Paragraph("4. 2-GPU Concurrency &amp; KV Transport Ablation (TinyLlama-1.1B)", st["h1"]),
        scaled_img(os.path.join(FIGS, "2gpu_transport_ablation.png"), USABLE_W, max_h=3.45 * inch),
        Paragraph("Figure 3: TinyLlama-1.1B transport ablation comparing baseline_1gpu, fair baseline_2gpu, layer-wise split_nccl, split_nccl_bulk, split_http, and split_nccl_sync.", st["caption"]),
    ]))
    s.append(tbl(
        ["Config", "GPUs", "C", "tok/s (/GPU)", "TTFT p50/p95", "TPOT p50", "ITL p95/p99", "KV Wait p95", "SLO %", "Goodput/GPU", "Busy P/D %"],
        [
            ["baseline_1gpu", "1", "25", "607.1 (607.1)", "381.6 / 1037.5", "32.5", "91.1 / 388.4", "0.0 ms", "46.0%", "4.88", "Shared"],
            ["baseline_2gpu", "2", "25", "<b>852.6</b> (426.3)", "172.5 / <b>547.2</b>", "23.9", "25.8 / 126.8", "0.0 ms", "<b>78.0%</b>", "<b>5.71</b>", "Shared"],
            ["split_nccl", "2", "25", "803.4 (401.7)", "<b>102.5</b> / 1058.5", "24.5", "30.5 / <b>43.2</b>", "<b>0.0 ms</b>", "76.0%", "5.22", "47.1 / 89.7"],
            ["split_nccl_bulk", "2", "25", "831.4 (415.7)", "182.7 / 1050.9", "23.4", "26.9 / 46.7", "15.7 ms", "70.0%", "4.88", "48.0 / 90.3"],
            ["split_http", "2", "25", "728.9 (364.5)", "155.2 / 1149.6", "27.0", "46.2 / 147.9", "302.9 ms", "76.0%", "4.88", "47.1 / 84.7"],
            ["split_nccl_sync", "2", "25", "809.2 (404.6)", "151.4 / 1058.4", "23.9", "29.1 / 45.3", "0.0 ms", "76.0%", "5.19", "48.6 / 90.6"],
            ["baseline_1gpu", "1", "50", "815.9 (815.9)", "533.3 / 2054.0", "49.6", "140.7 / 706.1", "0.0 ms", "7.5%", "1.04", "Shared"],
            ["baseline_2gpu", "2", "50", "1187.1 (593.5)", "427.3 / <b>822.8</b>", "29.9", "29.9 / 299.8", "0.0 ms", "<b>36.5%</b>", "<b>3.70</b>", "Shared"],
            ["split_nccl", "2", "50", "1050.8 (525.4)", "561.3 / 2076.4", "28.7", "36.2 / <b>69.2</b>", "<b>0.0 ms</b>", "32.0%", "2.88", "70.6 / 89.7"],
            ["split_nccl_bulk", "2", "50", "<b>1194.1</b> (597.0)", "774.7 / 2075.6", "23.4", "32.0 / <b>59.2</b>", "14.2 ms", "0.5%", "0.05", "85.0 / 90.9"],
            ["split_http", "2", "50", "1029.2 (514.6)", "571.0 / 2357.7", "34.2", "78.6 / 269.3", "330.2 ms", "25.5%", "2.20", "79.8 / 78.5"],
            ["split_nccl_sync", "2", "50", "1167.6 (583.8)", "571.9 / 2090.2", "27.1", "36.1 / 68.1", "0.0 ms", "26.5%", "2.58", "76.9 / 89.4"],
        ],
        [0.92 * inch, 0.34 * inch, 0.28 * inch, 0.86 * inch, 0.86 * inch, 0.52 * inch, 0.78 * inch, 0.60 * inch, 0.48 * inch, 0.62 * inch, USABLE_W - 6.26 * inch],
        st,
    ))

    # 5. Open-Loop Poisson Goodput
    s.append(KeepTogether([
        Paragraph("5. Open-Loop Poisson Goodput Sweep (TinyLlama-1.1B &amp; Qwen2.5-3B)", st["h1"]),
        scaled_img(os.path.join(R2, "goodput_chart.png"), USABLE_W, max_h=3.20 * inch),
        Paragraph("Figure 4: TinyLlama-1.1B open-loop Poisson sweep (1–16 req/s, 30 s windows). Both 2-GPU systems hold 100% SLO at 16 req/s while baseline_1gpu collapses to 0%.", st["caption"]),
    ]))
    s.append(tbl(
        ["Model &amp; Config", "GPUs", "Rate", "tok/s (/GPU)", "TTFT p50/p95", "TPOT p50", "ITL p95/p99", "KV Wait p95", "SLO %", "Goodput (/GPU)"],
        [
            ["1.1B baseline_1gpu", "1", "12 rps", "622.3 (622.3)", "50.7 / 146.5", "36.0", "94.1 / 209.9", "0.0 ms", "73.1%", "7.46 (7.46)"],
            ["1.1B baseline_1gpu", "1", "16 rps", "845.3 (845.3)", "121.9 / 1069.9", "66.3", "187.2 / 472.0", "0.0 ms", "<b>0.0%</b>", "0.00 (0.00)"],
            ["1.1B baseline_2gpu", "2", "16 rps", "890.7 (445.4)", "42.3 / <b>81.5</b>", "26.1", "55.5 / 94.0", "0.0 ms", "100.0%", "13.91 (6.96)"],
            ["1.1B split_nccl", "2", "16 rps", "<b>897.9</b> (448.9)", "42.1 / 156.7", "<b>25.5</b>", "<b>32.5 / 43.8</b>", "<b>0.0 ms</b>", "<b>100.0%</b>", "<b>13.98 (6.99)</b>"],
            ["1.1B split_http", "2", "16 rps", "866.9 (433.4)", "45.9 / 183.3", "26.5", "35.8 / 60.5", "27.0 ms", "99.8%", "13.76 (6.88)"],
            ["3B baseline_2gpu", "2", "2 rps", "270.9 (135.4)", "83.7 / 118.4", "36.1", "37.0 / 121.4", "0.0 ms", "100.0%", "2.12 (1.06)"],
            ["3B split_nccl", "2", "2 rps", "267.5 (133.7)", "83.7 / <b>113.2</b>", "37.5", "42.4 / <b>46.5</b>", "<b>0.0 ms</b>", "100.0%", "2.08 (1.04)"],
            ["3B baseline_2gpu", "2", "4 rps", "447.6 (223.8)", "87.5 / 119.9", "<b>40.1</b>", "76.0 / 125.5", "0.0 ms", "<b>46.1%</b>", "<b>1.63 (0.81)</b>"],
            ["3B split_nccl", "2", "4 rps", "442.4 (221.2)", "85.0 / 261.1", "42.8", "<b>49.3 / 56.6</b>", "<b>0.0 ms</b>", "14.7%", "0.50 (0.25)"],
            ["3B baseline_2gpu", "2", "8 rps", "864.1 (432.1)", "96.1 / 231.3", "56.7", "133.9 / 315.6", "0.0 ms", "1.0%", "0.06 (0.03)"],
            ["3B split_nccl", "2", "8 rps", "804.1 (402.0)", "109.0 / 485.8", "65.2", "<b>87.5 / 90.6</b>", "<b>0.0 ms</b>", "0.0%", "0.00 (0.00)"],
        ],
        [1.12 * inch, 0.34 * inch, 0.48 * inch, 0.88 * inch, 0.86 * inch, 0.52 * inch, 0.80 * inch, 0.60 * inch, 0.48 * inch, USABLE_W - 6.08 * inch],
        st,
    ))

    # 6. Model Scaling, 3B Workload Geometry & Scheduler Budget Tuning
    s.append(KeepTogether([
        Paragraph("6. Model Scaling (0.5B–3B), Workload Geometry &amp; Scheduler Budget Tuning", st["h1"]),
        scaled_img(os.path.join(FIGS, "2gpu_model_scaling_and_ablation.png"), USABLE_W, max_h=3.45 * inch),
        Paragraph("Figure 5: Mixed-workload scaling at C=25 (A–B) and TinyLlama-1.1B split_nccl scheduler budget ablations (C–D).", st["caption"]),
    ]))
    s.append(KeepTogether([
        scaled_img(os.path.join(FIGS, "2gpu_3b_workloads.png"), USABLE_W, max_h=3.45 * inch),
        Paragraph("Figure 6: Qwen2.5-3B workload geometry (C=25): huge_prompt cuts ITL p99 28.9x under split_nccl, while huge_output exposes 1:1 GPU 0 under-utilization (2.6%).", st["caption"]),
    ]))
    s.append(tbl(
        ["3B Shape / 1.1B Ablation (C=25 unless noted)", "Config (2 GPUs)", "tok/s", "TTFT p50 / p95", "TPOT p50", "ITL p95 / p99", "SLO %", "Goodput/GPU", "Busy P/D %"],
        [
            ["3B Mixed (450w -&gt; 128)", "baseline_2gpu", "568.3", "1020.7 / 1173.4", "35.2", "35.6 / 39.5", "24.0%", "0.53", "Shared"],
            ["3B Mixed (450w -&gt; 128)", "split_nccl", "471.4", "1181.9 / 2277.3", "40.2", "40.9 / 56.2", "2.0%", "0.04", "32.8 / 96.2"],
            ["3B Huge Prompt (1600w -&gt; 32)", "baseline_2gpu", "150.1", "2222.3 / 4025.3", "88.4", "44.1 / <b>2151.9</b>", "0.0%", "0.00", "Shared"],
            ["3B Huge Prompt (1600w -&gt; 32)", "split_nccl", "96.7", "6155.5 / 7485.7", "<b>40.2</b>", "47.7 / <b>74.4</b>", "2.0%", "0.03", "92.6 / 96.3"],
            ["3B Huge Output (64w -&gt; 384)", "baseline_2gpu", "730.1", "196.6 / 217.5", "33.4", "35.1 / 36.0", "100.0%", "0.95", "Shared"],
            ["3B Huge Output (64w -&gt; 384)", "split_nccl", "659.8", "375.1 / 388.8", "36.9", "38.2 / 41.2", "6.0%", "0.05", "<b>2.6</b> / 96.3"],
            ["0.5B Mixed (C=50)", "baseline_2gpu", "1914.5", "284.7 / 407.2", "23.1", "23.9 / 34.7", "60.0%", "4.49", "Shared"],
            ["0.5B Mixed (C=50)", "split_nccl", "1753.3", "<b>163.2</b> / 709.0", "26.0", "32.8 / 40.8", "<b>82.0%</b>", "<b>5.62</b>", "22.6 / 90.4"],
            ["1.1B Budget (C=50)", "baseline_2gpu (8192/64)", "1187.1", "427.3 / 822.8", "29.9", "29.9 / 299.8", "36.5%", "3.70", "Shared"],
            ["1.1B Budget (C=50)", "<b>split_nccl (2048/64)</b>", "<b>1289.7</b>", "<b>332.2</b> / 1570.8", "<b>28.0</b>", "36.0 / <b>51.6</b>", "<b>57.5%</b>", "<b>6.36</b>", "83.3 / 86.0"],
            ["1.1B Budget (C=50)", "split_nccl (16384/64)", "1150.6", "736.3 / 2123.1", "24.8", "33.5 / 72.0", "12.0%", "1.19", "82.5 / 91.4"],
            ["1.1B Budget (C=50)", "split_nccl (8192/16)", "654.7", "86.0 / 2093.8", "69.6", "31.0 / 2636.7", "0.5%", "0.03", "38.2 / 91.7"],
        ],
        [1.50 * inch, 1.18 * inch, 0.48 * inch, 0.90 * inch, 0.48 * inch, 0.80 * inch, 0.46 * inch, 0.62 * inch, USABLE_W - 6.42 * inch],
        st,
    ))

    # 7. Optimization Roadmap & Conclusions
    s.append(Paragraph("7. Engineering Conclusions &amp; Optimization Roadmap", st["h1"]))
    s.append(tbl(
        ["Priority &amp; Lever", "Empirical Bottleneck Measured on 2 x L4", "Mechanism &amp; Expected Gain"],
        [
            ["<b>1. Asymmetric P:D Pools</b>", "3B huge_output leaves GPU 0 at 2.6% busy; huge_prompt saturates GPU 0 at 92.6%.", "Scale independent P/D replicas (1P:2D or 2P:1D across 3–4 GPUs) to balance busy %."],
            ["<b>2. CUDA Graphs + Static KV</b>", "0.5B &amp; 1.1B decode pinned to ~17–20 ms/step eager launch floor (17%–45% MBU).", "Replay decode forward in 1 launch (2x–4x lower TPOT/ITL, saturating 300 GB/s bus)."],
            ["<b>3. Bounded Prefill (2048) + Chunking</b>", "8192-tok budget delays TTFT (561 ms at C=50); 2048 flipped Goodput +71.9%.", "Pair 2048-tok budget with Sarathi chunking for 2K–4K+ prompts."],
            ["<b>4. FP8 Weights &amp; KV + Paged KV</b>", "3B hits 70.7% MBU (29.2 ms/step); mixed prefill wastes 19%–40% pad FLOPs.", "Halve weight/KV bytes (1.5x–2x 3B decode tok/s) and eliminate pad waste."],
        ],
        [1.45 * inch, 2.55 * inch, USABLE_W - 4.00 * inch],
        st,
    ))

    # 8. Step-by-Step 2-GPU Reproduction Commands
    s.append(Paragraph("8. Step-by-Step 2-GPU Reproduction Commands", st["h1"]))
    s.append(code_box(
        "# 0. Environment Setup & Correctness Gate\n"
        "cd /home/ubuntu/Disaggregated-prefill-decode && nvidia-smi && nvidia-smi topo -m\n"
        "python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt reportlab pillow\n"
        "export MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0\n"
        "TEST_MODEL=$MODEL TEST_DTYPE=float32 CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/\n"
        "CUDA_VISIBLE_DEVICES=0 python baseline.py --model $MODEL --dtype float32 --port 8000 &\n"
        "python launch_split.py --model $MODEL --dtype float32 --prefill-gpu 0 --decode-gpu 1 --transfer-mode nccl &\n"
        "python verify_correctness.py --concurrency 30 --max-new-tokens 32\n\n"
        "# 1. Phase Physics & Fair 2-GPU Colocated Control (baseline_2gpu)\n"
        "mkdir -p results/2gpu\n"
        "CUDA_VISIBLE_DEVICES=0 python profile_phases.py --model $MODEL --dtype bfloat16 --out results/2gpu/phases_1_1b.json\n"
        "CUDA_VISIBLE_DEVICES=0 python baseline.py --model $MODEL --dtype bfloat16 --port 8000 &\n"
        "CUDA_VISIBLE_DEVICES=1 python baseline.py --model $MODEL --dtype bfloat16 --port 8010 &\n"
        "python baseline_lb.py --backends http://127.0.0.1:8000,http://127.0.0.1:8010 --port 8020 &\n"
        "python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu --num-gpus 2 \\\n"
        "  --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010 --concurrencies 1,10,25,50 --mixed-prompts --out-dir results/2gpu\n"
        "python benchmark.py --url http://127.0.0.1:8020 --label baseline_2gpu --num-gpus 2 --mode poisson --rates 1,2,4,8,12,16 \\\n"
        "  --stats-urls http://127.0.0.1:8000,http://127.0.0.1:8010 --mixed-prompts --out-dir results/2gpu\n\n"
        "# 2. 2-GPU Disaggregated Split (Layer-wise NCCL; repeat for --no-layerwise, http, --max-prefill-tokens 2048)\n"
        "python launch_split.py --model $MODEL --dtype bfloat16 --prefill-gpu 0 --decode-gpu 1 --transfer-mode nccl \\\n"
        "  --max-prefill-tokens 2048 --max-batch-size 64 &\n"
        "python benchmark.py --url http://127.0.0.1:8003 --label split_nccl --num-gpus 2 \\\n"
        "  --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002 --concurrencies 1,10,25,50 --mixed-prompts --out-dir results/2gpu\n"
        "python benchmark.py --url http://127.0.0.1:8003 --label split_nccl --num-gpus 2 --mode poisson --rates 1,2,4,8,12,16 \\\n"
        "  --stats-urls http://127.0.0.1:8001,http://127.0.0.1:8002 --mixed-prompts --out-dir results/2gpu\n"
        "python plot_results.py --input-glob 'results/2gpu/*_poisson.json' --chart-out results/2gpu/goodput_chart.png --table-out results/2gpu/goodput_table.md",
        st,
    ))

    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Built {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")


if __name__ == "__main__":
    build()
