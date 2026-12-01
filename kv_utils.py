"""Shared inference engine: model loading, batched prefill, persistent decode batch,
KV packing/transfer helpers, MFU/MBU accounting, and SSE helpers.

Used by baseline.py (colocated) and prefill_worker.py / decode_worker.py (disaggregated),
so both sides of the comparison run the exact same kernels.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ----------------------------------------------------------------------------------------------
# Device / dtype / model loading
# ----------------------------------------------------------------------------------------------

_DTYPES = {
    "float16": torch.float16, "fp16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float32": torch.float32, "fp32": torch.float32,
}


def resolve_dtype(dtype_name: str) -> torch.dtype:
    key = dtype_name.lower().replace("torch.", "")
    if key not in _DTYPES:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from {list(_DTYPES)}")
    return _DTYPES[key]


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def resolve_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def dist_backend(device: torch.device) -> str:
    """NCCL on GPU; gloo lets the same P2P transfer code run on CPU for development."""
    return "nccl" if device.type == "cuda" else "gloo"


def load_model_and_tokenizer(model_name: str, dtype_str: str, device: torch.device):
    dtype = resolve_dtype(dtype_str)
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    attn_impl = os.getenv("ATTN_IMPL", "sdpa")
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # renamed in 4.56
    model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation=attn_impl, **{dtype_kw: dtype})
    model.to(device)
    model.eval()

    with torch.inference_mode():
        dummy = torch.tensor([[tokenizer.bos_token_id or 1] * 8], dtype=torch.long, device=device)
        model(input_ids=dummy, use_cache=True)
        sync_device(device)
    return model, tokenizer


def _logits_to_keep_kwargs(model) -> dict:
    """Ask HF to compute lm_head only for the last position (saves V x S x d FLOPs in prefill)."""
    params = inspect.signature(model.forward).parameters
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": 1}
    return {}


def _cache_kw(model) -> str:
    """transformers>=5.2x renamed `past_key_values` -> `cache`."""
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _out_cache(out) -> Any:
    return out["cache"] if "cache" in out else out.past_key_values


def get_decoder_layers(model: Any) -> list[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    return []


# ----------------------------------------------------------------------------------------------
# Model spec + hardware peaks (for MFU / MBU)
# ----------------------------------------------------------------------------------------------

# (dense BF16/FP16 tensor FLOP/s, HBM bytes/s). Approximate vendor numbers; override with
# PEAK_TFLOPS / PEAK_MEM_BW_GBS env vars for your exact SKU.
_GPU_PEAKS = [
    ("H100 PCIe", 756e12, 2.0e12),
    ("H100", 989e12, 3.35e12),
    ("A100", 312e12, 2.0e12),
    ("L40S", 362e12, 864e9),
    ("L4", 121e12, 300e9),
]


def hardware_peaks(device: torch.device) -> tuple[float | None, float | None, str]:
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    flops = bw = None
    for key, f, b in _GPU_PEAKS:
        if key in name:
            flops, bw = f, b
            break
    if os.getenv("PEAK_TFLOPS"):
        flops = float(os.environ["PEAK_TFLOPS"]) * 1e12
    if os.getenv("PEAK_MEM_BW_GBS"):
        bw = float(os.environ["PEAK_MEM_BW_GBS"]) * 1e9
    return flops, bw, name


@dataclass
class ModelSpec:
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    n_params: int
    n_params_body: int          # params touched by every token (excludes embedding + lm_head)
    weight_bytes_per_step: int  # bytes streamed from HBM per decode step (body + lm_head)
    elem_size: int
    dtype: torch.dtype

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.elem_size

    @property
    def attn_dim(self) -> int:
        return self.n_heads * self.head_dim

    def prefill_flops(self, prompt_len: int) -> float:
        """Useful FLOPs for one prompt: dense matmuls + causal attention + one lm_head row."""
        dense = 2 * self.n_params_body * prompt_len
        attn = 2 * self.n_layers * prompt_len * prompt_len * self.attn_dim  # causal QK^T + AV
        head = 2 * self.vocab * self.hidden
        return float(dense + attn + head)

    def decode_flops(self, ctx_len: int) -> float:
        return float(2 * self.n_params_body + 2 * self.vocab * self.hidden + 4 * self.n_layers * ctx_len * self.attn_dim)


def model_spec(model) -> ModelSpec:
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    p = next(model.parameters())
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    tied = emb.data_ptr() == head.data_ptr()
    n_params = sum(t.numel() for t in model.parameters())
    n_body = n_params - emb.numel() - (0 if tied else head.numel())
    return ModelSpec(
        n_layers=cfg.num_hidden_layers,
        hidden=cfg.hidden_size,
        n_heads=n_heads,
        n_kv_heads=getattr(cfg, "num_key_value_heads", n_heads),
        head_dim=head_dim,
        vocab=cfg.vocab_size,
        n_params=n_params,
        n_params_body=n_body,
        weight_bytes_per_step=(n_body + head.numel()) * p.element_size(),
        elem_size=p.element_size(),
        dtype=p.dtype,
    )


@dataclass
class PhaseStats:
    """Thread-safe counters for one phase (prefill or decode) on one GPU."""
    name: str
    busy_s: float = 0.0
    calls: int = 0
    seqs: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    flops: float = 0.0
    bytes: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, busy_s: float, seqs: int, real_tokens: int, padded_tokens: int, flops: float, nbytes: float) -> None:
        with self._lock:
            self.busy_s += busy_s
            self.calls += 1
            self.seqs += seqs
            self.real_tokens += real_tokens
            self.padded_tokens += padded_tokens
            self.flops += flops
            self.bytes += nbytes

    def reset(self) -> None:
        with self._lock:
            self.busy_s = self.flops = self.bytes = 0.0
            self.calls = self.seqs = self.real_tokens = self.padded_tokens = 0

    def snapshot(self, peak_flops: float | None, peak_bw: float | None) -> dict:
        with self._lock:
            busy = self.busy_s
            out = {
                "busy_s": busy,
                "calls": self.calls,
                "avg_batch": self.seqs / self.calls if self.calls else 0.0,
                "real_tokens": self.real_tokens,
                "padding_waste_pct": 100.0 * (1 - self.real_tokens / self.padded_tokens) if self.padded_tokens else 0.0,
                "achieved_tflops": self.flops / busy / 1e12 if busy else 0.0,
                "achieved_gbs": self.bytes / busy / 1e9 if busy else 0.0,
                "flops": self.flops,
                "bytes": self.bytes,
            }
        out["mfu_busy_pct"] = 100.0 * out["achieved_tflops"] * 1e12 / peak_flops if peak_flops else None
        out["mbu_busy_pct"] = 100.0 * out["achieved_gbs"] * 1e9 / peak_bw if peak_bw else None
        return out


class StatsBoard:
    """Per-process stats: wall-clock window + per-phase counters. Exposed via GET /stats."""

    def __init__(self, device: torch.device, phases: list[str]):
        self.peak_flops, self.peak_bw, self.gpu_name = hardware_peaks(device)
        self.phases = {p: PhaseStats(p) for p in phases}
        self.extra: dict[str, float] = {}
        self.t0 = time.perf_counter()

    def reset(self) -> None:
        for p in self.phases.values():
            p.reset()
        self.extra.clear()
        self.t0 = time.perf_counter()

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


# ----------------------------------------------------------------------------------------------
# KV cache helpers (portable across transformers 4.4x .. 5.x)
# ----------------------------------------------------------------------------------------------

KVPairs = list[tuple[torch.Tensor, torch.Tensor]]


def extract_kv_pairs(past_key_values: Any) -> KVPairs:
    if hasattr(past_key_values, "layers"):
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    if hasattr(past_key_values, "to_legacy_cache"):
        return [(k, v) for k, v in past_key_values.to_legacy_cache()]
    return [(item[0], item[1]) for item in past_key_values]


def get_layer_kv(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    return extract_kv_pairs(cache)[layer_idx]


def cache_from_pairs(pairs: KVPairs) -> DynamicCache:
    """Build a DynamicCache that *aliases* the given tensors (no copy).

    transformers>=4.56 `DynamicLayer.update` on an empty layer does cat([empty, k]) = full copy,
    so we initialise with zero-length slices and then assign the tensors directly.
    """
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        if hasattr(cache, "layers"):
            cache.update(k[..., :0, :], v[..., :0, :], i)
        else:
            cache.update(k, v, i)  # legacy API appends without copying
    if hasattr(cache, "layers"):
        for layer, (k, v) in zip(cache.layers, pairs):
            layer.keys, layer.values = k, v
    return cache


# ----------------------------------------------------------------------------------------------
# Sampling (vectorised: one host sync per step, not one per request)
# ----------------------------------------------------------------------------------------------

def sample_tokens(last_logits: torch.Tensor, temperatures: torch.Tensor) -> list[int]:
    """last_logits [B, V], temperatures [B] (float, on same device). Greedy where temp<=0."""
    greedy = torch.argmax(last_logits, dim=-1)
    if bool((temperatures > 0).any()):
        t = temperatures.clamp_min(1e-5).unsqueeze(-1).to(last_logits.dtype)
        probs = torch.softmax((last_logits / t).float(), dim=-1)
        sampled = torch.multinomial(probs, 1).squeeze(-1)
        greedy = torch.where(temperatures > 0, sampled, greedy)
    return greedy.tolist()


# ----------------------------------------------------------------------------------------------
# Batched prefill
# ----------------------------------------------------------------------------------------------

@dataclass
class PrefillBatchResult:
    first_tokens: list[int]
    lens: list[int]             # real prompt length per request
    pads: list[int]             # left-pad per request (S_pad - len)
    kv: KVPairs                 # per layer (K, V) of shape [B, H_kv, S_pad, D]  (left padded)
    busy_s: float
    flops: float

    def request_kv(self, b: int) -> KVPairs:
        """Unpadded views [1, H_kv, len_b, D] for request b (no copy)."""
        p = self.pads[b]
        return [(k[b : b + 1, :, p:], v[b : b + 1, :, p:]) for k, v in self.kv]


def run_batched_prefill(
    model,
    spec: ModelSpec,
    prompt_ids: list[list[int]],
    temperatures: list[float],
    pad_id: int,
    device: torch.device,
    layer_hook=None,
) -> PrefillBatchResult:
    """One forward pass over a left-padded batch of prompts.

    layer_hook(cache, layer_idx) is called after every decoder layer (used for layer-wise
    pipelined KV transfer).
    """
    t0 = time.perf_counter()
    lens = [len(x) for x in prompt_ids]
    s_pad = max(lens)
    pads = [s_pad - n for n in lens]
    bsz = len(prompt_ids)

    ids = torch.full((bsz, s_pad), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, s_pad), dtype=torch.long)
    for b, x in enumerate(prompt_ids):
        ids[b, pads[b]:] = torch.tensor(x, dtype=torch.long)
        mask[b, pads[b]:] = 1
    ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)

    cache = DynamicCache()
    handles = []
    if layer_hook is not None:
        for idx, layer in enumerate(get_decoder_layers(model)):
            handles.append(layer.register_forward_hook(lambda _m, _i, _o, idx=idx: layer_hook(cache, idx)))
    try:
        with torch.inference_mode():
            kwargs = {} if bsz == 1 else {"attention_mask": mask, "position_ids": pos}
            kwargs[_cache_kw(model)] = cache
            out = model(input_ids=ids, use_cache=True, **kwargs, **_logits_to_keep_kwargs(model))
            temps = torch.tensor(temperatures, device=device, dtype=torch.float32)
            first = sample_tokens(out.logits[:, -1, :], temps)  # .tolist() syncs
    finally:
        for h in handles:
            h.remove()

    busy = time.perf_counter() - t0
    flops = sum(spec.prefill_flops(n) for n in lens)
    return PrefillBatchResult(first, lens, pads, extract_kv_pairs(cache), busy, flops)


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


# ----------------------------------------------------------------------------------------------
# Persistent continuous decode batch
# ----------------------------------------------------------------------------------------------

class DecodeBatch:
    """Continuous (iteration-level) batching with a persistent left-padded KV cache.

    The batched cache is only rebuilt when requests join or leave. Steady-state steps
    do a single forward with zero Python-side KV copies (the old implementation re-padded
    and re-sliced the entire KV cache for every token).
    """

    def __init__(self, model, spec: ModelSpec, device: torch.device):
        self.model, self.spec, self.device = model, spec, device
        self.slots: list[dict] = []
        self.cache: DynamicCache | None = None
        self.lens = torch.zeros(0, dtype=torch.long, device=device)
        self.cur = torch.zeros(0, dtype=torch.long, device=device)
        self.temps = torch.zeros(0, dtype=torch.float32, device=device)
        self._cache_kw = _cache_kw(model)

    def __len__(self) -> int:
        return len(self.slots)

    @property
    def width(self) -> int:
        if self.cache is None:
            return 0
        return get_layer_kv(self.cache, 0)[0].shape[-2]

    def add(self, items: list[dict]) -> None:
        """items: dicts with kv_pairs ([1,H,S,D] per layer), seq_len, cur_token, temperature, + metadata."""
        if not items:
            return
        old = extract_kv_pairs(self.cache) if self.cache is not None else None
        t_old = self.width
        t_new = max([t_old] + [it["seq_len"] for it in items])
        merged: KVPairs = []
        for layer in range(self.spec.n_layers):
            ks, vs = [], []
            if old is not None:
                k, v = old[layer]
                ks.append(F.pad(k, (0, 0, t_new - t_old, 0)) if t_new > t_old else k)
                vs.append(F.pad(v, (0, 0, t_new - t_old, 0)) if t_new > t_old else v)
            for it in items:
                k, v = it["kv_pairs"][layer]
                k, v = k.to(self.device), v.to(self.device)
                pad = t_new - k.shape[-2]
                ks.append(F.pad(k, (0, 0, pad, 0)) if pad else k)
                vs.append(F.pad(v, (0, 0, pad, 0)) if pad else v)
            merged.append((torch.cat(ks, 0), torch.cat(vs, 0)))
        for it in items:
            it.pop("kv_pairs", None)  # release transfer buffers
        self.cache = cache_from_pairs(merged)
        dev = self.device
        self.lens = torch.cat([self.lens, torch.tensor([it["seq_len"] for it in items], dtype=torch.long, device=dev)])
        self.cur = torch.cat([self.cur, torch.tensor([it["cur_token"] for it in items], dtype=torch.long, device=dev)])
        self.temps = torch.cat([self.temps, torch.tensor([it["temperature"] for it in items], dtype=torch.float32, device=dev)])
        self.slots.extend(items)

    def remove(self, finished: list[int]) -> None:
        if not finished:
            return
        done = set(finished)
        keep = [i for i in range(len(self.slots)) if i not in done]
        self.slots = [self.slots[i] for i in keep]
        if not keep:
            self.cache = None
            self.lens = self.lens[:0]
            self.cur = self.cur[:0]
            self.temps = self.temps[:0]
            return
        idx = torch.tensor(keep, dtype=torch.long, device=self.device)
        self.lens, self.cur, self.temps = self.lens[idx], self.cur[idx], self.temps[idx]
        new_w = int(self.lens.max().item())
        trim = self.width - new_w  # drop leading columns that are now padding for every row
        pairs = [(k.index_select(0, idx)[:, :, trim:], v.index_select(0, idx)[:, :, trim:])
                 for k, v in extract_kv_pairs(self.cache)]
        self.cache = cache_from_pairs(pairs)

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
        ctx = self.lens.tolist()
        self.lens = self.lens + 1
        self.cur = torch.tensor(toks, dtype=torch.long, device=self.device)
        busy = time.perf_counter() - t0
        flops = sum(self.spec.decode_flops(c) for c in ctx)
        nbytes = self.spec.weight_bytes_per_step + bsz * (w + 1) * self.spec.kv_bytes_per_token
        return toks, busy, flops, nbytes


# ----------------------------------------------------------------------------------------------
# KV transfer packing: one flat contiguous buffer per prefill batch
# ----------------------------------------------------------------------------------------------

def pack_batch_flat(res: PrefillBatchResult, keep: list[int]) -> tuple[torch.Tensor, list[dict]]:
    """Pack unpadded KV of requests `keep` into one flat 1-D tensor.

    Per-request layout: [L, 2, 1, H_kv, S_i, D]. Returns (flat, entries[{offset, numel, seq_len}]).
    """
    chunks, entries, off = [], [], 0
    for b in keep:
        per_req = torch.stack([torch.stack([k, v], 0) for k, v in res.request_kv(b)], 0)
        flat = per_req.reshape(-1)
        chunks.append(flat)
        entries.append({"offset": off, "numel": flat.numel(), "seq_len": res.lens[b]})
        off += flat.numel()
    return torch.cat(chunks) if chunks else torch.empty(0), entries


def unpack_flat_entry(flat: torch.Tensor, entry: dict, n_layers: int, n_kv_heads: int, head_dim: int) -> KVPairs:
    x = flat[entry["offset"] : entry["offset"] + entry["numel"]]
    x = x.view(n_layers, 2, 1, n_kv_heads, entry["seq_len"], head_dim)
    return [(x[l, 0], x[l, 1]) for l in range(n_layers)]


def tensor_to_bytes(t: torch.Tensor, stream: Any = None, ready_event: Any = None) -> bytes:
    """GPU -> pinned host on a side stream (does not block the compute stream)."""
    t = t.contiguous()
    if t.device.type == "cuda":
        host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        with torch.cuda.stream(stream):
            if ready_event is not None:
                stream.wait_event(ready_event)
            t.record_stream(stream)
            host.copy_(t, non_blocking=True)
        stream.synchronize()
        t = host
    return t.view(torch.uint8).numpy().tobytes()


def bytes_to_tensor(payload: bytes, dtype: torch.dtype, device: torch.device, stream: Any = None) -> torch.Tensor:
    """Host bytes -> device tensor via pinned buffer + side stream (does not stall decode)."""
    host = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    if device.type != "cuda":
        return host.view(dtype)
    pinned = torch.empty_like(host, pin_memory=True)
    pinned.copy_(host)
    with torch.cuda.stream(stream):
        dev = pinned.to(device, non_blocking=True)
    stream.synchronize()
    dev.record_stream(torch.cuda.current_stream(device))
    return dev.view(dtype)


def sse_event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"
