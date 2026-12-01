"""Shared configuration for baseline and disaggregated prefill/decode workers."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_name: str = os.getenv("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    dtype: str = os.getenv("MODEL_DTYPE", "float16")  # float16 | bfloat16 | float32

    # Service endpoints
    baseline_host: str = os.getenv("BASELINE_HOST", "127.0.0.1")
    baseline_port: int = int(os.getenv("BASELINE_PORT", "8000"))

    prefill_host: str = os.getenv("PREFILL_HOST", "127.0.0.1")
    prefill_port: int = int(os.getenv("PREFILL_PORT", "8001"))

    decode_host: str = os.getenv("DECODE_HOST", "127.0.0.1")
    decode_port: int = int(os.getenv("DECODE_PORT", "8002"))

    router_host: str = os.getenv("ROUTER_HOST", "127.0.0.1")
    router_port: int = int(os.getenv("ROUTER_PORT", "8003"))

    # KV transfer mode: "http" (raw bytes over HTTP) or "nccl" (torch.distributed P2P; NCCL on GPU, gloo on CPU)
    transfer_mode: str = os.getenv("KV_TRANSFER_MODE", "http")

    # Batching knobs (shared by baseline and split so the comparison is apples-to-apples)
    max_prefill_tokens: int = int(os.getenv("MAX_PREFILL_TOKENS", "8192"))  # padded tokens per prefill batch
    max_prefill_batch: int = int(os.getenv("MAX_PREFILL_BATCH", "32"))
    max_decode_batch: int = int(os.getenv("MAX_DECODE_BATCH", "64"))

    # NCCL rendezvous settings (used when transfer_mode == "nccl")
    nccl_master_addr: str = os.getenv("MASTER_ADDR", "127.0.0.1")
    nccl_master_port: str = os.getenv("MASTER_PORT", "29500")


SETTINGS = Settings()
