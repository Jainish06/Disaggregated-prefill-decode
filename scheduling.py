"""Scheduling helpers shared by baseline.py and decode_worker.py (identical decode path on both sides)."""

from __future__ import annotations

import asyncio
import time

from kv_utils import DecodeBatch, StatsBoard


async def admit(batch: DecodeBatch, waiting: list[dict], max_batch: int, stats: StatsBoard) -> None:
    items = []
    while waiting and len(batch) + len(items) < max_batch:
        items.append(waiting.pop(0))
    if items:
        t0 = time.perf_counter()
        await asyncio.to_thread(batch.add, items)
        stats.extra["batch_rebuild_s"] = stats.extra.get("batch_rebuild_s", 0.0) + time.perf_counter() - t0


async def decode_iteration(batch: DecodeBatch, eos_id: int | None, stats: StatsBoard) -> None:
    """Run one continuous-batching decode step and push tokens to each slot's out_queue."""
    toks, busy, flops, nbytes = await asyncio.to_thread(batch.step)
    bsz = len(toks)
    stats.phases["decode"].add(busy, bsz, bsz, bsz, flops, nbytes)

    finished = []
    for i, (slot, tok) in enumerate(zip(batch.slots, toks)):
        step_idx = slot["step"]
        slot["step"] = step_idx + 1
        is_last = tok == eos_id or slot["step"] >= slot["max_new_tokens"] or slot.get("cancelled", False)
        slot["out_queue"].put_nowait({"token_id": tok, "step": step_idx, "is_last": is_last})
        if is_last:
            finished.append(i)
    if finished:
        t0 = time.perf_counter()
        await asyncio.to_thread(batch.remove, finished)
        stats.extra["batch_rebuild_s"] = stats.extra.get("batch_rebuild_s", 0.0) + time.perf_counter() - t0


def fail_all(slots: list[dict], exc: Exception) -> None:
    for s in slots:
        q = s.get("out_queue")
        if q is not None:
            q.put_nowait({"error": str(exc), "is_last": True})
        fut = s.get("future")
        if fut is not None and not fut.done():
            fut.set_exception(exc)
