"""CPU/GPU correctness tests for the shared engine.

Run: TEST_MODEL=<hf id or local path> python -m pytest -q tests/   (or python tests/test_engine.py)
Checks that batching (left padding, persistent decode batch, joins/leaves) does not change
greedy outputs vs. plain single-sequence HF generation.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kv_utils import (  # noqa: E402
    DecodeBatch, load_model_and_tokenizer, model_spec, pack_batch_flat, resolve_device,
    run_batched_prefill, unpack_flat_entry,
)

MODEL = os.getenv("TEST_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
DEVICE = resolve_device(os.getenv("TEST_DEVICE"))
DTYPE = os.getenv("TEST_DTYPE", "float32")
model, tok = load_model_and_tokenizer(MODEL, DTYPE, DEVICE)
spec = model_spec(model)
PROMPTS = [
    "prefill and decode",
    "Large language models generate text in two distinct phases prefill and decode. " * 3,
    "models generate text",
    "Large language models generate text in two distinct phases " * 6,
]
IDS = [tok(p)["input_ids"] for p in PROMPTS]


def reference_greedy(ids, n):
    with torch.inference_mode():
        out = model.generate(torch.tensor([ids], device=DEVICE), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=DEVICE),
                             max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=None)
    return out[0, len(ids):].tolist()


def test_batched_prefill_matches_single():
    batched = run_batched_prefill(model, spec, IDS, [0.0] * len(IDS), tok.pad_token_id, DEVICE)
    for b, ids in enumerate(IDS):
        single = run_batched_prefill(model, spec, [ids], [0.0], tok.pad_token_id, DEVICE)
        assert batched.first_tokens[b] == single.first_tokens[0]
        for (kb, vb), (ks, vs) in zip(batched.request_kv(b), single.request_kv(0)):
            assert torch.isfinite(kb).all() and torch.isfinite(vb).all()
            torch.testing.assert_close(kb, ks, atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(vb, vs, atol=1e-3, rtol=1e-3)


def test_flat_pack_roundtrip():
    res = run_batched_prefill(model, spec, IDS, [0.0] * len(IDS), tok.pad_token_id, DEVICE)
    flat, entries = pack_batch_flat(res, list(range(len(IDS))))
    for b, e in enumerate(entries):
        got = unpack_flat_entry(flat, e, spec.n_layers, spec.n_kv_heads, spec.head_dim)
        for (k1, v1), (k2, v2) in zip(got, res.request_kv(b)):
            assert torch.equal(k1, k2) and torch.equal(v1, v2)


def test_decode_batch_matches_generate_with_joins_and_leaves():
    n_new = [12, 5, 9, 7]
    refs = [reference_greedy(ids, n) for ids, n in zip(IDS, n_new)]
    res = run_batched_prefill(model, spec, IDS, [0.0] * len(IDS), tok.pad_token_id, DEVICE)
    outs = {b: [res.first_tokens[b]] for b in range(len(IDS))}
    items = [{"rid": b, "kv_pairs": res.request_kv(b), "seq_len": res.lens[b], "cur_token": res.first_tokens[b],
              "temperature": 0.0, "max_new": n_new[b]} for b in range(len(IDS))]
    batch = DecodeBatch(model, spec, DEVICE)
    batch.add(items[:2])          # two start immediately
    pending = items[2:]
    step = 0
    while len(batch) or pending:
        if step in (2, 4) and pending:  # late joins with different lengths
            batch.add([pending.pop(0)])
        if not len(batch):
            batch.add([pending.pop(0)])
        toks, *_ = batch.step()
        finished = []
        for i, (slot, t) in enumerate(zip(batch.slots, toks)):
            outs[slot["rid"]].append(t)
            if len(outs[slot["rid"]]) >= slot["max_new"]:
                finished.append(i)
        batch.remove(finished)
        step += 1
    for b in range(len(IDS)):
        assert outs[b] == refs[b], (b, outs[b], refs[b])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
