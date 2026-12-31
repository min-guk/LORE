"""Paper reproduction checks for storage layout, planner and DMA ordering."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement, product
from types import SimpleNamespace

import pytest
import torch

from lore.core import kv_store
from lore.vllm.hybrid_io import Payload, cake_path, pack_cake
from lore.vllm.hybrid_plan import Hit, cacheflow
from lore.vllm.hybrid_profile import encoder_charge


def store(root, tokens=592):
    x = (
        torch.arange(4 * 2 * tokens * 4 * 128, dtype=torch.int64)
        .short()
        .view(torch.bfloat16)
        .reshape(4, 2, tokens, 4, 128)
    )
    key, _ = kv_store.dump_kv_tensor(
        torch, x, list(range(tokens)), str(root), "probe", codec_name="bf16"
    )
    path = root / key
    pack_cake(path)
    return x, path


def test_contiguous_reverse_partial(tmp_path):
    x, p = store(tmp_path)
    s = torch.empty(1 << 21, dtype=torch.uint8)
    for fetch in (128, 0):
        f = Payload(p, (4, 4, 128), 592, fetch)
        for hi in range(592, 32, -128):
            lo = max(32, hi - 128)
            for first, last in [(0, 4)] if fetch else [(0, 4), (2, 3)]:
                y, calls, n = f.read(s, lo, hi, first, last)
                assert torch.equal(y.view(torch.int16), x[first:last, :, lo:hi].view(torch.int16))
                assert n >= y.numel() * 2
                if fetch:
                    assert calls == 1
        f.close()
    dest = cake_path(p)
    with dest.open("r+b") as file:
        file.truncate(dest.stat().st_size - 1)
    with pytest.raises(ValueError):
        Payload(p, (4, 4, 128), 592, 128)


@pytest.mark.parametrize("cost", [0.0, 0.2, 1.0, 5.0, 40.0])
def test_charge_media_once_at_largest_cut(cost):
    hits = [Hit("a", "", (), 0, 80, 2), Hit("b", "", (), 16, 112, 3)]
    compute = lambda end, lo: 0.01 * (end - lo) + 0.0001 * (end**2 - lo**2)
    enc = lambda h, e: cost * int(e >= 48) + cost / 2 * int(e >= 95)
    choices = [combinations_with_replacement(h.boundaries(32)[::-1], 3) for h in hits]

    def score(rows):
        fixed = sum(compute(h.end + h.suffix, h.end) for h in hits)
        gpu = fixed + sum(
            enc(h, row[0]) + sum(compute(e, h.start) for e in row) / 3 for row, h in zip(rows, hits)
        )
        io = fixed / 3 + sum(sum(h.end - e for e in row) for row, h in zip(rows, hits)) * 0.006
        return max(gpu, io)

    result = cacheflow(hits, 3, 32, 6, 1000, compute, encoder_seconds=enc)
    assert score(result) == pytest.approx(min(map(score, product(*choices))))


def test_mm_intersection_prices_whole_image():
    span = SimpleNamespace(offset=100, length=4096, get_embeds_indices_in_range=lambda a, b: (a, b))
    f = SimpleNamespace(mm_position=span, modality="image", identifier="img")
    assert encoder_charge([f], 0, 100, lambda m, n: n) == 0
    assert encoder_charge([f, f], 16, 101, lambda m, n: n) == 4096


@pytest.mark.skipif(not torch.cuda.is_available(), reason="H100 integration")
@pytest.mark.parametrize("policy", ["cake", "cacheflow"])
def test_async_restore_bits_and_slot_reuse(tmp_path, policy):
    from lore.vllm.hybrid_transfer import Transfer

    x, p = store(tmp_path)
    h = Hit("a", str(p), tuple(reversed(range(37))), 16, 592, 16)
    device = torch.device("cuda", 0)
    caches = {
        n: torch.zeros(2, 40, 16, 4, 128, device=device, dtype=torch.bfloat16) for n in range(4)
    }
    c = SimpleNamespace(
        caches=caches,
        names=list(caches),
        block=16,
        device=device,
        fetch_chunk=128,
        geometry=(4, 4, 128),
        policy=policy,
        verify=True,
        host_budget=128 << 20,
        pages={h.request: torch.tensor(h.pages, device=device)},
        record={"loaded_layer_tokens": 0, "verified_layer_tokens": 0, "dma_bytes": 0},
    )
    t = Transfer(c)
    try:
        for rep in range(2):
            t.start([h])
            with ThreadPoolExecutor(max_workers=4) as pool:
                if policy == "cake":

                    def read():
                        for hi in range(h.end, h.start, -128):
                            lo = max(hi - 128, h.start)
                            value = t.read(h, lo, hi)
                            skip = 16 if hi == 592 else 0
                            t.install(h, lo + skip, hi, value[:, :, skip:])
                            t.release(value)

                    pool.submit(read).result()
                else:
                    jobs = [pool.submit(t.restore, h, 32, i, i + 1) for i in range(4)]
                    for f in jobs:
                        torch.cuda.current_stream().wait_event(f.result())
            t.fence()
            t.finish()
            for i, cache in caches.items():
                copied = cache.index_select(1, c.pages["a"]).flatten(1, 2)
                assert torch.equal(
                    copied[:, 32:448].view(torch.int16).cpu(), x[i, :, 32:448].view(torch.int16)
                )
            assert c.record["verified_layer_tokens"] == c.record["loaded_layer_tokens"] > 0
    finally:
        t.shutdown()


def test_rotate_scratch_after_cacheflow(tmp_path, monkeypatch):
    import json

    from benchmarks.hybrid_compact import rotate_scratch_store
    from benchmarks.run_hybrid import save
    from lore.vllm.hybrid_io import raw_layout

    roots = [tmp_path / "0", tmp_path / "1"]
    fingerprint = "a" * 64
    shards = [p / fingerprint / "bf16" for p in roots]
    for p in shards:
        p.mkdir(parents=True)
    index = roots[0] / "index" / fingerprint / "bf16"
    index.mkdir(parents=True)
    monkeypatch.setenv("LORE_KV_SHARD_DIRS", ":".join(map(str, shards)))
    tokens = 256
    kv = (
        torch.arange(4 * 2 * tokens * 2 * 16)
        .short()
        .view(torch.bfloat16)
        .reshape(4, 2, tokens, 2, 16)
    )
    keys = [
        kv_store.dump_kv_tensor(
            torch,
            kv,
            list(range(offset, tokens + offset)),
            str(index),
            "compact",
            codec_name="bf16",
        )[0]
        for offset in (0, 3)
    ]
    out = tmp_path / "job"
    header = out / "materialize" / "store.json"
    save(
        header,
        {
            "profile_sha256": fingerprint,
            "files": 2,
            "elapsed_s": 0,
            "rate": {"audit_originals": [keys[0]]},
        },
    )
    rotate_scratch_store(roots, out)
    assert json.loads(header.read_text())["rate"] == json.loads((index / ".rate.json").read_text())
    with (index / keys[0]).open("rb") as raw:
        assert raw_layout(raw) == (tokens, (4, 2, 16))
    assert (index / keys[1]).samefile(cake_path(index / keys[1]))
    for key in keys:
        payload = Payload(index / key, (4, 2, 16), tokens, 128)
        try:
            actual, _, _ = payload.read(
                torch.empty(kv.numel() * 2, dtype=torch.uint8), 128, 256, 0, 4
            )
            assert torch.equal(actual.view(torch.int16), kv[:, :, 128:].view(torch.int16))
        finally:
            payload.close()
