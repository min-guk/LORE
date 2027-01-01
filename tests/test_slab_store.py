"""Slab-only publication and direct NVMe staging using the production readers."""
import json
from pathlib import Path

import pytest

from lore.core import kv_store, slab_store


def _build(path):
    src = {"a.qkv": b"a" * 100, "b.qkv": b"b" * 500, "c.qkv": b"c" * 9800}
    for name, data in src.items():
        (path / name).write_bytes(data)
        (path / name.replace(".qkv", ".meta")).write_text(json.dumps({"name": name, "tokens": 16}))
    kv_store.pack_store_slabs(str(path), order="id", max_item_bytes=1024)
    return src


def test_publish_and_stage(tmp_path, monkeypatch):
    src = _build(tmp_path)
    path = tmp_path / slab_store.MANIFEST
    producer = {"engine": "vllm", "revision": "a1", "batch_invariant": True}
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), producer=producer)))
    cloud = {}
    uri = "s3://test/store"

    def aws(region, service, action, *args):
        if service == "s3api":
            return json.dumps([["store/" + k, len(v)] for k, v in cloud.items()])
        source, target = map(str, args[:2])
        if action == "sync":
            for key, value in cloud.items():
                if key.startswith("_slabs/"):
                    (Path(target) / Path(key).name).write_bytes(value)
        elif "--recursive" in args:
            for obj in Path(source).rglob("*"):
                if obj.is_file():
                    cloud[str(obj.relative_to(source))] = obj.read_bytes()
        elif target == "-":
            return cloud["_manifest.json"]
        else:
            assert len(cloud) == 2 and target == uri + "/_manifest.json"
            cloud["_manifest.json"] = Path(source).read_bytes()

    monkeypatch.setattr(slab_store, "_aws", aws)
    report = slab_store.publish(tmp_path, uri, "test")
    assert report["storage_bytes"] == sum(map(len, cloud.values()))
    assert report["payload_bytes"] == sum(map(len, src.values()))
    assert report["object_count"] == 3
    assert all(k.endswith(".qkvpack") or k == "_manifest.json" for k in cloud)
    with pytest.raises(FileExistsError):
        slab_store.publish(tmp_path, uri, "test")
    staged = tmp_path / "nvme"
    slab_store.stage_store(uri, staged, "test")
    assert not list(staged.glob("*.qkv"))
    staged_manifest = json.loads((staged / slab_store.MANIFEST).read_bytes())
    assert slab_store.require_producer(staged_manifest, producer) == producer
    for expected in (dict(producer, revision="b2"), dict(producer, batch_invariant=1),
                     dict(producer, engine="quail")):
        with pytest.raises(ValueError, match="producer"):
            slab_store.require_producer(staged_manifest, expected)
    with pytest.raises(ValueError, match="producer"):
        slab_store.require_producer({}, producer)
    reader = kv_store.LocalSource(staged)
    for name, data in src.items():
        key = reader.name(name[:-4])
        assert reader.exists(key) and reader.size(key) == len(data)
        assert reader.read_bytes(key) == data
        assert reader.read_head(key, 2048) == data[:2048]
        buf = memoryview(bytearray(len(data)))
        assert reader.read_into(key, buf) == len(data)
        assert bytes(buf) == data
        assert reader.read_ranges_into(key, [(0, 2, 3), (11, 3, 0)], buf) == 5
        assert bytes(buf[:5]) == data[11:14] + data[:2]
        with pytest.raises(ValueError):
            reader.read_range_into(key, len(data), 1, buf)
    control = tmp_path / "control"
    slab_store.unpack(staged, control)
    raw = slab_store.read_manifest(control, None)
    assert slab_store.require_producer(raw, producer) == producer
    assert slab_store.require_producer(slab_store.streaming_manifest(raw), producer) == producer
    with pytest.raises(ValueError, match="existing KV"):
        slab_store.unpack(staged, control)
    slab_store.single_record_slabs(control)
    repacked = slab_store.read_manifest(control, None)
    assert slab_store.require_producer(repacked, producer) == producer
    assert all((control / name).read_bytes() == data for name, data in src.items())
    with pytest.raises(RuntimeError):
        kv_store.write_store_manifest(str(staged))
    with pytest.raises(ValueError):
        kv_store.pack_store_slabs(str(staged))
    next((staged / "_slabs").glob("*")).unlink()
    with pytest.raises(IOError):
        kv_store.LocalSource(staged)


def test_legacy_mixed_or_invalid_mapping(tmp_path):
    src = _build(tmp_path)
    path = tmp_path / "_manifest.json"
    m = json.loads(path.read_bytes())
    # Simulate an existing store whose largest record was never packed.
    slab, _, _, _ = m["slabs"].pop("c.qkv")
    (tmp_path / slab).unlink()
    path.write_text(json.dumps(m))
    assert "c.qkv" not in m["slabs"]
    with pytest.raises(ValueError, match="Missing slab"):
        slab_store.inventory(m)
    reader = kv_store.LocalSource(tmp_path)
    assert all(reader.read_bytes(reader.name(k[:-4])) == v for k, v in src.items())
    m["slabs"]["b.qkv"][1] = 0
    with pytest.raises(ValueError, match="Overlapping"):
        slab_store.index(m, require_all=False)


def test_failure_does_not_commit_manifest(tmp_path, monkeypatch):
    _build(tmp_path)
    copies = []
    monkeypatch.setattr(slab_store, "_objects", lambda *args: {})
    monkeypatch.setattr(slab_store, "_copy", lambda region, src, dst, *args: copies.append(dst))
    with pytest.raises(IOError, match="inventory"):
        slab_store.publish(tmp_path, "s3://test/store", "test")
    assert copies == ["s3://test/store/"]

def test_write_through_uploads_one_copy_and_publishes_remote_manifest(tmp_path, monkeypatch):
    import numpy as np

    objects = {}
    def upload(uri, name, *, local_path=None, payload_bytes=None):
        data = Path(local_path).read_bytes() if local_path else payload_bytes
        objects[name] = data
        return len(data)

    monkeypatch.setattr(kv_store, "_upload_dump_object_to_s3", upload)
    monkeypatch.delenv("LORE_KV_LAZY_SLABS", raising=False)
    monkeypatch.delenv("QUAIL_KV_LAZY_SLABS", raising=False)
    uri = "s3://test/write-through"
    kv_store._build_and_persist_lore_dump(
        str(tmp_path), uri, "a", [b"data"], 4,
        np.arange(16, dtype=np.int32), 16, "model", False, False,
    )
    assert objects == {"_slabs/a.qkvpack": b"data"}
    kv_store.write_store_manifest(str(tmp_path), write_through_s3=uri)
    manifest = json.loads(objects["_manifest.json"])
    assert manifest["slab_only"] and manifest["meta"]["a.meta"]["tokens"] == 16
    assert slab_store.inventory(manifest) == {"_slabs/a.qkvpack": 4}
    assert len(objects) == 2
    assert kv_store.LocalSource(tmp_path).read_bytes(str(tmp_path / "a.qkv")) == b"data"


def test_object_per_record_control_never_publishes_originals(tmp_path):
    src = _build(tmp_path)
    info = slab_store.single_record_slabs(tmp_path)
    assert info["layout"] == "single_record_slabs"
    manifest = json.loads((tmp_path / "_manifest.json").read_bytes())
    objs = slab_store.inventory(manifest)
    assert len(objs) == len(src)
    assert all(name.endswith(".qkvpack") for name in objs)
    assert sorted(objs.values()) == sorted(map(len, src.values()))
    slab_store.check_local(tmp_path, manifest)

def test_bf16_protocol_rejects_wrong_dtype_or_encoded_payload(monkeypatch):
    import struct
    import torch

    monkeypatch.setenv("LORE_KV_BF16_ONLY", "1")
    monkeypatch.delenv("LORE_KV_CODEC", raising=False)
    monkeypatch.delenv("QUAIL_KV_CODEC", raising=False)
    assert kv_store.codec() == "bf16e8"
    kv_store.validate_bf16_kv(torch.bfloat16, "bf16e8")
    with pytest.raises(ValueError, match="Expected BF16 KV"):
        kv_store.validate_bf16_kv(torch.float16, "bf16e8")
    with pytest.raises(ValueError, match="lossless BF16"):
        kv_store.validate_bf16_kv(torch.bfloat16, "int4")
    for cid in (0, 3, 4, 5, 1, 2):
        raw = struct.pack("<4sIIIII", b"QKV1", 16, 1, 1, 1, cid).ljust(64, bytes(1))
        if cid in (1, 2):
            with pytest.raises(ValueError, match="BF16 KV payload"):
                kv_store.parse_header(raw)
        else:
            assert kv_store.parse_header(raw)[5] == cid


def test_same_size_slabs_from_another_engine_are_not_reused(tmp_path, monkeypatch):
    _build(tmp_path)
    path = tmp_path / slab_store.MANIFEST
    remote = json.loads(path.read_bytes())
    remote["producer"] = {"engine": "vllm"}
    monkeypatch.setattr(slab_store, "_aws", lambda *args: json.dumps(remote).encode())
    with pytest.raises(FileExistsError):
        slab_store.stage_store("s3://test/prefix", tmp_path, "test")


def test_prefix_identity_and_position_are_independent_of_matching_byte_lengths():
    manifest = dict(files={"a.qkv": 120, "b.qkv": 120, "c.qkv": 120}, meta={
        "a.meta": dict(name="a.qkv", tokens=16, b16="parent"),
        "b.meta": dict(name="b.qkv", tokens=16, b16="other"),
        "c.meta": dict(name="c.qkv", tokens=32, b16="end", start_tok=16,
                       parent_b16="parent", b16_chain=["parent", "end"]),
    })
    slab_store.index(manifest, require_all=False)
    for edit in ({"name": "b.qkv"}, {"start_tok": 15}, {"seg_tokens": 17},
                 {"bytes": 121}, {"parent_b16": "other"}, {"b16": "wrong"},
                 {"b16_chain": ["other", "end"]}, {"b16_chain": []}):
        bad = dict(manifest, meta={**manifest["meta"], "c.meta": dict(manifest["meta"]["c.meta"], **edit)})
        with pytest.raises(ValueError):
            slab_store.index(bad, require_all=False)
    manifest["meta"]["a.meta"]["tokens"] = 32
    with pytest.raises(ValueError, match="Missing KV parent"):
        slab_store.index(manifest, require_all=False)


def test_slab_writer_never_excludes_large_records(tmp_path):
    src = _build(tmp_path)
    manifest = json.loads((tmp_path / "_manifest.json").read_bytes())
    assert manifest["slabs"].keys() == src.keys()
    info = kv_store.pack_store_slabs(str(tmp_path), max_item_bytes=1, order="id", slab_only=True)
    assert info["packed_qkv_files"] == info["num_slabs"] == len(src)
    assert info["direct_large_files"] == 0
    sealed = (tmp_path / "_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="Mixed KV writes"):
        kv_store.pack_store_slabs(str(tmp_path), slab_only=False)
    assert (tmp_path / "_manifest.json").read_bytes() == sealed
    assert all((tmp_path / k).read_bytes() == v for k, v in src.items())


@pytest.mark.parametrize("setting", ["LORE_KV_STORE", "QUAIL_KV_DUMP"])
def test_runtime_defaults_to_lossless_bf16(monkeypatch, tmp_path, setting):
    for ns in ("LORE", "QUAIL"):
        for suffix in ("CODEC", "BF16_ONLY"):
            monkeypatch.delenv(f"{ns}_KV_{suffix}", raising=False)
    monkeypatch.setenv(setting, str(tmp_path))
    assert kv_store.bf16_only() and kv_store.codec() == "bf16e8"
    kv_store.validate_bf16_kv("torch.bfloat16", kv_store.codec())
    with pytest.raises(ValueError, match="Expected BF16"):
        kv_store.validate_bf16_kv("float16", kv_store.codec())
    with pytest.raises(ValueError, match="lossless BF16"):
        kv_store.validate_bf16_kv("bfloat16", "fp8ans")
    monkeypatch.setenv("LORE_KV_BF16_ONLY", "0")
    with pytest.raises(ValueError, match="Expected BF16"):
        kv_store.validate_bf16_kv("float16", kv_store.codec())


@pytest.mark.parametrize("local", [True, False])
def test_obsolete_lazy_switch_cannot_upload_raw_kv(tmp_path, monkeypatch, local):
    import numpy as np

    objects = {}

    def upload(uri, name, *, local_path=None, payload_bytes=None):
        assert name not in objects
        objects[name] = Path(local_path).read_bytes() if local_path else payload_bytes
        return len(objects[name])

    monkeypatch.setattr(kv_store, "_upload_dump_object_to_s3", upload)
    monkeypatch.setenv("LORE_KV_LAZY_SLABS", "0")
    uri = "s3://test/write"
    _, count, size, _ = kv_store._build_and_persist_lore_dump(
        str(tmp_path) if local else None, uri, "x", [b"ab", b"cd"], 4,
        np.arange(16, dtype=np.int32), 16, "model", False, False,
    )
    assert count == 1 and size == sum(map(len, objects.values()))
    if local:
        kv_store.write_store_manifest(str(tmp_path), write_through_s3=uri)
        manifest = json.loads(objects["_manifest.json"])
        assert slab_store.inventory(manifest) == {"_slabs/x.qkvpack": 4}
    assert list(objects) == ["_slabs/x.qkvpack", "_manifest.json" if local else "x.meta"]
    assert objects["_slabs/x.qkvpack"] == b"abcd"


def test_layout_change_rejects_stale_producer_before_replacing_slabs(tmp_path):
    import os

    _build(tmp_path)
    manifest = tmp_path / slab_store.MANIFEST
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_bytes()), producer={"engine": "vllm"})))
    original = {s: s.read_bytes() for s in (tmp_path / "_slabs").iterdir()}
    raw = tmp_path / "a.qkv"
    raw.write_bytes(b"x" * raw.stat().st_size)
    newer = manifest.stat().st_mtime_ns + 2_000_000_000
    os.utime(raw, ns=(newer, newer))
    with pytest.raises(ValueError, match="inputs changed"):
        slab_store.single_record_slabs(tmp_path)
    assert all(s.read_bytes() == content for s, content in original.items())
