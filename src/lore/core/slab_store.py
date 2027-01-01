"""Publish one copy of each KV payload and stage the same layout on NVMe."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

MANIFEST = "_manifest.json"


def collection_uri(root, collection):
    """AGENT and REL_AGENT can share a physical prefix in the 14B experiment."""
    root = str(root).rstrip("/")
    if root == os.environ.get("S3_14B_ROOT") and collection in ("AGENT", "REL_AGENT"):
        return os.environ.get("LORE_AGENT_URI") or f"{root}/AGENT"
    return f"{root}/{collection}"


def validate_prefix_metadata(manifest):
    """Check the recorded prefix identities independently of slab placement.

    Older flat stores may omit the block chain. A delta requires the actual
    parent's end and the digest at that exact boundary, even for equal lengths.
    """
    meta = manifest.get("meta") or {}
    files = manifest["files"]
    ends = set()
    parents = []
    names = set()
    for key, info in meta.items():
        name = info["name"]
        if not name.endswith(".qkv"):
            continue
        if (name not in files or name in names or info.get("bytes", files[name]) != files[name]
                or (key.endswith(".meta") and key[:-5] != name[:-4])):
            raise ValueError(f"KV identity or length mismatch for {name}")
        names.add(name)
        tokens = int(info["tokens"])
        start = int(info.get("start_tok") or 0)
        if (start < 0 or start % 16 or start >= tokens
                or int(info.get("seg_tokens", tokens - start)) != tokens - start):
            raise ValueError(f"Invalid KV token interval for {name}")
        digest = info.get("b16")
        chain = info.get("b16_chain")
        if chain and (len(chain) != tokens // 16 or chain[-1] != digest):
            raise ValueError(f"KV prefix chain mismatch for {name}")
        if digest:
            ends.add((digest, tokens // 16 * 16))
        if start:
            parent = info.get("parent_b16")
            if not parent or not chain or chain[start // 16 - 1] != parent:
                raise ValueError(f"KV parent prefix mismatch for {name}")
            parents.append((parent, start, name))
    for parent, start, name in parents:
        if (parent, start) not in ends:
            raise ValueError(f"Missing KV parent at token {start} for {name}")


def index(manifest, *, require_all=True):
    """Validate logical names and non-overlapping byte ranges before any I/O."""
    validate_prefix_metadata(manifest)
    files = manifest["files"]
    spans = defaultdict(list)
    mapped = manifest.get("slabs", {})
    for name, size in files.items():
        if Path(name).name != name or not name.endswith((".qkv", ".lmc")) or int(size) <= 0:
            raise ValueError(f"Invalid KV file {name!r}")
        if require_all and name.endswith(".qkv") and name not in mapped:
            raise ValueError(f"Missing slab for {name}")
    for name, spec in mapped.items():
        path, offset, length = spec[:3]
        if (not path.startswith("_slabs/") or not path.endswith(".qkvpack")
                or len(Path(path).parts) != 2 or name not in files
                or offset < 0 or offset % 4096 or length != files[name]):
            raise ValueError(f"Invalid slab mapping for {name}")
        spans[path].append((offset, length, name))
    for path, items in spans.items():
        end = 0
        items.sort()
        for start, length, name in items:
            if start != (end + 4095) // 4096 * 4096:
                raise ValueError(f"Overlapping or missing records in {path} at {name}")
            end = start + length
    return dict(spans)


def inventory(manifest):
    """Return the expected payload objects and physical sizes including padding."""
    return {path: items[-1][0] + items[-1][1] for path, items in index(manifest).items()}


def check_local(root, manifest):
    for key, size in inventory(manifest).items():
        path = Path(root) / key
        if not path.is_file() or path.stat().st_size != size:
            raise IOError(f"Missing or truncated slab {path}")


def _aws(region, *args):
    return subprocess.check_output(["aws", "--region", region, *map(str, args)])


def _objects(uri, region):
    dest = urlsplit(uri)
    prefix = dest.path.strip("/") + "/"
    if dest.scheme != "s3" or not dest.netloc or prefix == "/":
        raise ValueError("A collection-specific S3 prefix is required")
    payload = _aws(region, "s3api", "list-objects-v2", "--bucket", dest.netloc,
                   "--prefix", prefix, "--query", "Contents[].[Key,Size]", "--output", "json")
    return {k[len(prefix):]: size for k, size in (json.loads(payload) or [])}


def _copy(region, src, dst, *options):
    _aws(region, "s3", "cp", src, dst, "--only-show-errors", *options)


def single_record_slabs(root):
    """Isolate one KV record per object for the no-aggregation control."""
    from .kv_store import pack_store_slabs
    report = pack_store_slabs(str(root), max_item_bytes=1, order="id")
    report["layout"] = "single_record_slabs"
    return report


def read_manifest(uri, region):
    uri = str(uri).rstrip("/")
    if uri.startswith("s3://"):
        return json.loads(_aws(region, "s3", "cp", uri + "/" + MANIFEST, "-", "--only-show-errors"))
    return json.loads((Path(uri) / MANIFEST).read_bytes())


def require_producer(manifest, expected):
    """Bind a matched replay to the KV producer, beyond model and token keys."""
    actual = manifest.get("producer")
    if not isinstance(actual, dict) or not expected:
        raise ValueError("Missing KV producer identity")
    for key, value in expected.items():
        if type(actual.get(key)) is not type(value) or actual[key] != value:
            raise ValueError(f"Incompatible KV producer field {key}")
    return actual


def publish(root, uri, region):
    """Upload only referenced objects to an empty prefix, committing the manifest last."""
    root = Path(root)
    uri = uri.rstrip("/")
    start = time.monotonic()
    source = json.loads((root / MANIFEST).read_bytes())
    files = {k: v for k, v in source["files"].items() if k.endswith(".qkv")}
    if not files:
        raise ValueError("Empty KV store")
    manifest = dict(version=2, files=files, meta=source.get("meta", {}),
                    slabs=source.get("slabs", {}), slab_order=source.get("slab_order", "id"),
                    slab_only=True)
    if "producer" in source:
        manifest["producer"] = source["producer"]
    check_local(root, manifest)
    expected = inventory(manifest)
    if _objects(uri, region):
        raise FileExistsError(f"Use a fresh prefix for {uri}")
    # Hard links create an exact upload list without copying payloads on the build disk.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for key, size in expected.items():
            if (root / key).stat().st_size != size:
                raise IOError(f"Size mismatch for {key}")
            (stage / key).parent.mkdir(exist_ok=True)
            os.link(root / key, stage / key)
        _copy(region, stage, uri + "/", "--recursive")
        if _objects(uri, region) != expected:
            raise IOError(f"Payload inventory mismatch at {uri}")
        path = stage / MANIFEST
        path.write_text(json.dumps(manifest, separators=(",", ":")))
        _copy(region, path, uri + "/" + MANIFEST)
        expected[MANIFEST] = path.stat().st_size
    if _objects(uri, region) != expected:
        raise IOError(f"Published inventory mismatch at {uri}")
    return dict(storage_bytes=sum(expected.values()), payload_bytes=sum(files.values()),
                object_count=len(expected), manifest_bytes=expected[MANIFEST],
                upload_s=time.monotonic() - start)


def streaming_manifest(source):
    """One immutable slab per write-through record, avoiding a second upload."""
    files = {k: v for k, v in source["files"].items() if k.endswith(".qkv")}
    slabs = {name: [f"_slabs/{name}pack", 0, files[name], i]
             for i, name in enumerate(sorted(files))}
    manifest = dict(version=2, files=files, meta=source["meta"], slabs=slabs,
                    slab_only=True, slab_order="write_through")
    if "producer" in source:
        manifest["producer"] = source["producer"]
    return manifest


def audit(uri, region):
    """Account separately for logical bytes, padding, metadata and legacy duplicates."""
    uri = uri.rstrip("/")
    objects = _objects(uri, region)
    if not objects:
        return dict(storage_bytes=0, payload_bytes=0, object_count=0, duplicate_bytes=0)
    data = _aws(region, "s3", "cp", uri + "/" + MANIFEST, "-", "--only-show-errors")
    m = json.loads(data)
    spans = index(m, require_all=bool(m.get("slab_only")))
    expected = {path: items[-1][0] + items[-1][1] for path, items in spans.items()}
    expected.update({k: v for k, v in m["files"].items()
                     if k.endswith(".qkv") and k not in m.get("slabs", {})})
    expected[MANIFEST] = len(data)
    if (any(objects.get(k) != n for k, n in expected.items())
            or (m.get("slab_only") and expected != objects)):
        raise IOError(f"Manifest does not match physical storage at {uri}")
    return dict(storage_bytes=sum(objects.values()), object_count=len(objects),
                manifest_bytes=len(data), slab_count=len(spans),
                payload_bytes=sum(v for k, v in m["files"].items() if k.endswith(".qkv")),
                duplicate_bytes=sum(objects.get(k, 0) for k in m.get("slabs", {})),
                standalone_records=sum(k.endswith(".qkv") for k in objects))


def stage_store(uri, root, region):
    """Fetch the manifest first. Use legacy raw records only for uncovered names."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    uri = uri.rstrip("/")
    raw = _aws(region, "s3", "cp", uri + "/" + MANIFEST, "-", "--only-show-errors")
    m = json.loads(raw)
    m["files"] = {n: s for n, s in m["files"].items() if n.endswith(".qkv")}
    if not m["files"]:
        raise ValueError(f"Empty KV store at {uri}")
    spans = index(m, require_all=bool(m.get("slab_only")))
    target = root / MANIFEST
    if target.exists():
        local = json.loads(target.read_bytes())
        if any(local.get(key) != m.get(key) for key in ("files", "producer", "slabs", "meta")):
            raise FileExistsError(f"Stage in a clean directory: {root}")
    elif m.get("producer") and (root / "_slabs").is_dir() and any((root / "_slabs").iterdir()):
        raise FileExistsError(f"Unidentified slabs in staging directory: {root}")
    (root / "_slabs").mkdir(exist_ok=True)
    if spans:
        _aws(region, "s3", "sync", uri + "/_slabs/", root / "_slabs",
             "--exclude", "*", "--include", "*.qkvpack", "--only-show-errors")
    missing = sorted(set(m["files"]) - m.get("slabs", {}).keys())
    if missing:
        from concurrent.futures import ThreadPoolExecutor
        def fetch(name):
            path = root / name
            if not path.exists() or path.stat().st_size != m["files"][name]:
                _copy(region, uri + "/" + name, path)
            if path.stat().st_size != m["files"][name]:
                raise IOError(f"Truncated file {name}")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, missing))
    if spans:
        check_local(root, dict(m, files={k: m["files"][k] for k in m["slabs"]}))
    tmp = root / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(m, separators=(",", ":")))
    tmp.replace(target)


def unpack(root, destination):
    """Create an isolated raw layout for the individual-object comparison."""
    root, destination = Path(root), Path(destination)
    if root.resolve() == destination.resolve():
        raise ValueError("The raw comparison needs a separate directory")
    destination.mkdir(parents=True, exist_ok=True)
    if any(f.suffix in (".qkv", ".lmc", ".meta") or f.name in (MANIFEST, "_slabs")
           for f in destination.iterdir()):
        raise ValueError("Unpack into a destination without existing KV records")
    m = json.loads((root / MANIFEST).read_bytes())
    spans = index(m, require_all=bool(m.get("slab_only")))
    for key, items in spans.items():
        if not (root / key).exists() and not m.get("slab_only"):
            # Older NVMe staging copied only the raw records, retaining slab metadata.
            for _, length, name in items:
                if (root / name).stat().st_size != length:
                    raise IOError(f"Truncated legacy record {name}")
                shutil.copyfile(root / name, destination / name)
            continue
        with (root / key).open("rb") as source:
            for offset, length, name in items:
                source.seek(offset)
                with (destination / name).open("xb") as out:
                    while length:
                        block = source.read(min(length, 8 << 20))
                        if not block:
                            raise IOError(f"Short read from {key}")
                        out.write(block)
                        length -= len(block)
    for name in m["files"].keys() - m.get("slabs", {}).keys():
        if name.endswith(".qkv"):
            if (root / name).stat().st_size != m["files"][name]:
                raise IOError(f"Truncated legacy record {name}")
            shutil.copyfile(root / name, destination / name)
    for name, data in m.get("meta", {}).items():
        if Path(name).name != name or not name.endswith(".meta"):
            raise ValueError(f"Invalid metadata name {name!r}")
        (destination / name).write_text(json.dumps(data))
    from lore.core.kv_store import write_store_manifest
    write_store_manifest(str(destination), write_through_s3="", producer=m.get("producer"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish", "stage", "audit"])
    parser.add_argument("directory", nargs="?")
    parser.add_argument("uri")
    parser.add_argument("--region", required=True)
    args = parser.parse_args()
    if args.action != "audit" and args.directory is None:
        parser.error("stage and publish require a local directory")
    if args.action == "audit":
        print(json.dumps(audit(args.uri, args.region)))
    elif args.action == "stage":
        stage_store(args.uri, args.directory, args.region)
    else:
        print(json.dumps(publish(args.directory, args.uri, args.region)))


if __name__ == "__main__":
    main()
