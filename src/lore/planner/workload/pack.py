"""Stream only the certified payload into a caller-owned empty binary output."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import BinaryIO

from .model import Infeasible
from .physical import Extent
from .storage import Certificate


@dataclass(frozen=True)
class PackedStore:
    # Logical extents and byte positions relative to the packed payload.
    index: tuple[tuple[Extent, int], ...]

    def locate(self, part: Extent) -> tuple[int, int]:
        for span, location in self.index:
            if (
                span.object_id == part.object_id
                and span.start <= part.start
                and part.end <= span.end
            ):
                return location + part.start - span.start, part.size
        raise Infeasible("Unmaterialized extent")


def pack_ranges(
    certificate: Certificate,
    read: Callable[[Extent], bytes],
    output: BinaryIO,
    *,
    block_bytes: int = 4 << 20,
) -> PackedStore:
    """Copy immutable byte slices by logical address, validating all lengths.

    Supply a new, seekable buffer and a reader for the same versioned objects
    used to plan. Metadata and atomic publication belong to the backing store.
    """
    if block_bytes < 1:
        raise ValueError("Positive copy block required")
    if output.tell() != 0 or output.seek(0, 2) != 0:
        raise ValueError("Use a new empty output")
    index = []
    for p in certificate.stored:
        index.append((p, output.tell()))
        for start in range(p.start, p.end, block_bytes):
            chunk = Extent(p.object_id, start, min(start + block_bytes, p.end))
            payload = read(chunk)
            if len(payload) != chunk.size or output.write(payload) != chunk.size:
                raise OSError("Incomplete payload transfer")
    if output.tell() != certificate.stored_bytes:
        raise OSError("Store size does not match the certificate")
    return PackedStore(tuple(index))
