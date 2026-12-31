"""Profile feedback for single-device CacheFlow. Never use future queries."""

from __future__ import annotations

import math

import torch

from lore.core import kv_store


class OnlineProfile:
    def __init__(self, aggregate_bps, single_bps):
        self.base = [single_bps, aggregate_bps]
        self.speed = {}
        self.scale = {}
        self.media = {}
        self.pending = []
        self.updates = 0

    def begin(self):
        return torch.cuda.current_stream().record_event(torch.cuda.Event(enable_timing=True))

    def end(self, start, key):
        self.pending.append((start, self.begin(), key))

    @staticmethod
    def _blend(table, key, value, prior):
        table[key] = 0.75 * table.get(key, prior) + 0.25 * value

    def drain(self):
        waiting = []
        for first, last, key in self.pending:
            if not last.query():
                waiting.append((first, last, key))
                continue
            seconds = first.elapsed_time(last) * 1e-3
            if seconds <= 0:
                continue
            if key[0] == "encoder":
                mod, n = key[1:]
                self._blend(self.media, (mod, n), seconds, self.encoder(mod, n))
            else:
                observed = {}
                predicted = 0.0
                for lo, ends in key[1]:
                    for hi in ends:
                        if hi <= lo:
                            continue
                        base = kv_store.incremental_prefill_seconds(hi, lo) / len(ends)
                        b = (hi - lo + 511) // 512
                        predicted += base * self.scale.get(b, 1.0)
                        observed[b] = self.scale.get(b, 1.0)
                if predicted > 0:
                    for b, old in observed.items():
                        self._blend(
                            self.scale, b, max(0.125, min(8.0, old * seconds / predicted)), 1.0
                        )
            self.updates += 1
        self.pending = waiting

    def cost(self, hi, lo):
        if hi <= lo:
            return 0.0
        b = (hi - lo + 511) // 512
        if b in self.scale:
            mult = self.scale[b]
        elif self.scale:
            above = min((x for x in self.scale if x > b), default=None)
            below = max((x for x in self.scale if x < b), default=None)
            if below and above:
                w = (b - below) / (above - below)
                mult = (1 - w) * self.scale[below] + w * self.scale[above]
            else:
                mult = 1.0
        else:
            mult = 1.0
        return mult * kv_store.incremental_prefill_seconds(hi, lo)

    def encoder(self, mod, n):
        return self.media.get((mod, n), kv_store.encoder_seconds(mod, n))

    def bandwidth(self, n):
        return self.speed.get(n, min(self.base[1], n * self.base[0]))

    def observe(self, n, size, seconds):
        if seconds <= 0 or size < (4 << 20):
            return
        bps = size / seconds
        if math.isfinite(bps):
            self._blend(self.speed, n, min(bps, 2 * self.base[1]), self.bandwidth(n))
            self.updates += 1


def encoder_charge(features, lo, hi, price):
    """A single touched embed can require a complete media encoder call."""
    charged = set()
    seconds = 0.0
    for f in features:
        span = f.mm_position
        a = max(0, lo - span.offset)
        b = min(span.length, hi - span.offset)
        if a >= b or f.identifier in charged:
            continue
        left, right = span.get_embeds_indices_in_range(a, b)
        if left < right:
            seconds += price(f.modality, span.length)
            charged.add(f.identifier)
    return seconds
