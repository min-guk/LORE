"""Run leading chunks on vLLM's own Qwen decoder layers and paged FlashAttention."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate

import torch
from vllm.forward_context import override_forward_context


def embed_slice(model, state, start, end, device):
    if state.mm_features or state.mrope_positions is not None:
        raise ValueError("Expected text-only Qwen3 input")
    ids = torch.tensor(state.prompt_token_ids[start:end], device=device, dtype=torch.long)
    return model.embed_input_ids(ids), torch.arange(start, end, device=device)


def prefix_context(ctx, names, batch, block, device):
    """Supply exact slot mappings, sequence lengths and block tables to each layer."""
    lengths = [hi - lo for _, lo, hi in batch]
    ends = [hi for _, _, hi in batch]
    width = max(ends) // block
    table = [list(h.pages[:width]) + [0] * max(0, width - len(h.pages)) for h, _, _ in batch]
    new = [page for h, lo, hi in batch for page in h.pages[lo // block : hi // block]]
    pages = torch.tensor(new, dtype=torch.long, device=device)
    slots = (pages[:, None] * block + torch.arange(block, device=device)).flatten()
    if slots.numel() != sum(lengths):
        raise ValueError("Missing or unaligned recompute slots")

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    meta = ctx.attn_metadata[names[0]]
    if type(meta).__name__ != "FlashAttentionMetadata":
        raise ValueError("Conditional join prefill requires FLASH_ATTN on vLLM 0.29.0")
    # Construct fresh metadata so suffix cascade and scheduler hints cannot leak.
    attn = type(meta)(
        num_actual_tokens=sum(lengths),
        max_query_len=max(lengths),
        query_start_loc=ints([0, *accumulate(lengths)]),
        max_seq_len=max(ends),
        seq_lens=ints(ends),
        block_table=ints(table),
        slot_mapping=slots,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        num_prefill_reqs=len(batch),
        num_prefill_tokens=sum(lengths),
    )
    return replace(
        ctx,
        attn_metadata=dict.fromkeys(names, attn),
        slot_mapping=dict.fromkeys(names, slots),
        batch_descriptor=None,
        is_padding=None,
        skip_compiled=True,
    )


def recompute(runner, ctx, names, block, spans, limits):
    """Packed prefill for a non-increasing per-request sequence of layer ends."""
    model = runner.get_model()
    decoder = getattr(model, "language_model", model).model
    device = runner.device
    batch = [(h, lo, limits[h.request][0]) for h, lo in spans if limits[h.request][0] > lo]
    if not batch:
        return
    inputs = [embed_slice(model, runner.requests[h.request], lo, hi, device) for h, lo, hi in batch]
    hidden = torch.cat([item[0] for item in inputs])
    positions = torch.cat([item[1] for item in inputs], dim=-1)
    residual = None
    del inputs
    context = prefix_context(ctx, names, batch, block, device)
    for depth, layer in enumerate(decoder.layers):
        if depth and any(limits[h.request][depth] != hi for h, _, hi in batch):
            next_batch, slices = [], []
            offset = 0
            for h, lo, hi in batch:
                end = limits[h.request][depth]
                if not lo <= end <= hi:
                    raise ValueError("Noncausal layer boundary")
                if end > lo:
                    slices.append(slice(offset, offset + end - lo))
                    next_batch.append((h, lo, end))
                offset += hi - lo
            if not next_batch:
                break
            hidden = torch.cat([hidden[s] for s in slices])
            residual = torch.cat([residual[s] for s in slices])
            positions = torch.cat([positions[..., s] for s in slices], dim=-1)
            batch = next_batch
            context = prefix_context(ctx, names, batch, block, device)
        with override_forward_context(context):
            hidden, residual = layer(positions, hidden, residual)
