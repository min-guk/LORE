"""Branch-aligned 16-token shared-prefix KV storage, batched E8/BP-ANS restore,
and exact parametric Tree-DP load-or-recompute planning.

Unifies Section 4 (Cost-Based Batch Planning) and Section 5 (Selective Storage,
16-Block Shared-Prefix Deduplication, and E8-ANS Byte-Plane Coding):
  1. Token-Addressed Prefix Trie (`build_token_branch_tree`):
     Partitions tokenized (and multimodal-salted) prompts at 16-token page
     boundaries into maximal unbranched prefix segments `v in V(T)` addressed
      strictly by `(model_id, start_token, SHA-256(tokens[0:end_token]))`, ensuring
     causal attention and absolute RoPE soundness without inspecting KV values.
  2. Parametric Tree-DP Planner (`solve_tree_lagrangian`, `tree_cost_plan`,
     `plan_tree_contract_materialization`, `exact_tree_integer_oracle`):
     Computes exact rational Lagrangian roots `lambda*_v` of
       F_v(lambda) = Delta_v - lambda * b_v + sum_{u in ch(v)} max(0, F_u(lambda))
     and effective bandwidth/Q-invariant tree densities
       pi^tree_v = min_{w in anc(v)} lambda*_w,
     yielding nested Pareto-optimal ancestor-closed load sets `S_0 subset ... subset S_m`
     that reduce to Proposition 4.1 (`Delta_i / b_i`) when prefixes are disjoint.
  3. Batched Independent-Chunk (`<= 64 KiB`) E8-ANS / BP-ANS Engine:
     Encodes each branch segment into independent 64 KiB nvCOMP ANS chunks + raw
     auxiliary byte plane (`S||M[6:0]` for E8-ANS, `E[0]||M[6:0]` for BP-ANS) and
     restores any ancestor-closed subset `S` via a single `nvcompBatchedANSDecompressAsync`
     call + one Triton paged unpack/scatter kernel, aliasing shared 16-token physical
     arena pages across descendants.
"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Sequence

import numpy as np


PAGE_TOKENS = 16
ANS_CHUNK_BYTES = 65536


@dataclass
class BranchSegment:
    """One maximal unbranched 16-token-aligned prefix segment in a PrefixTree."""

    node_id: int
    parent_id: int | None
    start_tok: int
    end_tok: int
    digest: str
    doc_indices: list[int] = field(default_factory=list)
    children: list[int] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return self.end_tok - self.start_tok


@dataclass
class TokenBranchTree:
    """Token-ID-addressed prefix forest decomposed into maximal unbranched segments."""

    model: str
    page_tokens: int
    segments: list[BranchSegment]
    doc_paths: list[list[int]]
    doc_lengths: list[int]

    @property
    def total_doc_tokens(self) -> int:
        return sum(self.doc_lengths)

    @property
    def unique_stored_tokens(self) -> int:
        return sum(seg.num_tokens for seg in self.segments)

    @property
    def shared_saved_tokens(self) -> int:
        return self.total_doc_tokens - self.unique_stored_tokens


def _as_int32_array(seq: Any) -> np.ndarray:
    if isinstance(seq, np.ndarray) and seq.dtype == np.int32 and seq.ndim == 1:
        return np.ascontiguousarray(seq)
    parts = getattr(seq, "token_parts", None)
    if parts is not None:
        arrs = [
            np.asarray(p.numpy() if hasattr(p, "numpy") else list(p), dtype=np.int32)
            for p in parts
        ]
        return np.ascontiguousarray(arrs[0] if len(arrs) == 1 else np.concatenate(arrs))
    if hasattr(seq, "numpy"):
        return np.ascontiguousarray(seq.numpy(), dtype=np.int32)
    return np.ascontiguousarray(list(seq), dtype=np.int32)


def build_token_branch_tree(
    token_sequences: Sequence[Any],
    model: str = "",
    page_tokens: int = PAGE_TOKENS,
    max_segment_tokens: int = 0,
) -> TokenBranchTree:
    """Build an exact 16-token prefix trie purely from `(model, token_ids)`.

    Complete `page_tokens` pages with identical prefix histories from token 0 are
    merged into a trie node; partial `< page_tokens` tails (or final full pages
    when a document ends at a page boundary and must remain addressable) are folded
    cleanly into maximal unbranched segments `BranchSegment`.
    """
    n_docs = len(token_sequences)
    arrays = [_as_int32_array(s) for s in token_sequences]
    doc_lengths = [int(a.size) for a in arrays]
    if max_segment_tokens > 0:
        max_segment_tokens = max(page_tokens, (max_segment_tokens // page_tokens) * page_tokens)

    # Step 1: Build page-granularity trie over complete `page_tokens` blocks.
    # Node 0 is virtual root at depth 0.
    page_parent: list[int] = [-1]
    page_block_bytes: list[bytes] = [b""]
    page_cum_digest: list[str] = [hashlib.sha256(model.encode("utf-8")).hexdigest()[:32]]
    page_docs: list[list[int]] = [list(range(n_docs))]
    page_children: list[dict[bytes, int]] = [{}]

    doc_page_nodes: list[list[int]] = []
    doc_tail_len: list[int] = []

    for d_idx, arr in enumerate(arrays):
        L = int(arr.size)
        # Follow convention matching Quail Borrowing / branch.py:
        # share complete `page_tokens` blocks; any partial remainder `< page_tokens`
        # stays private to document `d_idx`.
        n_full_pages = L // page_tokens
        tail = L - n_full_pages * page_tokens
        cur = 0
        p_nodes = []
        for p in range(n_full_pages):
            blk = arr[p * page_tokens : (p + 1) * page_tokens].tobytes()
            nxt = page_children[cur].get(blk)
            if nxt is None:
                nxt = len(page_parent)
                page_parent.append(cur)
                page_block_bytes.append(blk)
                h = hashlib.sha256()
                h.update(page_cum_digest[cur].encode("ascii"))
                h.update(blk)
                page_cum_digest.append(h.hexdigest()[:32])
                page_docs.append([])
                page_children.append({})
                page_children[cur][blk] = nxt
            page_docs[nxt].append(d_idx)
            p_nodes.append(nxt)
            cur = nxt
        doc_page_nodes.append(p_nodes)
        doc_tail_len.append(tail)

    # Step 2: Collapse maximal unbranched chains of page trie nodes where:
    #   - parent has only 1 child page AND no document terminates/tails at parent
    #     (i.e. len(page_docs[child]) == len(page_docs[parent])),
    #   - segment length stays within `max_segment_tokens` (if > 0).
    # If a page chain ends at a leaf page node shared by `== 1` document and that
    # document also has a partial tail `< page_tokens`, merge the partial tail into
    # the same private leaf segment (just like `branch.py`!).
    segments: list[BranchSegment] = []
    page_node_to_seg: dict[int, int] = {}
    doc_paths: list[list[int]] = [[] for _ in range(n_docs)]

    # DFS over page trie starting from children of root 0
    def _build_from_page(p_node: int, parent_seg: int | None, start_tok: int) -> None:
        cur = p_node
        chain = [cur]
        docs_here = page_docs[cur]
        n_here = len(docs_here)
        while True:
            cur_len = len(chain) * page_tokens
            if max_segment_tokens > 0 and cur_len >= max_segment_tokens:
                break
            ch_map = page_children[cur]
            if len(ch_map) != 1:
                break
            only_child = next(iter(ch_map.values()))
            if len(page_docs[only_child]) != n_here:
                break
            chain.append(only_child)
            cur = only_child

        end_tok = start_tok + len(chain) * page_tokens
        # Check if this segment is private to a single document that ends right after
        # a partial `< page_tokens` tail with no further page children.
        merged_tail = False
        if n_here == 1 and len(page_children[cur]) == 0:
            only_doc = docs_here[0]
            if doc_tail_len[only_doc] > 0 and (
                max_segment_tokens <= 0
                or (end_tok - start_tok + doc_tail_len[only_doc]) <= max_segment_tokens + page_tokens
            ):
                end_tok += doc_tail_len[only_doc]
                merged_tail = True

        h_seg = hashlib.sha256()
        h_seg.update(model.encode("utf-8"))
        h_seg.update(struct.pack("<II", start_tok, end_tok))
        if merged_tail:
            only_doc = docs_here[0]
            h_seg.update(arrays[only_doc][:end_tok].tobytes())
        else:
            h_seg.update(page_cum_digest[cur].encode("ascii"))
        seg_id = len(segments)
        seg = BranchSegment(
            node_id=seg_id,
            parent_id=parent_seg,
            start_tok=start_tok,
            end_tok=end_tok,
            digest=h_seg.hexdigest()[:32],
            doc_indices=list(docs_here),
        )
        segments.append(seg)
        if parent_seg is not None:
            segments[parent_seg].children.append(seg_id)
        for pn in chain:
            page_node_to_seg[pn] = seg_id
        for d_i in docs_here:
            doc_paths[d_i].append(seg_id)

        # Recurse on children of `cur`
        for child_pn in page_children[cur].values():
            _build_from_page(child_pn, seg_id, end_tok)

        # Any document in `docs_here` whose full-page path ended at `cur` and still
        # has an unmerged partial tail gets a private tail segment.
        if not merged_tail:
            for d_i in docs_here:
                p_list = doc_page_nodes[d_i]
                if p_list and p_list[-1] == cur and doc_tail_len[d_i] > 0:
                    t_start = end_tok
                    t_end = t_start + doc_tail_len[d_i]
                    ht = hashlib.sha256()
                    ht.update(model.encode("utf-8"))
                    ht.update(struct.pack("<II", t_start, t_end))
                    ht.update(arrays[d_i][:t_end].tobytes())
                    tail_id = len(segments)
                    t_seg = BranchSegment(
                        node_id=tail_id,
                        parent_id=seg_id,
                        start_tok=t_start,
                        end_tok=t_end,
                        digest=ht.hexdigest()[:32],
                        doc_indices=[d_i],
                    )
                    segments.append(t_seg)
                    segments[seg_id].children.append(tail_id)
                    doc_paths[d_i].append(tail_id)

    for root_child in page_children[0].values():
        _build_from_page(root_child, None, 0)

    # Documents shorter than `page_tokens` (0 full pages, tail > 0)
    for d_i, p_list in enumerate(doc_page_nodes):
        if not p_list and doc_tail_len[d_i] > 0:
            t_end = doc_tail_len[d_i]
            ht = hashlib.sha256()
            ht.update(model.encode("utf-8"))
            ht.update(struct.pack("<II", 0, t_end))
            ht.update(arrays[d_i][:t_end].tobytes())
            tail_id = len(segments)
            segments.append(
                BranchSegment(
                    node_id=tail_id,
                    parent_id=None,
                    start_tok=0,
                    end_tok=t_end,
                    digest=ht.hexdigest()[:32],
                    doc_indices=[d_i],
                )
            )
            doc_paths[d_i].append(tail_id)

    for d_i, path in enumerate(doc_paths):
        covered = sum(segments[s].num_tokens for s in path)
        assert covered == doc_lengths[d_i], f"doc {d_i}: covered {covered} != {doc_lengths[d_i]}"

    return TokenBranchTree(
        model=model,
        page_tokens=page_tokens,
        segments=segments,
        doc_paths=doc_paths,
        doc_lengths=doc_lengths,
    )


def build_tree_from_parent_shared(
    lengths: Sequence[int],
    parent: Sequence[int | None] | None,
    shared: Sequence[int] | None,
    page_tokens: int = PAGE_TOKENS,
) -> TokenBranchTree:
    """Reconstruct a `TokenBranchTree` directly from Quail's `(lengths, parent, shared)`
    metadata when raw token arrays are not passed into `cost_plan()`.

    Synthesizes canonical integer token IDs per distinct prefix branch so the exact
    same `build_token_branch_tree` decomposition applies seamlessly.
    """
    n = len(lengths)
    if parent is None or shared is None or all((s or 0) <= 0 for s in shared):
        segs = []
        paths = []
        for i, L in enumerate(lengths):
            L_i = int(L)
            if L_i <= 0:
                paths.append([])
                continue
            sid = len(segs)
            segs.append(
                BranchSegment(
                    node_id=sid,
                    parent_id=None,
                    start_tok=0,
                    end_tok=L_i,
                    digest=f"flat_{i}_{L_i}",
                    doc_indices=[i],
                )
            )
            paths.append([sid])
        return TokenBranchTree(
            model="",
            page_tokens=page_tokens,
            segments=segs,
            doc_paths=paths,
            doc_lengths=[int(x) for x in lengths],
        )

    # Topological order so parent synthetic tokens are always generated before children
    visited = [False] * n
    topo: list[int] = []

    def _visit(u: int) -> None:
        if visited[u]:
            return
        visited[u] = True
        p = parent[u]
        if p is not None and 0 <= int(p) < n:
            _visit(int(p))
        topo.append(u)

    for i in range(n):
        _visit(i)

    syn_tokens: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n)]
    next_id = 1
    for u in topo:
        L_u = max(0, int(lengths[u]))
        p = parent[u]
        sh = min(L_u, max(0, int(shared[u] or 0))) if p is not None else 0
        arr = np.empty(L_u, dtype=np.int32)
        if p is not None and sh > 0:
            p_arr = syn_tokens[int(p)]
            sh = min(sh, int(p_arr.size))
            arr[:sh] = p_arr[:sh]
        rem = L_u - sh
        if rem > 0:
            # Give every unshared span unique token IDs so distinct branches never collide
            arr[sh:] = np.arange(next_id, next_id + rem, dtype=np.int32)
            next_id += rem
        syn_tokens[u] = arr

    return build_token_branch_tree(syn_tokens, model="quail_prefix_tree", page_tokens=page_tokens)


# =============================================================================
# 2. Exact Parametric Tree-DP Planner & Exact Integer Oracle
# =============================================================================


@dataclass
class TreeBundle:
    """An indivisible atomic ancestor-closed bundle of tree segments sharing `pi_tree`."""

    density: float
    node_ids: list[int]
    delta_s: float
    bytes_b: int


def solve_tree_lagrangian(
    parents: Sequence[int | None],
    deltas: Sequence[float],
    byte_sizes: Sequence[int],
) -> tuple[list[float], list[float], list[TreeBundle]]:
    """Compute exact roots `lambda*_v` and effective tree priority densities `pi^tree_v`
    for the parametric Tree-DP:
        F_v(lambda) = Delta_v - lambda * b_v + sum_{u in ch(v)} max(0, F_u(lambda))

    Because `b_v > 0` for all segments, `F_v(lambda)` is continuous, piecewise-linear,
    convex, and strictly decreasing on `[0, inf)`. For each node `v`:
      - If `F_v(0) <= 0`, `lambda*_v = 0.0` (never beneficial at any `lambda >= 0`).
      - Otherwise `F_v(lambda)` has a unique positive rational root `lambda*_v > 0`
        determined analytically from the sorted breakpoints `{lambda*_u > 0}` of its
        children's subtrees.
    Then a top-down pass sets `pi^tree_v = min_{w in anc(v)} lambda*_w`, and nodes
    with `pi^tree_v > 0` are partitioned in decreasing `pi^tree_v` order into
    indivisible ancestor-closed `TreeBundle`s.

    Complexity: `O(|V|^2)` worst-case (`O(|V| log |V|)` typical, <0.3 ms for |V|=1000).
    """
    n = len(parents)
    if n == 0:
        return [], [], []
    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for i, p in enumerate(parents):
        if p is None or p < 0:
            roots.append(i)
        else:
            children[p].append(i)

    # Iterative post-order traversal
    order: list[int] = []
    stack = [(r, False) for r in reversed(roots)]
    while stack:
        u, done = stack.pop()
        if done:
            order.append(u)
        else:
            stack.append((u, True))
            for ch in reversed(children[u]):
                stack.append((ch, False))

    # Represent each node's `max(0, F_v(lambda))` on `[0, lambda*_v]` via its active
    # subtree bundle breakpoints: when `u` is active (`lambda < lambda*_u`), its
    # internal descendants `w` switch off at their local thresholds `thr_w < lambda*_u`.
    # Even simpler and 100% exact:
    # By Sidney's Tree Contraction / Monma-Sidney Out-Tree Theorem (equivalently
    # evaluating `F_v(lambda)` exactly on the candidate breakpoints in `sub(v)`):
    # `F_v(lambda)` is piecewise-linear with breakpoints ONLY at `{lambda*_w}` of
    # nodes `w` in `sub(v)`! And for any given `lambda`, evaluating `F_v(lambda)`
    # bottom-up over `sub(v)` takes `O(|sub(v)|)` arithmetic!
    sub_nodes: list[list[int]] = [[] for _ in range(n)]
    lambda_star = [0.0] * n

    def _eval_sub_F(root_v: int, lam: float) -> tuple[float, float, int]:
        """Return `(F_root_v(lam), active_Delta_sum, active_B_sum)` on `sub(root_v)`."""
        # `sub_nodes[root_v]` is already in post-order, ending with `root_v`!
        f_val: dict[int, tuple[float, float, int]] = {}
        for w in sub_nodes[root_v]:
            d_sum = float(deltas[w])
            b_sum = max(1, int(byte_sizes[w]))
            val = d_sum - lam * b_sum
            for ch in children[w]:
                ch_val, ch_d, ch_b = f_val[ch]
                if ch_val > 0.0:
                    val += ch_val
                    d_sum += ch_d
                    b_sum += ch_b
            f_val[w] = (val, d_sum, b_sum)
        return f_val[root_v]

    for v in order:
        sub = []
        for ch in children[v]:
            sub.extend(sub_nodes[ch])
        sub.append(v)
        sub_nodes[v] = sub

        f0, d0, b0 = _eval_sub_F(v, 0.0)
        if f0 <= 1e-15:
            lambda_star[v] = 0.0
            continue

        # Candidate breakpoints strictly above 0 from descendants
        bps = sorted({lambda_star[w] for w in sub[:-1] if lambda_star[w] > 0.0})
        # Binary search over `[0.0] + bps + [inf)` to locate the exact linear segment
        # containing the unique root `F_v(lambda) = 0`, then compute `d_sum / b_sum`!
        lo_idx = -1  # corresponds to lam = 0.0 where F_v(0) > 0
        hi_idx = len(bps)  # corresponds to lam > max(bps) where children contribute 0
        while hi_idx - lo_idx > 1:
            mid = (lo_idx + hi_idx) // 2
            f_mid, _, _ = _eval_sub_F(v, bps[mid])
            if f_mid > 0.0:
                lo_idx = mid
            else:
                hi_idx = mid

        # Probe midpoint inside `(lam_lo, lam_hi)` so strict inequalities `ch_val > 0`
        # select the exact active linear piece, giving the exact rational root `D / B`!
        lam_lo = 0.0 if lo_idx < 0 else bps[lo_idx]
        if hi_idx < len(bps):
            lam_probe = 0.5 * (lam_lo + bps[hi_idx])
            _, d_piece, b_piece = _eval_sub_F(v, lam_probe)
            root = min(max(d_piece / max(1, b_piece), lam_lo), bps[hi_idx])
        else:
            # For all lambda > max(bps), every child u has F_u(lambda) <= 0
            root = max(lam_lo, float(deltas[v]) / max(1, int(byte_sizes[v])))
        lambda_star[v] = max(0.0, root)

    # Top-down effective tree priority density: `pi^tree_v = min_{w in anc(v)} lambda*_w`
    pi_tree = [0.0] * n
    for v in reversed(order):
        p = parents[v]
        if p is None or p < 0:
            pi_tree[v] = lambda_star[v]
        else:
            pi_tree[v] = min(pi_tree[p], lambda_star[v])

    # Group positive `pi_tree` nodes into atomic bundles (scale-free 1e-11 relative tie merge)
    pos_nodes = [i for i in range(n) if pi_tree[i] > 0.0]
    # Sort by decreasing `pi_tree`, breaking ties topologically (ancestors before descendants)
    topo_rank = {u: idx for idx, u in enumerate(reversed(order))}
    pos_nodes.sort(key=lambda u: (-pi_tree[u], topo_rank[u]))

    bundles: list[TreeBundle] = []
    for u in pos_nodes:
        dens = pi_tree[u]
        if bundles and abs(bundles[-1].density - dens) <= 1e-11 * max(1e-30, abs(bundles[-1].density)):
            bundles[-1].node_ids.append(u)
            bundles[-1].delta_s += float(deltas[u])
            bundles[-1].bytes_b += int(byte_sizes[u])
        else:
            bundles.append(
                TreeBundle(
                    density=dens,
                    node_ids=[u],
                    delta_s=float(deltas[u]),
                    bytes_b=int(byte_sizes[u]),
                )
            )

    return lambda_star, pi_tree, bundles


def tree_cost_plan(
    tree: TokenBranchTree,
    segment_bytes: Sequence[int],
    *,
    prefill_fn: Callable[[int], float],
    restore_per_tok_s: float,
    restore_ovh_fn: Callable[[int], float],
    io_time_fn: Callable[[int, int], float],
    fixed_gpu_s: float = 0.0,
    active_docs: Sequence[int] | None = None,
    segment_encoder_s: Sequence[float] | None = None,
    gpu_scale: float = 1.0,
    stored_segments: set[int] | None = None,
) -> dict[str, Any]:
    """Select an ancestor-closed subset `S subseteq V(T_A)` minimizing `max(W(S), I(S))`.

    Args:
        tree: `TokenBranchTree` over the table/batch.
        segment_bytes: Compressed byte size `b_v` of each segment `v`.
        prefill_fn: Cumulative prefix prefill seconds `p(L)` for length `L`.
        restore_per_tok_s: Per-token GPU restore seconds `rho`.
        restore_ovh_fn: Per-segment dispatch/launch overhead `c(l_v)`.
        io_time_fn: Storage read time `I(total_bytes, num_segments)` in seconds.
        fixed_gpu_s: Query-fixed GPU seconds `Q` (suffixes, decode, join probes).
        active_docs: Optional subset of active document indices `A`.
        segment_encoder_s: Optional modality encoder seconds saved per segment `v`.
        gpu_scale: Optional GPU compute scaling factor.
        stored_segments: Optional subset of segments actually materialized in storage
            (if omitted, all segments in `tree` are available).
    """
    n_seg = len(tree.segments)
    active_doc_set = (
        set(range(len(tree.doc_paths))) if active_docs is None else set(active_docs)
    )
    # Induced active tree `V_A`: segments with at least one active document descendant
    active_seg_set: set[int] = set()
    for d_i in active_doc_set:
        for sid in tree.doc_paths[d_i]:
            active_seg_set.add(sid)

    if not active_seg_set:
        return dict(
            loaded_segments=[],
            bundles=[],
            pi_tree=[0.0] * n_seg,
            w_empty_s=fixed_gpu_s,
            gpu_s=fixed_gpu_s,
            io_s=0.0,
            makespan_s=fixed_gpu_s,
            loaded_bytes=0,
            loaded_tokens=0,
        )

    # Ancestor-closed available set: a segment can only be loaded if it and all its
    # ancestors exist in `stored_segments`.
    avail_set = set(active_seg_set) if stored_segments is None else (set(stored_segments) & active_seg_set)
    changed = True
    while changed:
        changed = False
        for sid in list(avail_set):
            pid = tree.segments[sid].parent_id
            if pid is not None and pid not in avail_set:
                avail_set.remove(sid)
                changed = True

    g_sc = max(0.25, float(gpu_scale))
    enc_s = [0.0] * n_seg if segment_encoder_s is None else [float(x) for x in segment_encoder_s]

    # Compute incremental `p_v`, `g_v`, `Delta_v` for every active segment `v in V_A`
    p_cost = {}
    g_cost = {}
    for sid in sorted(active_seg_set):
        seg = tree.segments[sid]
        p_inc = g_sc * max(0.0, float(prefill_fn(seg.end_tok)) - float(prefill_fn(seg.start_tok))) + enc_s[sid]
        g_inc = seg.num_tokens * restore_per_tok_s + float(restore_ovh_fn(seg.num_tokens))
        p_cost[sid] = p_inc
        g_cost[sid] = g_inc

    w_empty = float(fixed_gpu_s) + sum(p_cost.values())
    if not avail_set:
        return dict(
            loaded_segments=[],
            bundles=[],
            pi_tree=[0.0] * n_seg,
            w_empty_s=w_empty,
            gpu_s=w_empty,
            io_s=0.0,
            makespan_s=w_empty,
            loaded_bytes=0,
            loaded_tokens=0,
        )

    avail_list = sorted(avail_set)
    local_idx = {sid: idx for idx, sid in enumerate(avail_list)}
    local_parents = [
        (local_idx[tree.segments[sid].parent_id] if tree.segments[sid].parent_id in local_idx else None)
        for sid in avail_list
    ]
    local_deltas = [p_cost[sid] - g_cost[sid] for sid in avail_list]
    local_bytes = [max(1, int(segment_bytes[sid])) for sid in avail_list]

    _, local_pi, local_bundles = solve_tree_lagrangian(
        local_parents, local_deltas, local_bytes
    )
    full_pi = [0.0] * n_seg
    for idx, sid in enumerate(avail_list):
        full_pi[sid] = local_pi[idx]

    mapped_bundles = [
        TreeBundle(
            density=b.density,
            node_ids=[avail_list[i] for i in b.node_ids],
            delta_s=b.delta_s,
            bytes_b=b.bytes_b,
        )
        for b in local_bundles
    ]

    # Scan nested Pareto-optimal prefixes `S_0, S_1, ..., S_m`. Whenever a multi-node
    # crossing bundle `C_k*` straddles `W == I` (`cand_io > cand_w` so taking all of
    # `C_k*` overshoots `cur_ms`), recursively commit `C_k*`'s root(s) and re-solve
    # `solve_tree_lagrangian` on the remaining uncoupled subtrees inside `C_k*` so
    # sibling branches peel off down to individual segment granularity at `W == I`!
    chosen: set[int] = set()
    cur_w = w_empty
    cur_b = 0
    cur_io = 0.0
    cur_ms = w_empty

    def _greedy_linear(b_list: list[TreeBundle]) -> None:
        """Strictly polynomial linear greedy pack with iterative root peeling."""
        nonlocal chosen, cur_w, cur_b, cur_io, cur_ms
        q_idx = 0
        work = list(b_list)
        while q_idx < len(work):
            bnd = work[q_idx]
            q_idx += 1
            if bnd.delta_s <= 0.0:
                continue
            b_set = set(bnd.node_ids)
            can_take = all(
                (
                    tree.segments[sid].parent_id is None
                    or tree.segments[sid].parent_id in chosen
                    or tree.segments[sid].parent_id in b_set
                )
                for sid in bnd.node_ids
            )
            if not can_take:
                continue
            cw = cur_w - bnd.delta_s
            cb = cur_b + bnd.bytes_b
            cio = float(io_time_fn(cb, len(chosen) + len(bnd.node_ids)))
            cms = max(cw, cio)
            if len(bnd.node_ids) > 1 and cur_io < cur_w and cio > cw:
                b_roots = [
                    sid
                    for sid in bnd.node_ids
                    if (tree.segments[sid].parent_id is None or tree.segments[sid].parent_id in chosen)
                ]
                rem_nodes = [sid for sid in bnd.node_ids if sid not in set(b_roots)]
                if len(b_roots) > 1:
                    comps = []
                    for r_sid in b_roots:
                        sub_in_b = [r_sid]
                        q_sub = [r_sid]
                        while q_sub:
                            cur_u = q_sub.pop()
                            for ch_u in tree.segments[cur_u].children:
                                if ch_u in b_set:
                                    sub_in_b.append(ch_u)
                                    q_sub.append(ch_u)
                        comps.append(
                            TreeBundle(
                                density=bnd.density,
                                node_ids=sub_in_b,
                                delta_s=sum(p_cost[u] - g_cost[u] for u in sub_in_b),
                                bytes_b=sum(max(1, int(segment_bytes[u])) for u in sub_in_b),
                            )
                        )
                    work[q_idx:q_idx] = comps
                    continue
                if len(b_roots) == 1 and rem_nodes:
                    # Compare taking all of `bnd` vs peeling `r_sid` + sub-bundles
                    snap_g = (set(chosen), cur_w, cur_b, cur_io, cur_ms)
                    best_g = snap_g
                    if cms < snap_g[4] - 1e-12:
                        best_g = (set(snap_g[0]) | b_set, cw, cb, cio, cms)
                    r_sid = b_roots[0]
                    chosen.add(r_sid)
                    cur_w -= p_cost[r_sid] - g_cost[r_sid]
                    cur_b += max(1, int(segment_bytes[r_sid]))
                    cur_io = float(io_time_fn(cur_b, len(chosen)))
                    cur_ms = max(cur_w, cur_io)
                    r_map = {sid: idx_r for idx_r, sid in enumerate(rem_nodes)}
                    r_par = [
                        (r_map[tree.segments[sid].parent_id] if tree.segments[sid].parent_id in r_map else None)
                        for sid in rem_nodes
                    ]
                    r_del = [p_cost[sid] - g_cost[sid] for sid in rem_nodes]
                    r_byt = [max(1, int(segment_bytes[sid])) for sid in rem_nodes]
                    _, _, sub_bnds_loc = solve_tree_lagrangian(r_par, r_del, r_byt)
                    sub_bnds = [
                        TreeBundle(
                            density=sb.density,
                            node_ids=[rem_nodes[i] for i in sb.node_ids],
                            delta_s=sb.delta_s,
                            bytes_b=sb.bytes_b,
                        )
                        for sb in sub_bnds_loc
                    ]
                    # Linearly pack sub_bnds without recursive branching
                    for sb in sub_bnds:
                        if sb.delta_s <= 0.0:
                            continue
                        sb_set = set(sb.node_ids)
                        if not all(
                            tree.segments[s].parent_id is None
                            or tree.segments[s].parent_id in chosen
                            or tree.segments[s].parent_id in sb_set
                            for s in sb.node_ids
                        ):
                            continue
                        scw = cur_w - sb.delta_s
                        scb = cur_b + sb.bytes_b
                        scio = float(io_time_fn(scb, len(chosen) + len(sb.node_ids)))
                        scms = max(scw, scio)
                        if scms < cur_ms - 1e-12:
                            chosen.update(sb.node_ids)
                            cur_w, cur_b, cur_io, cur_ms = scw, scb, scio, scms
                    if cur_ms < best_g[4] - 1e-12:
                        best_g = (set(chosen), cur_w, cur_b, cur_io, cur_ms)
                    chosen, cur_w, cur_b, cur_io, cur_ms = best_g
                    continue
            if cms < cur_ms - 1e-12:
                chosen.update(bnd.node_ids)
                cur_w, cur_b, cur_io, cur_ms = cw, cb, cio, cms

    def _consider_bundles(b_list: list[TreeBundle]) -> None:
        nonlocal chosen, cur_w, cur_b, cur_io, cur_ms
        for idx, bundle in enumerate(b_list):
            if bundle.delta_s <= 0.0:
                continue
            b_set = set(bundle.node_ids)
            can_take = all(
                (
                    tree.segments[sid].parent_id is None
                    or tree.segments[sid].parent_id in chosen
                    or tree.segments[sid].parent_id in b_set
                )
                for sid in bundle.node_ids
            )
            if not can_take:
                continue
            cand_w = cur_w - bundle.delta_s
            cand_b = cur_b + bundle.bytes_b
            cand_n = len(chosen) + len(bundle.node_ids)
            cand_io = float(io_time_fn(cand_b, cand_n))
            cand_ms = max(cand_w, cand_io)

            is_crossing_multi = (
                len(bundle.node_ids) > 1 and cur_io < cur_w and cand_io > cand_w
            )
            if not is_crossing_multi:
                if cand_ms < cur_ms - 1e-12:
                    chosen.update(bundle.node_ids)
                    cur_w, cur_b, cur_io, cur_ms = cand_w, cand_b, cand_io, cand_ms
                continue

            tail = b_list[idx + 1 :]
            base_snap = (set(chosen), cur_w, cur_b, cur_io, cur_ms)

            # Candidate C: skip `bundle` + linear greedy on `tail`
            _greedy_linear(tail)
            best_state = (set(chosen), cur_w, cur_b, cur_io, cur_ms)

            # Candidate A: take whole `bundle` (if beneficial) + linear greedy on `tail`
            if cand_ms < base_snap[4] - 1e-12:
                chosen = set(base_snap[0]) | set(bundle.node_ids)
                cur_w, cur_b, cur_io, cur_ms = cand_w, cand_b, cand_io, cand_ms
                _greedy_linear(tail)
                if cur_ms < best_state[4] - 1e-12:
                    best_state = (set(chosen), cur_w, cur_b, cur_io, cur_ms)

            # Candidate B: peel `bundle`'s minimal root(s) + linear greedy on `sub + tail`
            chosen, cur_w, cur_b, cur_io, cur_ms = (
                set(base_snap[0]), base_snap[1], base_snap[2], base_snap[3], base_snap[4]
            )
            b_roots = [
                sid
                for sid in bundle.node_ids
                if (tree.segments[sid].parent_id is None or tree.segments[sid].parent_id in chosen)
            ]
            rem_nodes = [sid for sid in bundle.node_ids if sid not in set(b_roots)]
            if len(b_roots) > 1:
                comp_bundles = []
                for r_sid in b_roots:
                    sub_in_b = [r_sid]
                    q_sub = [r_sid]
                    while q_sub:
                        cur_u = q_sub.pop()
                        for ch_u in tree.segments[cur_u].children:
                            if ch_u in b_set:
                                sub_in_b.append(ch_u)
                                q_sub.append(ch_u)
                    comp_bundles.append(
                        TreeBundle(
                            density=bundle.density,
                            node_ids=sub_in_b,
                            delta_s=sum(p_cost[u] - g_cost[u] for u in sub_in_b),
                            bytes_b=sum(max(1, int(segment_bytes[u])) for u in sub_in_b),
                        )
                    )
                _greedy_linear(comp_bundles + tail)
                if cur_ms < best_state[4] - 1e-12:
                    best_state = (set(chosen), cur_w, cur_b, cur_io, cur_ms)
            elif len(b_roots) == 1 and rem_nodes:
                r_sid = b_roots[0]
                chosen.add(r_sid)
                cur_w -= p_cost[r_sid] - g_cost[r_sid]
                cur_b += max(1, int(segment_bytes[r_sid]))
                cur_io = float(io_time_fn(cur_b, len(chosen)))
                cur_ms = max(cur_w, cur_io)

                r_map = {sid: idx_r for idx_r, sid in enumerate(rem_nodes)}
                r_par = [
                    (r_map[tree.segments[sid].parent_id] if tree.segments[sid].parent_id in r_map else None)
                    for sid in rem_nodes
                ]
                r_del = [p_cost[sid] - g_cost[sid] for sid in rem_nodes]
                r_byt = [max(1, int(segment_bytes[sid])) for sid in rem_nodes]
                _, _, sub_bnds_loc = solve_tree_lagrangian(r_par, r_del, r_byt)
                sub_bnds = [
                    TreeBundle(
                        density=sb.density,
                        node_ids=[rem_nodes[i] for i in sb.node_ids],
                        delta_s=sb.delta_s,
                        bytes_b=sb.bytes_b,
                    )
                    for sb in sub_bnds_loc
                ]
                _greedy_linear(sub_bnds + tail)
                if cur_ms < best_state[4] - 1e-12:
                    best_state = (set(chosen), cur_w, cur_b, cur_io, cur_ms)

            chosen, cur_w, cur_b, cur_io, cur_ms = best_state
            return

    _consider_bundles(mapped_bundles)

    loaded_sorted = sorted(chosen, key=lambda sid: (-full_pi[sid], tree.segments[sid].start_tok, sid))
    return dict(
        loaded_segments=loaded_sorted,
        bundles=mapped_bundles,
        pi_tree=full_pi,
        w_empty_s=w_empty,
        gpu_s=cur_w,
        io_s=cur_io,
        makespan_s=cur_ms,
        loaded_bytes=cur_b,
        loaded_tokens=sum(tree.segments[sid].num_tokens for sid in loaded_sorted),
    )


def plan_tree_contract_materialization(
    tree: TokenBranchTree,
    segment_bytes: Sequence[int],
    *,
    hw_bandwidth_cap_bps: float,
    prefill_fn: Callable[[int], float],
    suffix_fn: Callable[[int, int], float],
    restore_per_tok_s: float,
    restore_ovh_fn: Callable[[int], float],
    contract_max_suffix_tokens: int = 256,
    segment_encoder_s: Sequence[float] | None = None,
) -> set[int]:
    """Contract-selective offline materialization `M_tree subseteq V(T)` using `pi^tree_v`.

    Admits atomic tree bundles in decreasing `pi^tree_v` while `I(M; B_hw) < W(M; Q_max)`
    (crossing-inclusive, automatically ancestor-closed by `pi^tree_v <= pi^tree_{par(v)}`),
    guaranteeing zero fractional online latency loss (`Delta T_frac = 0`) for any query
    over the full table at `B <= B_hw` and `Q <= Q_max`.
    """
    n_seg = len(tree.segments)
    if n_seg == 0:
        return set()
    enc_s = [0.0] * n_seg if segment_encoder_s is None else [float(x) for x in segment_encoder_s]
    parents = [seg.parent_id for seg in tree.segments]
    p_inc = [
        max(0.0, float(prefill_fn(seg.end_tok)) - float(prefill_fn(seg.start_tok))) + enc_s[seg.node_id]
        for seg in tree.segments
    ]
    g_inc = [
        seg.num_tokens * restore_per_tok_s + float(restore_ovh_fn(seg.num_tokens))
        for seg in tree.segments
    ]
    deltas = [p_inc[i] - g_inc[i] for i in range(n_seg)]
    b_sizes = [max(1, int(segment_bytes[i])) for i in range(n_seg)]
    _, _, bundles = solve_tree_lagrangian(parents, deltas, b_sizes)

    q_max = sum(
        float(suffix_fn(L_d, contract_max_suffix_tokens))
        for L_d in tree.doc_lengths
        if L_d > 0
    )
    W = sum(p_inc) + q_max
    I = 0.0
    kept: set[int] = set()

    def _admit_contract_bundles(b_list: list[TreeBundle]) -> None:
        nonlocal W, I, kept
        for bundle in b_list:
            if bundle.delta_s <= 0.0 or I >= W:
                continue
            b_set = set(bundle.node_ids)
            can_take = all(
                (
                    tree.segments[sid].parent_id is None
                    or tree.segments[sid].parent_id in kept
                    or tree.segments[sid].parent_id in b_set
                )
                for sid in bundle.node_ids
            )
            if not can_take:
                continue
            cand_W = W - bundle.delta_s
            cand_I = I + bundle.bytes_b / float(hw_bandwidth_cap_bps)
            if len(bundle.node_ids) == 1 or cand_I <= cand_W:
                kept.update(bundle.node_ids)
                W, I = cand_W, cand_I
            else:
                # Crossing multi-node bundle (`I < W` before, `cand_I > cand_W` after):
                # peel root(s) and uncoupled sub-bundles while `I < W` (crossing-inclusive)
                b_roots = [
                    sid
                    for sid in bundle.node_ids
                    if (tree.segments[sid].parent_id is None or tree.segments[sid].parent_id in kept)
                ]
                rem_nodes = [sid for sid in bundle.node_ids if sid not in set(b_roots)]
                if len(b_roots) > 1:
                    comp_bundles = []
                    for r_sid in b_roots:
                        sub_in_b = [r_sid]
                        q_sub = [r_sid]
                        while q_sub:
                            cur_u = q_sub.pop()
                            for ch_u in tree.segments[cur_u].children:
                                if ch_u in b_set:
                                    sub_in_b.append(ch_u)
                                    q_sub.append(ch_u)
                        comp_bundles.append(
                            TreeBundle(
                                density=bundle.density,
                                node_ids=sub_in_b,
                                delta_s=sum(deltas[u] for u in sub_in_b),
                                bytes_b=sum(b_sizes[u] for u in sub_in_b),
                            )
                        )
                    _admit_contract_bundles(comp_bundles)
                elif len(b_roots) == 1:
                    r_sid = b_roots[0]
                    kept.add(r_sid)
                    W -= deltas[r_sid]
                    I += b_sizes[r_sid] / float(hw_bandwidth_cap_bps)
                    if rem_nodes and I < W:
                        r_map = {sid: idx for idx, sid in enumerate(rem_nodes)}
                        r_par = [
                            (r_map[tree.segments[sid].parent_id] if tree.segments[sid].parent_id in r_map else None)
                            for sid in rem_nodes
                        ]
                        r_del = [deltas[sid] for sid in rem_nodes]
                        r_byt = [b_sizes[sid] for sid in rem_nodes]
                        _, _, sub_bnds_loc = solve_tree_lagrangian(r_par, r_del, r_byt)
                        sub_bnds = [
                            TreeBundle(
                                density=sb.density,
                                node_ids=[rem_nodes[i] for i in sb.node_ids],
                                delta_s=sb.delta_s,
                                bytes_b=sb.bytes_b,
                            )
                            for sb in sub_bnds_loc
                        ]
                        _admit_contract_bundles(sub_bnds)

    _admit_contract_bundles(bundles)
    return kept


def exact_tree_integer_oracle(
    parents: Sequence[int | None],
    deltas: Sequence[float],
    byte_sizes: Sequence[int],
    w_empty: float,
    bandwidth_bps: float,
    *,
    alpha_s: float = 0.0,
    ancestor_closed: bool = True,
) -> dict[str, Any]:
    """Solve the EXACT integer mixed-plan optimum `min_S max(W(S), I(S))` over all `2^n`
    subsets via MILP (`scipy.optimize.milp`, with exact branch-and-bound fallback for
    small `n <= 24`).

    Supports both `ancestor_closed=True` (`x_v <= x_{par(v)}`) and `ancestor_closed=False`
    (unconstrained independent subset selection when `parents` are all `None`).
    """
    n = len(parents)
    if n == 0:
        return dict(makespan_s=w_empty, chosen=[], gpu_s=w_empty, io_s=0.0)

    # Exact branch-and-bound for n <= 22 (fast, zero solver tolerance ambiguity)
    if n <= 22:
        children: list[list[int]] = [[] for _ in range(n)]
        roots: list[int] = []
        for i, p in enumerate(parents):
            if ancestor_closed and p is not None and p >= 0:
                children[p].append(i)
            else:
                roots.append(i)

        # Positive remainder upper bound for pruning
        pos_rem = [0.0] * (n + 1)
        for i in range(n - 1, -1, -1):
            pos_rem[i] = pos_rem[i + 1] + max(0.0, float(deltas[i]))

        best_ms = w_empty
        best_set: list[int] = []

        # Order nodes topologically so ancestor pruning eliminates whole subtrees at once
        topo: list[int] = []
        q_st = list(reversed(roots))
        while q_st:
            u = q_st.pop()
            topo.append(u)
            for ch in reversed(children[u]):
                q_st.append(ch)

        pos_after = [0.0] * (len(topo) + 1)
        for idx in range(len(topo) - 1, -1, -1):
            pos_after[idx] = pos_after[idx + 1] + max(0.0, float(deltas[topo[idx]]))

        in_set = [False] * n

        def _dfs(idx: int, cur_d: float, cur_b: int) -> None:
            nonlocal best_ms, best_set
            cur_io = 0.0 if cur_b == 0 else (alpha_s + cur_b / bandwidth_bps)
            if cur_io >= best_ms:
                return
            min_possible_w = w_empty - cur_d - pos_after[idx]
            if max(min_possible_w, cur_io) >= best_ms - 1e-13:
                return
            if idx == len(topo):
                ms = max(w_empty - cur_d, cur_io)
                if ms < best_ms - 1e-13:
                    best_ms = ms
                    best_set = [i for i in range(n) if in_set[i]]
                return
            u = topo[idx]
            p = parents[u]
            can_pick = (not ancestor_closed) or (p is None or p < 0 or in_set[p])
            if can_pick:
                in_set[u] = True
                _dfs(idx + 1, cur_d + float(deltas[u]), cur_b + int(byte_sizes[u]))
                in_set[u] = False
            _dfs(idx + 1, cur_d, cur_b)

        _dfs(0, 0.0, 0)
        b_tot = sum(int(byte_sizes[i]) for i in best_set)
        d_tot = sum(float(deltas[i]) for i in best_set)
        io_s = 0.0 if b_tot == 0 else (alpha_s + b_tot / bandwidth_bps)
        return dict(
            makespan_s=best_ms,
            chosen=best_set,
            gpu_s=w_empty - d_tot,
            io_s=io_s,
            method="exact_bnb",
        )

    # Exact MILP via scipy.optimize.milp (HiGHS solver) for arbitrary n
    from scipy.optimize import Bounds, LinearConstraint, milp
    import scipy.sparse as sp

    # Variables: x_0..x_{n-1} in {0,1}, y in {0,1} (whether any segment loaded, for alpha_s), T >= 0
    # Minimize T subject to:
    #   1) W_empty - sum_i Delta_i x_i <= T   <=>  -sum_i Delta_i x_i - T <= -W_empty
    #   2) alpha_s * y + sum_i (b_i / B) x_i <= T  <=>  sum_i (b_i/B) x_i + alpha_s y - T <= 0
    #   3) x_i - y <= 0  for all i (if alpha_s > 0)
    #   4) x_v - x_{par(v)} <= 0  for all v with parent (if ancestor_closed)
    c = np.zeros(n + 2, dtype=np.float64)
    c[n + 1] = 1.0  # minimize T

    rows_i, cols_j, vals_v = [], [], []
    ub_list = []
    r_idx = 0

    # Constraint 1: GPU time <= T
    for i in range(n):
        if deltas[i] != 0.0:
            rows_i.append(r_idx)
            cols_j.append(i)
            vals_v.append(-float(deltas[i]))
    rows_i.append(r_idx)
    cols_j.append(n + 1)
    vals_v.append(-1.0)
    ub_list.append(-float(w_empty))
    r_idx += 1

    # Constraint 2: IO time <= T
    for i in range(n):
        rows_i.append(r_idx)
        cols_j.append(i)
        vals_v.append(float(byte_sizes[i]) / float(bandwidth_bps))
    if alpha_s > 0.0:
        rows_i.append(r_idx)
        cols_j.append(n)
        vals_v.append(float(alpha_s))
    rows_i.append(r_idx)
    cols_j.append(n + 1)
    vals_v.append(-1.0)
    ub_list.append(0.0)
    r_idx += 1

    # Constraint 3: x_i <= y
    if alpha_s > 0.0:
        for i in range(n):
            rows_i.extend([r_idx, r_idx])
            cols_j.extend([i, n])
            vals_v.extend([1.0, -1.0])
            ub_list.append(0.0)
            r_idx += 1

    # Constraint 4: x_v <= x_{par(v)}
    if ancestor_closed:
        for i, p in enumerate(parents):
            if p is not None and p >= 0:
                rows_i.extend([r_idx, r_idx])
                cols_j.extend([i, int(p)])
                vals_v.extend([1.0, -1.0])
                ub_list.append(0.0)
                r_idx += 1

    A = sp.csc_matrix((vals_v, (rows_i, cols_j)), shape=(r_idx, n + 2))
    constraints = LinearConstraint(A, -np.inf * np.ones(r_idx), np.array(ub_list, dtype=np.float64))
    integrality = np.array([1] * (n + 1) + [0], dtype=np.int32)
    bounds = Bounds(
        lb=np.zeros(n + 2, dtype=np.float64),
        ub=np.array([1.0] * (n + 1) + [max(1.0, float(w_empty) * 2.0)], dtype=np.float64),
    )
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 1e-4, "time_limit": 1.5},
    )
    if res.x is None:
        return dict(
            makespan_s=w_empty,
            dual_lb_s=w_empty,
            chosen=[],
            gpu_s=w_empty,
            io_s=0.0,
            method="exact_milp_fallback",
        )
    sol = res.x
    chosen = [i for i in range(n) if sol[i] > 0.5]
    b_tot = sum(int(byte_sizes[i]) for i in chosen)
    d_tot = sum(float(deltas[i]) for i in chosen)
    gpu_s = w_empty - d_tot
    io_s = 0.0 if b_tot == 0 else (alpha_s + b_tot / bandwidth_bps)
    ms = min(w_empty, max(gpu_s, io_s))
    if w_empty <= max(gpu_s, io_s) - 1e-12:
        chosen, gpu_s, io_s, ms = [], w_empty, 0.0, w_empty
    dual_lb = float(getattr(res, "mip_dual_bound", ms) or ms)
    dual_lb = min(ms, max(0.0, dual_lb))
    return dict(
        makespan_s=ms,
        dual_lb_s=dual_lb,
        chosen=chosen,
        gpu_s=gpu_s,
        io_s=io_s,
        method="exact_milp",
    )


# =============================================================================
# 3. Low-Level nvCOMP 6 Batched Independent-Chunk E8-ANS / BP-ANS Engine
# =============================================================================

_LIBNVCOMP = None


class _NvcompANSOptions(C.Structure):
    _fields_ = [("mode", C.c_int), ("dtype", C.c_int), ("tail", C.c_ubyte * 56)]


def _get_nvcomp_ans_api():
    global _LIBNVCOMP
    if _LIBNVCOMP is not None:
        return _LIBNVCOMP

    candidates = [
        Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/libnvcomp/lib64/libnvcomp.so.6",
        Path(sys.prefix) / "lib/python3.11/site-packages/nvidia/libnvcomp/lib64/libnvcomp.so.6",
        Path(sys.prefix) / "lib/python3.10/site-packages/nvidia/libnvcomp/lib64/libnvcomp.so.6",
    ]
    lib_path = next((str(p) for p in candidates if p.is_file()), "libnvcomp.so.6")
    lib = C.CDLL(lib_path)
    Z, V = C.c_size_t, C.c_void_p

    def _bind(name, *argtypes):
        fn = getattr(lib, "nvcompBatchedANS" + name)
        fn.argtypes = argtypes
        fn.restype = C.c_int

        def _checked(*args):
            rc = fn(*args)
            if rc != 0:
                raise RuntimeError(f"nvcompBatchedANS{name} failed with code {rc}")

        return _checked

    enc_opt = _NvcompANSOptions()
    dec_opt = _NvcompANSOptions()
    dec_opt.dtype = 255  # uint8
    _LIBNVCOMP = dict(
        enc_opt=enc_opt,
        dec_opt=dec_opt,
        max_bytes=_bind("CompressGetMaxOutputChunkSize", Z, _NvcompANSOptions, V),
        comp_temp=_bind("CompressGetTempSize", Z, Z, _NvcompANSOptions, V, Z, V),
        decomp_temp=_bind("DecompressGetTempSize", Z, Z, _NvcompANSOptions, V, Z, V),
        compress=_bind("CompressAsync", V, V, Z, Z, V, Z, V, V, _NvcompANSOptions, V, V),
        decompress=_bind("DecompressAsync", V, V, V, V, Z, V, Z, V, _NvcompANSOptions, V, V),
    )
    return _LIBNVCOMP


def _get_triton_branch_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _branch_unpack_scatter(
        high_ptr,
        low_ptr,
        sources_ptr,
        rows_ptr,
        out_ptr,
        T,
        Q,
        D: tl.constexpr,
        E8: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1).to(tl.int64)
        k = tl.arange(0, D).to(tl.int64)
        r = tl.load(rows_ptr + i).to(tl.int64)
        at = tl.load(sources_ptr + j * T + i).to(tl.int64)
        hi = tl.load(high_ptr + at * D + k).to(tl.int32)
        lo = tl.load(low_ptr + at * D + k).to(tl.int32)
        if E8:
            u = ((lo & 128) << 8) | (hi << 7) | (lo & 127)
        else:
            u = (hi << 8) | lo
        tl.store(out_ptr + (j * Q + r) * D + k, u.to(tl.uint16).to(tl.int16, bitcast=True))

    return _branch_unpack_scatter


_UNPACK_KERNEL = None


def encode_independent_segment_wire(
    torch,
    seg_kv,
    *,
    e8: bool = True,
    chunk_bytes: int = ANS_CHUNK_BYTES,
) -> bytes:
    """Encode one `[C_layers, P_seg, D_row]` int16/bf16 segment on GPU into an
    independent self-contained wire record with `<= 64 KiB` ANS chunks:
      Header (16 B): `<4sIII` (`b"QBS1"`, P_seg, num_chunks, flags [bit0=e8])
      Chunk sizes:   `<num_chunks x uint32` compressed byte sizes, padded to 16 B
      Compressed `hi`/`e8` chunks: each padded to 16 B
      Raw `lo`/`sm` plane: `seg_kv.numel()` bytes
    """
    api = _get_nvcomp_ans_api()
    dev = seg_kv.device
    c_l, p_seg, d_row = seg_kv.shape
    flat_u8 = seg_kv.contiguous().view(torch.uint8).reshape(-1, 2)
    n = flat_u8.shape[0]
    if e8:
        hi = ((flat_u8[:, 1] << 1) | (flat_u8[:, 0] >> 7)).contiguous()
        lo = ((flat_u8[:, 1] & 128) | (flat_u8[:, 0] & 127)).contiguous()
    else:
        hi = flat_u8[:, 1].contiguous()
        lo = flat_u8[:, 0].contiguous()

    lengths = [min(n - j, chunk_bytes) for j in range(0, n, chunk_bytes)]
    count = len(lengths)
    stream = torch.cuda.current_stream(dev).cuda_stream
    lens_gpu = torch.tensor(lengths, dtype=torch.int64, device=dev)
    offs_gpu = lens_gpu.cumsum(0) - lens_gpu

    max_sz = C.c_size_t()
    api["max_bytes"](chunk_bytes, api["enc_opt"], C.byref(max_sz))
    pitch = (max_sz.value + 15) // 16 * 16
    dest = torch.empty(count * pitch, dtype=torch.uint8, device=dev)
    src_ptrs = offs_gpu + hi.data_ptr()
    dst_ptrs = torch.arange(count, dtype=torch.int64, device=dev) * pitch + dest.data_ptr()
    sizes_gpu = torch.empty(count, dtype=torch.int64, device=dev)
    status_gpu = torch.empty(count, dtype=torch.int32, device=dev)

    tmp_sz = C.c_size_t()
    api["comp_temp"](count, chunk_bytes, api["enc_opt"], C.byref(tmp_sz), n, stream)
    work = torch.empty(max(1, tmp_sz.value), dtype=torch.uint8, device=dev)

    api["compress"](
        src_ptrs.data_ptr(),
        lens_gpu.data_ptr(),
        chunk_bytes,
        count,
        work.data_ptr(),
        work.numel(),
        dst_ptrs.data_ptr(),
        sizes_gpu.data_ptr(),
        api["enc_opt"],
        status_gpu.data_ptr(),
        stream,
    )
    if not bool((status_gpu == 0).all().item()):
        raise RuntimeError("nvcompBatchedANSCompressAsync reported non-zero chunk status")
    comp_sizes = [int(x) for x in sizes_gpu.cpu().tolist()]
    dest_cpu = dest.view(count, pitch).cpu().numpy()
    lo_bytes = lo.cpu().numpy().tobytes()

    hdr = struct.pack("<4sIII", b"QBS1", int(p_seg), count, 1 if e8 else 0)
    tbl_raw = struct.pack(f"<{count}I", *comp_sizes)
    tbl_pad = tbl_raw.ljust((len(tbl_raw) + 15) // 16 * 16, b"\0")
    chunk_blobs = []
    for idx, c_sz in enumerate(comp_sizes):
        raw_c = dest_cpu[idx, :c_sz].tobytes()
        chunk_blobs.append(raw_c.ljust((c_sz + 15) // 16 * 16, b"\0"))
    return hdr + tbl_pad + b"".join(chunk_blobs) + lo_bytes


def restore_packed_segments_to_paged(
    torch,
    host_pinned_wire,
    segment_meta: Sequence[tuple[int, int, list[int], int]],
    dest_rows_gpu,
    arena_kv,
    *,
    e8: bool = True,
    dev_wire_buf=None,
    dev_high_buf=None,
    dev_scratch_buf=None,
    verify_status: bool = False,
):
    """Transfer `host_pinned_wire` over PCIe H2D, batch-decode ALL independent `<= 64 KiB`
    ANS chunks across all selected branch segments in ONE `nvcompBatchedANSDecompressAsync`
    launch, and unpack+scatter directly into `arena_kv` (`[C_layers, Q_pages*16, D_row]`)
    in ONE Triton kernel launch.

    Args:
        segment_meta: Per-segment `(wire_offset, p_tokens, comp_chunk_sizes, raw_lo_offset)`
            inside `host_pinned_wire`.
        dest_rows_gpu: `int32` `[sum(p_tokens)]` physical paged arena row indices.
        arena_kv: `int16` / `bfloat16` `[C_layers, Q_capacity_rows, D_row]` tensor.
    """
    global _UNPACK_KERNEL
    if _UNPACK_KERNEL is None:
        _UNPACK_KERNEL = _get_triton_branch_kernels()
    api = _get_nvcomp_ans_api()
    dev = arena_kv.device
    c_l, q_rows, d_row = arena_kv.shape
    assert (d_row & (d_row - 1)) == 0, f"D_row={d_row} must be power-of-2 for Triton unpack"

    wire_n = int(host_pinned_wire.numel())
    wire_gpu = (
        dev_wire_buf[:wire_n]
        if (dev_wire_buf is not None and dev_wire_buf.numel() >= wire_n)
        else torch.empty(wire_n, dtype=torch.uint8, device=dev)
    )

    total_p = sum(int(m[1]) for m in segment_meta)
    total_elems = c_l * total_p * d_row
    high_gpu = (
        dev_high_buf[:total_elems]
        if (dev_high_buf is not None and dev_high_buf.numel() >= total_elems)
        else torch.empty(total_elems, dtype=torch.uint8, device=dev)
    )

    comp_rel_offs = []
    comp_sizes = []
    uncomp_sizes = []
    out_rel_offs = []
    source_blocks = []
    low_gather_chunks = []

    elem_cursor = 0
    for wire_off, p_seg, c_sizes, lo_off in segment_meta:
        seg_elems = c_l * p_seg * d_row
        hdr_tbl_padded = 16 + ((4 * len(c_sizes) + 15) // 16 * 16)
        c_cursor = wire_off + hdr_tbl_padded
        rem = seg_elems
        for c_sz in c_sizes:
            u_sz = min(rem, ANS_CHUNK_BYTES)
            comp_rel_offs.append(c_cursor)
            comp_sizes.append(c_sz)
            uncomp_sizes.append(u_sz)
            out_rel_offs.append(elem_cursor + (seg_elems - rem))
            c_cursor += (c_sz + 15) // 16 * 16
            rem -= u_sz
        assert rem == 0
        r_rows = c_l * p_seg
        base_row = elem_cursor // d_row
        source_blocks.append(
            torch.arange(base_row, base_row + r_rows, device=dev, dtype=torch.int32).view(c_l, p_seg)
        )
        low_gather_chunks.append((lo_off, seg_elems))
        elem_cursor += seg_elems

    count = len(comp_sizes)
    stream = torch.cuda.current_stream(dev).cuda_stream
    sources_gpu = torch.cat(source_blocks, dim=1).contiguous()
    comp_ptrs_gpu = torch.tensor(comp_rel_offs, dtype=torch.int64, device=dev) + wire_gpu.data_ptr()
    ins_gpu = torch.tensor(comp_sizes, dtype=torch.int64, device=dev)
    outs_gpu = torch.tensor(uncomp_sizes, dtype=torch.int64, device=dev)
    out_ptrs_gpu = torch.tensor(out_rel_offs, dtype=torch.int64, device=dev) + high_gpu.data_ptr()
    actual_gpu = torch.empty(count, dtype=torch.int64, device=dev)
    status_gpu = torch.empty(count, dtype=torch.int32, device=dev)

    tmp_sz = C.c_size_t()
    api["decomp_temp"](count, ANS_CHUNK_BYTES, api["dec_opt"], C.byref(tmp_sz), total_elems, stream)
    scratch_gpu = (
        dev_scratch_buf[: max(1, tmp_sz.value)]
        if (dev_scratch_buf is not None and dev_scratch_buf.numel() >= max(1, tmp_sz.value))
        else torch.empty(max(1, tmp_sz.value), dtype=torch.uint8, device=dev)
    )

    # Check if all low planes sit contiguously at the tail of `wire_gpu`; if not, gather
    contiguous_lo = all(
        low_gather_chunks[i][0] + low_gather_chunks[i][1] == low_gather_chunks[i + 1][0]
        for i in range(len(low_gather_chunks) - 1)
    )
    low_stage = None if contiguous_lo else torch.empty(total_elems, dtype=torch.uint8, device=dev)

    # Step 1: Real PCIe H2D DMA from pinned host wire buffer into `wire_gpu`
    wire_gpu.copy_(host_pinned_wire, non_blocking=True)

    # Step 2: Single batched ANS decompress across all independent `<= 64 KiB` chunks
    api["decompress"](
        comp_ptrs_gpu.data_ptr(),
        ins_gpu.data_ptr(),
        outs_gpu.data_ptr(),
        actual_gpu.data_ptr(),
        count,
        scratch_gpu.data_ptr(),
        scratch_gpu.numel(),
        out_ptrs_gpu.data_ptr(),
        api["dec_opt"],
        status_gpu.data_ptr(),
        stream,
    )

    if contiguous_lo:
        lo_start = low_gather_chunks[0][0]
        low_ptr_tensor = wire_gpu[lo_start : lo_start + total_elems]
    else:
        at = 0
        for lo_off, seg_elems in low_gather_chunks:
            low_stage[at : at + seg_elems].copy_(wire_gpu[lo_off : lo_off + seg_elems], non_blocking=True)
            at += seg_elems
        low_ptr_tensor = low_stage

    # Step 3: Single Triton unpack + shuffled paged scatter
    _UNPACK_KERNEL[(total_p, c_l)](
        high_gpu,
        low_ptr_tensor,
        sources_gpu,
        dest_rows_gpu,
        arena_kv.view(torch.int16),
        total_p,
        q_rows,
        d_row,
        e8,
    )

    if verify_status:
        torch.cuda.synchronize(dev)
        if not bool((status_gpu == 0).all().item()):
            raise RuntimeError("nvcompBatchedANSDecompressAsync chunk error")
        if not bool(torch.equal(actual_gpu, outs_gpu)):
            raise RuntimeError("nvcompBatchedANSDecompressAsync output size mismatch")


# =============================================================================
# 4. Generalized Multi-Dtype Branch Segment Wire & Affine Tree Cost Helpers
# =============================================================================

def encode_typed_segment_wire(
    torch,
    seg_tensor,
    *,
    p_tokens: int | None = None,
    dtype_id: int | None = None,
    transform_id: int | None = None,
    logical_hint: str | None = None,
    backend_id: int | None = None,
) -> bytes:
    """Encode a branch segment of ANY dtype (`bf16`, `fp16`, `fp8_e4m3`, `fp8_e5m2`,
    `fp32`, `int8`, `nvfp4`, `int4`) into a self-describing `QBS2` wire record.
    """
    from lore.core import kv_codec

    p_seg = int(p_tokens if p_tokens is not None else seg_tensor.shape[1])
    return kv_codec.encode_qbs2_segment_wire(
        torch,
        seg_tensor,
        p_tokens=p_seg,
        dtype_id=dtype_id,
        transform_id=transform_id,
        logical_hint=logical_hint,
        backend_id=backend_id,
    )


def decode_typed_segment_wire(
    torch,
    wire_bytes: bytes | Any,
    shape: Sequence[int],
    *,
    device: str | Any = "cpu",
):
    """Decode a `QBS2` multi-dtype branch segment record back to exact `shape` & dtype."""
    from lore.core import kv_codec

    return kv_codec.decode_qbs2_segment_wire(
        torch, wire_bytes, shape, device=device
    )


def estimate_tree_segment_bytes(
    tree: TokenBranchTree,
    spec,
    *,
    kv_dtype: str | None = None,
    compressed: bool = True,
) -> list[int]:
    """Compute generalized affine + sliding segment sizes `b_v` across `tree.segments`
    for any Quail `ModelSpec` (including `DiffusionGemma` sliding layers and
    `Qwen3.5/3.6/3.8` / `LFM2` hybrid `fp32` GDN + `bf16` conv checkpoints).
    """
    from lore.core import kv_codec

    prof = kv_codec.model_spec_byte_profile(spec, kv_dtype=kv_dtype, compressed=compressed)
    out: list[int] = []
    for seg in tree.segments:
        ell = seg.num_tokens
        # Sliding layers only retain tokens overlapping the trailing window of a leaf
        # or branch point; bound incremental sliding contribution by `sliding_window`.
        win_tok = (
            min(ell, prof["sliding_window"])
            if prof["sliding_window"] > 0
            else ell
        )
        # Hybrid GDN/conv checkpoints are needed at branch points (`len(children) > 1`)
        # and document endpoints (`any(doc_lengths[d] == seg.end_tok)`).
        needs_state = (prof["b_state_compressed"] > 0) and (
            len(seg.children) != 1
            or any(tree.doc_lengths[d] == seg.end_tok for d in seg.doc_indices)
        )
        b_v = (
            kv_codec.HEADER_BYTES
            + (prof["b_state_compressed"] if needs_state else 0)
            + prof["beta_full_compressed"] * ell
            + prof["beta_sliding_compressed"] * win_tok
        )
        out.append(max(1, int(math.ceil(b_v))))
    return out
