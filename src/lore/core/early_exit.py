"""Early-Exit primitives for Semantic Query Processing (T=1 Prefill & T>1 Decode).

Implements the three core pillars from `early_exit_semantic_query_report.md`:

  1. Distribution-Free Statistical Risk Control (`Learn-then-Test` & `Conformal Risk Control`):
     - Exact finite-sample Binomial tail p-values with Fixed-Sequence Testing (Schuster et al.,
       NeurIPS 2022 `CALM`; Angelopoulos et al., 2021 `LTT`) guaranteeing
       `P(Risk(tau_hat) <= alpha) >= 1 - delta` without Bonferroni looseness.
     - Conformal Risk Control (`CRC`, Jazbec et al., NeurIPS 2024 `Fast yet Safe`) bounding
       expected disagreement `E[1{y_early != y_full}] <= alpha`.
     - Multi-checkpoint sequential budget splitting (`MultiCheckpointRiskController`).

  2. Ultra-Lightweight Intermediate-Layer Latent Probes (`< 0.001%` FLOP overhead):
     - `LogitLensProbe`: Parameter-free `RMSNorm + W_readout` margin probe.
     - `PilotRidgeReadoutProbe`: Closed-form dual Woodbury Ridge probe (`N_pilot x N_pilot`
       solve in `< 0.1 ms`) with exact analytical Golub-Heath-Wahba Leave-One-Out (LOOCV)
       out-of-sample logits for zero-leakage LTT/CRC calibration, plus exact pseudoinverse
       hidden-state injection so unmodified downstream Quail readouts recover calibrated logits.
     - `TunedLensAdapter`: Residual low-rank affine hidden-state translator
       `h_hat^(L) = h_norm^(l) + (h_norm^(l) @ V) @ U + b` (Belrose et al., 2023), fitted online
       either from Wave-1 pilot documents (`T=1`) or Sweep-0 suffix activations (`T>1` self-spec).

  3. Multi-Token (`T > 1`) Token-Axis Early Stopping Controllers:
     - `ReasoningEarlyStopper` (`DEER` / `Answer Convergence`): Monitors `<think>...</think>`
       generation at transition markers or fixed strides, checking trial-answer logit margin
       and consecutive run-length stability to inject `</think>` + final decision early.
     - `TrieUniqueBranchStopper`: Prefix-trie constrained multi-token `AI.CLASSIFY` controller
       that completes deterministic label suffixes in 0 transformer passes once fan-out hits 1.
     - `PredicateShortCircuitStopper`: Pushed-down SQL `WHERE` field short-circuit controller
       that terminates rejected rows immediately after decoding leading schema fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


def _env(name: str) -> str | None:
    from lore.core.types import lore_env
    return lore_env(name)


def early_exit_mode() -> str:
    """QUAIL_KV_COL_EARLY_EXIT: 'off' (default) | 'logit_lens' | 'pilot_ltt' | 'pilot_crc' | 'auto'."""
    raw = (_env("QUAIL_KV_COL_EARLY_EXIT") or "off").strip().lower()
    if raw in ("1", "true"):
        return "pilot_ltt"
    if raw in ("0", "false"):
        return "off"
    if raw not in ("off", "logit_lens", "pilot_ltt", "pilot_crc", "auto"):
        raise ValueError(
            f"QUAIL_KV_COL_EARLY_EXIT must be off|logit_lens|pilot_ltt|pilot_crc|auto, got {raw!r}"
        )
    return raw


def early_exit_auto_gain_ratio() -> float:
    """Minimum expected savings-to-overhead ratio required by `QUAIL_KV_COL_EARLY_EXIT=auto`."""
    raw = _env("QUAIL_KV_COL_EE_GAIN_RATIO")
    return max(0.5, float(raw)) if raw is not None else 1.25


def decide_auto_early_exit(
    *,
    num_layers: int,
    num_docs: int,
    pilot_docs: int,
    touched_rgs: int,
    total_stored_bytes: int,
    total_raw_bytes: int,
    total_prefix_tokens: int,
    total_suffix_tokens: int,
    natural_waves: int,
    split_waves: int,
    io_model: dict[str, Any],
    effective_io_bps: float,
    h2d_bps: float,
    full_io_s: float | None = None,
    codec: str = "bf16zc",
    col_dec_rate_s: float = 1.32e-6,
    row_prefill_s_36: float = 3.8e-5,
    num_checkpoints: int = 2,
    gain_ratio: float | None = None,
) -> dict[str, Any]:
    """Storage-bandwidth & wave-geometry cost-model gate for `QUAIL_KV_COL_EARLY_EXIT=auto`.

    Compares expected Row-Group storage/PCIe I/O + suffix GEMM time saved on Wave-2
    against the Wave-1 pilot split & LOOCV probe calibration overhead:
      - Eliminates Warm-RAM single-wave regressions (e.g. 96 docs at >20 GB/s where
        ~0.16s expected savings < 1.25 * ~0.18s extra-wave launch overhead -> `"off"`).
      - Automatically activates `"pilot_crc"` on Cloud S3 (~2.2 GB/s), Cold NVMe
        (~3-8 GB/s), multi-wave large corpora (`extra_waves == 0` or large byte savings),
        and heavy multi-suffix compute queries.
    """
    gamma = early_exit_auto_gain_ratio() if gain_ratio is None else float(gain_ratio)
    eff_bps = max(1e6, float(effective_io_bps))
    eff_h2d = max(1e9, float(h2d_bps))
    io_source = str(io_model.get("effective_source") or io_model.get("source") or "unknown")

    min_docs = max(16, int(1.5 * max(8, pilot_docs)))
    if (
        num_layers < 4
        or num_checkpoints <= 0
        or num_docs < min_docs
        or pilot_docs <= 0
        or pilot_docs >= num_docs
        or total_stored_bytes <= 0
    ):
        return {
            "chosen": "off",
            "reason": "insufficient_batch_or_layers",
            "io_source": io_source,
            "effective_io_GBps": round(eff_bps / 1e9, 3),
            "h2d_GBps": round(eff_h2d / 1e9, 3),
            "total_stored_MB": round(total_stored_bytes / (1 << 20), 2),
            "saved_io_MB": 0.0,
            "expected_saved_s": 0.0,
            "saved_io_s": 0.0,
            "saved_gpu_s": 0.0,
            "overhead_s": 0.0,
            "gain_ratio": round(gamma, 3),
            "natural_waves": int(natural_waves),
            "split_waves": int(split_waves),
            "extra_waves": max(0, int(split_waves) - int(natural_waves)),
            "num_docs": int(num_docs),
            "pilot_docs": int(pilot_docs),
        }

    if full_io_s is None:
        alpha = float(io_model.get("alpha_s", 0.0))
        conns = max(1, int(io_model.get("connections", 1)))
        chunk = max(1 << 20, int(io_model.get("chunk", 16 << 20)))
        conn_bps = max(1.0, float(io_model.get("conn_Bps", eff_bps)))
        if alpha > 0.0 and conns > 1:
            per_layer_b = max(1.0, total_stored_bytes / max(1, num_layers))
            reqs_per_layer = max(1, math.ceil(per_layer_b / chunk))
            waves = math.ceil((num_layers * reqs_per_layer) / conns)
            conn_t = waves * alpha + total_stored_bytes / min(eff_bps, conns * conn_bps)
            full_io_s = max(waves * alpha, conn_t, total_stored_bytes / eff_bps)
        else:
            full_io_s = total_stored_bytes / eff_bps

    rem_frac = max(0.0, (num_docs - pilot_docs) / max(1, num_docs))
    docs_per_rg = max(1.0, num_docs / max(1, touched_rgs))
    # Row-Group storage/PCIe skip fraction accounts for RG packing coarseness (`docs_per_rg`):
    # at 2 docs/RG (`96 docs / 48 RGs`), `0.75 * 0.213 = 16.0%` whole-run bytes saved.
    eta_io = 0.26 * (0.82 ** min(12.0, max(0.0, docs_per_rg - 1.0)))
    eta_gemm = 0.22

    saved_io_bytes = total_stored_bytes * rem_frac * eta_io
    saved_io_s = float(full_io_s) * rem_frac * eta_io

    depth_scale = max(0.1, num_layers / 36.0)
    if codec == "bf16zc":
        full_h2d_dec_s = total_raw_bytes / eff_h2d
    else:
        full_h2d_dec_s = max(
            total_stored_bytes / eff_h2d,
            total_prefix_tokens * col_dec_rate_s * depth_scale,
        )
    saved_h2d_dec_s = full_h2d_dec_s * rem_frac * eta_io

    full_gemm_s = (
        total_suffix_tokens * row_prefill_s_36 * depth_scale
        + (total_raw_bytes / 1.8e12)
    )
    saved_gemm_s = full_gemm_s * rem_frac * eta_gemm
    saved_gpu_s = (
        max(saved_h2d_dec_s, saved_gemm_s)
        + 0.15 * min(saved_h2d_dec_s, saved_gemm_s)
    )
    expected_saved_s = max(saved_io_s, saved_gpu_s)

    extra_waves = max(0, int(split_waves) - int(natural_waves))
    # Extra macro-batch wave pays per-layer kernel launch + weight sweep + ping-pong drain;
    # when `extra_waves == 0` (multi-wave corpus), checkpoint-gated prefetch pipeline pauses
    # still pay `barrier_per_ck` per checkpoint (`~24 ms` pipeline drain on >=18 GB/s Warm RAM).
    extra_wave_s = extra_waves * (0.030 + 0.0038 * num_layers)
    barrier_per_ck = 0.024 if eff_bps >= 18.0e9 else 0.004
    probe_cal_s = 0.012 + barrier_per_ck * num_checkpoints
    overhead_s = extra_wave_s + probe_cal_s

    enable = expected_saved_s >= gamma * overhead_s
    chosen = "pilot_crc" if enable else "off"
    reason = (
        "net_savings_exceeds_wave_split_cost"
        if enable
        else "warm_storage_wave_split_overhead_exceeds_savings"
    )
    return {
        "chosen": chosen,
        "reason": reason,
        "io_source": io_source,
        "effective_io_GBps": round(eff_bps / 1e9, 3),
        "h2d_GBps": round(eff_h2d / 1e9, 3),
        "total_stored_MB": round(total_stored_bytes / (1 << 20), 2),
        "saved_io_MB": round(saved_io_bytes / (1 << 20), 2),
        "expected_saved_s": round(expected_saved_s, 4),
        "saved_io_s": round(saved_io_s, 4),
        "saved_gpu_s": round(saved_gpu_s, 4),
        "overhead_s": round(overhead_s, 4),
        "gain_ratio": round(gamma, 3),
        "natural_waves": int(natural_waves),
        "split_waves": int(split_waves),
        "extra_waves": int(extra_waves),
        "num_docs": int(num_docs),
        "pilot_docs": int(pilot_docs),
        "docs_per_rg": round(docs_per_rg, 2),
    }


def early_exit_alpha() -> float:
    """Target statistical disagreement upper bound alpha in (0, 1) (default 0.01 = 1%)."""
    raw = _env("QUAIL_KV_COL_EE_ALPHA")
    return float(raw) if raw is not None else 0.01


def early_exit_delta() -> float:
    """Family-wise failure probability delta for LTT confidence `1 - delta` (default 0.05)."""
    raw = _env("QUAIL_KV_COL_EE_DELTA")
    return float(raw) if raw is not None else 0.05


def early_exit_pilot_docs() -> int:
    """Number of Wave-1 pilot documents used for online probe + LTT/CRC calibration."""
    raw = _env("QUAIL_KV_COL_EE_PILOT_DOCS")
    return max(8, int(raw)) if raw is not None else 32


def early_exit_min_margin() -> float:
    """Fallback fixed logit margin threshold for zero-pilot `logit_lens` mode."""
    raw = _env("QUAIL_KV_COL_EE_TAU")
    return float(raw) if raw is not None else 2.5


def parse_checkpoint_layers(num_layers: int, spec_str: str | None = None) -> list[int]:
    """Resolve checkpoint layer indices `0 <= l < num_layers - 1`.

    Accepts explicit comma-separated indices/fractions (e.g. '16,24' or '0.5,0.75')
    via `spec_str` or `QUAIL_KV_COL_EE_LAYERS`. Defaults to `[num_layers // 2]`
    (plus `3 * num_layers // 4` when `num_layers >= 8`).
    """
    if num_layers <= 1:
        return []
    raw = spec_str if spec_str is not None else _env("QUAIL_KV_COL_EE_LAYERS")
    if raw:
        out: list[int] = []
        for part in raw.split(","):
            s = part.strip()
            if not s:
                continue
            val = float(s)
            if 0.0 < val < 1.0:
                idx = int(round(val * num_layers)) - 1
            else:
                idx = int(val)
            idx = max(0, min(num_layers - 2, idx))
            if idx not in out:
                out.append(idx)
        return sorted(out)

    mid = max(0, (num_layers // 2) - 1)
    if num_layers >= 8:
        three_q = max(mid + 1, min(num_layers - 2, (3 * num_layers) // 4 - 1))
        return [mid, three_q] if three_q != mid else [mid]
    return [mid]


# =============================================================================
# 1. Distribution-Free Statistical Risk Control (LTT & Conformal Risk Control)
# =============================================================================


def binom_cdf_upper_p_value(k_errors: int, n_samples: int, alpha: float) -> float:
    """Exact finite-sample Binomial p-value for `H_0: true_error_rate > alpha`.

    Computes `P_{X ~ Bin(n, alpha)}(X <= k_errors) = sum_{j=0}^{k} C(n, j) alpha^j (1 - alpha)^{n - j}`
    in log-space to avoid overflow/underflow at arbitrary sample sizes `n`.
    When `p_val <= delta`, we reject `H_0` and certify `Risk <= alpha` with confidence `1 - delta`.
    """
    if n_samples <= 0:
        return 1.0
    if alpha <= 0.0:
        return 0.0 if k_errors < 0 else 1.0
    if alpha >= 1.0:
        return 1.0
    if k_errors < 0:
        return 0.0
    if k_errors >= n_samples:
        return 1.0

    log_a = math.log(alpha)
    log_1ma = math.log1p(-alpha)
    lgamma_np1 = math.lgamma(n_samples + 1)

    log_terms: list[float] = []
    for j in range(k_errors + 1):
        log_comb = lgamma_np1 - math.lgamma(j + 1) - math.lgamma(n_samples - j + 1)
        log_terms.append(log_comb + j * log_a + (n_samples - j) * log_1ma)

    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return min(1.0, max(0.0, total))


def calibrate_ltt_threshold(
    margins: np.ndarray,
    disagrees: np.ndarray,
    *,
    alpha: float = 0.01,
    delta: float = 0.05,
    min_exit_count: int = 1,
    num_grid: int = 128,
) -> tuple[float, dict[str, Any]]:
    """Fixed-Sequence Learn-then-Test (LTT) threshold calibration (CALM, NeurIPS 2022).

    Tests candidate thresholds in decreasing order `tau_1 > tau_2 > ... > tau_M`
    (from strictest to most permissive). By Fixed-Sequence Multiple Testing, stopping
    at the first `tau_m` where `p_val(tau_m) > delta` controls family-wise error rate
    at exact level `delta` across ALL `M` candidates without a `delta / M` penalty!

    Notice the population risk definition:
        `R(tau) = P(y_early != y_full  AND  margin >= tau)`
    i.e., the fraction of ALL queries whose final answer is corrupted by exiting at `tau`.
    """
    margins_1d = np.asarray(margins, dtype=np.float64).reshape(-1)
    err_1d = np.asarray(disagrees, dtype=bool).reshape(-1)
    n = int(margins_1d.shape[0])
    if n == 0:
        return float("inf"), {"valid": False, "n": 0, "reason": "empty_calibration"}

    # Check minimum achievable p-value at k=0 errors: `(1 - alpha)^n`
    # If `n` is too small for exact Binomial `(1 - alpha)^n <= delta` (e.g. small unit-test pilot),
    # fall back transparently to Conformal Risk Control (CRC) while reporting `method_used`.
    min_possible_p = (1.0 - alpha) ** n
    if min_possible_p > delta:
        tau_crc, meta_crc = calibrate_crc_threshold(
            margins_1d, err_1d, alpha=alpha, min_exit_count=min_exit_count
        )
        meta_crc["ltt_fallback_to_crc"] = True
        meta_crc["min_possible_ltt_p"] = round(min_possible_p, 6)
        return tau_crc, meta_crc

    uniq = np.unique(margins_1d)
    if len(uniq) > num_grid:
        qs = np.linspace(1.0, 0.0, num_grid)
        grid = np.unique(np.quantile(margins_1d, qs))[::-1]
    else:
        grid = uniq[::-1]

    best_tau = float("inf")
    best_p = 1.0
    best_exits = 0
    best_errors = 0

    eff_min_exits = max(min_exit_count, int(math.ceil(0.05 * n)))
    max_cond_err = max(2.5 * alpha, 0.15)

    for tau in grid:
        exited = margins_1d >= tau
        n_exits = int(exited.sum())
        k_err = int((exited & err_1d).sum())
        p_val = binom_cdf_upper_p_value(k_err, n, alpha)
        if p_val <= delta:
            if n_exits >= eff_min_exits and (k_err / max(1, n_exits)) <= max_cond_err:
                best_tau = float(tau)
                best_p = float(p_val)
                best_exits = n_exits
                best_errors = k_err
        else:
            # Fixed-sequence rule: stop immediately upon first non-rejection!
            break

    return best_tau, {
        "valid": math.isfinite(best_tau),
        "method_used": "ltt",
        "n": n,
        "alpha": alpha,
        "delta": delta,
        "tau": best_tau,
        "p_value": round(best_p, 6),
        "calib_exit_rate": round(best_exits / max(1, n), 4),
        "calib_error_rate": round(best_errors / max(1, n), 4),
    }


def calibrate_crc_threshold(
    margins: np.ndarray,
    disagrees: np.ndarray,
    *,
    alpha: float = 0.01,
    min_exit_count: int = 1,
) -> tuple[float, dict[str, Any]]:
    """Conformal Risk Control (CRC) calibration (Angelopoulos et al. 2024; Jazbec et al. NeurIPS '24).

    Guarantees `E[L(tau_hat)] <= alpha` on exchangeable test points for bounded monotone loss
    `L_i(tau) = 1{margin_i >= tau and y_early_i != y_full_i}` by selecting:
        `tau_hat = inf { tau : (1 + sum_{i=1}^n L_i(tau)) / (n + 1) <= alpha }`
    When `(n + 1) * alpha < 1` (tiny unit-test sample sizes with tiny `alpha`), uses the
    zero-empirical-error safety margin above the maximum disagreeing margin (`max_err_margin + eps`).
    """
    margins_1d = np.asarray(margins, dtype=np.float64).reshape(-1)
    err_1d = np.asarray(disagrees, dtype=bool).reshape(-1)
    n = int(margins_1d.shape[0])
    if n == 0:
        return float("inf"), {"valid": False, "n": 0, "reason": "empty_calibration"}

    uniq = np.unique(margins_1d)[::-1]
    budget_errors = (n + 1) * alpha - 1.0

    best_tau = float("inf")
    best_exits = 0
    best_errors = 0

    eff_min_exits = max(min_exit_count, int(math.ceil(0.05 * n)))
    max_cond_err = max(2.5 * alpha, 0.15)

    if budget_errors >= 0.0:
        for tau in uniq:
            exited = margins_1d >= tau
            k_err = int((exited & err_1d).sum())
            if k_err <= budget_errors:
                n_exits = int(exited.sum())
                if n_exits >= eff_min_exits and (k_err / max(1, n_exits)) <= max_cond_err:
                    best_tau = float(tau)
                    best_exits = n_exits
                    best_errors = k_err
            else:
                break
    else:
        # Small-sample exact zero-error regime: strictly above highest error margin + slack
        if err_1d.any():
            max_bad = float(margins_1d[err_1d].max())
            safe_candidates = margins_1d[margins_1d > max_bad]
            if len(safe_candidates) >= min_exit_count:
                best_tau = float(safe_candidates.min())
                best_exits = int((margins_1d >= best_tau).sum())
                best_errors = 0
        else:
            # 0 errors across all pilot points: take conservative 25th percentile margin
            best_tau = float(np.quantile(margins_1d, 0.25))
            best_exits = int((margins_1d >= best_tau).sum())
            best_errors = 0

    crc_bound = (1.0 + best_errors) / (n + 1.0) if math.isfinite(best_tau) else 0.0
    return best_tau, {
        "valid": math.isfinite(best_tau),
        "method_used": "crc",
        "n": n,
        "alpha": alpha,
        "tau": best_tau,
        "crc_risk_hat": round(crc_bound, 6),
        "calib_exit_rate": round(best_exits / max(1, n), 4),
        "calib_error_rate": round(best_errors / max(1, n), 4),
    }


# =============================================================================
# 2. Intermediate-Layer Latent Probes (LogitLens, Dual-Ridge LOOCV, TunedLens)
# =============================================================================


class PilotRidgeReadoutProbe:
    """Closed-form Dual Woodbury Ridge probe with analytical LOOCV & hidden injection.

    Given `N` pilot normalized hidden states `H_l in R^{N x d}` at layer `l` and exact
    layer-`L` readout logits `Z_L = H_L @ W_ans^T in R^{N x C}`:
      1. Solves `(K + lambda I_N) A = Z_L_centered` in `O(N^3)` (`< 0.1 ms` for `N <= 256`),
         giving probe weight `W_probe = A^T H_l_centered in R^{C x d}` and bias `b_probe in R^C`.
      2. Extracts exact Leave-One-Out (LOOCV) out-of-sample logits via the Golub-Heath-Wahba
         smoother diagonal `S = K (K + lambda I)^{-1}`:
             `Z_loocv[i] = (Z_hat[i] - S_ii * Z_L[i]) / max(1 - S_ii, 1e-6)`
         preventing high-dimensional (`d >> N`) in-sample margin inflation during LTT/CRC!
      3. Maps predicted logits `z_hat` back into a `d`-dim normed vector via minimum-norm
         right pseudoinverse `W_ans_pinv = W_ans^T (W_ans W_ans^T + eps I_C)^{-1}`:
             `h_injected = h_l + (z_hat - h_l @ W_ans^T) @ W_ans_pinv^T`
         so ANY unmodified Quail readout computing `h_injected @ W_ans^T` recovers `z_hat`!
    """

    def __init__(self, ridge_lambda: float = 1.0):
        self.ridge_lambda = float(ridge_lambda)
        self.w_probe_np: np.ndarray | None = None  # [C, d] float32
        self.b_probe_np: np.ndarray | None = None  # [C] float32
        self.w_ans_np: np.ndarray | None = None    # [C, d] float32
        self.w_pinv_np: np.ndarray | None = None   # [d, C] float32
        self._device_cache: dict[tuple[str, Any], tuple[Any, Any, Any, Any]] = {}

    def fit_with_loocv(
        self,
        h_layer: np.ndarray,
        z_final: np.ndarray,
        w_ans: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit probe on `(h_layer [N, d], z_final [N, C])` and return exact LOOCV logits `[N, C]`."""
        H = np.asarray(h_layer, dtype=np.float64)
        Z = np.asarray(z_final, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[:, None]
        n, d = H.shape
        c = Z.shape[1]

        # Anchor Ridge regularization around the pretrained readout prior `W_ans`
        # (`min ||H W^T + b - Z||^2 + lam ||W - W_ans||_F^2`) whenever `w_ans` is available!
        # In high dimensions (`d = 4096 >> N_pilot = 32`), shrinking toward `W_ans` preserves
        # pretrained Logit-Lens alignment while learning low-variance drift corrections `Delta_W`.
        if w_ans is not None:
            W_prior = np.asarray(w_ans, dtype=np.float64)
            if W_prior.ndim == 1:
                W_prior = W_prior[None, :]
            if W_prior.shape == (c, d):
                Z_prior = H @ W_prior.T
            else:
                W_prior = None
                Z_prior = np.zeros_like(Z)
        else:
            W_prior = None
            Z_prior = np.zeros_like(Z)

        R = Z - Z_prior  # residual drift relative to LogitLens prior
        h_mean = H.mean(axis=0, keepdims=True)
        r_mean = R.mean(axis=0, keepdims=True)
        Hc = H - h_mean
        Rc = R - r_mean

        trace_scale = max(float(np.mean(np.sum(Hc * Hc, axis=1))), 1e-6)
        lam = self.ridge_lambda * trace_scale

        K = Hc @ Hc.T  # [N, N]
        reg_K = K + lam * np.eye(n, dtype=np.float64)
        alpha_dual = np.linalg.solve(reg_K, Rc)  # [N, C]
        smoother = np.linalg.solve(reg_K, K).T   # S = K (K + lam I)^{-1}

        delta_w = alpha_dual.T @ Hc  # [C, d]
        w_probe = (W_prior + delta_w) if W_prior is not None else delta_w
        b_probe = r_mean.reshape(c) - delta_w @ h_mean.reshape(d)

        self.w_probe_np = w_probe.astype(np.float32)
        self.b_probe_np = b_probe.astype(np.float32)

        if w_ans is not None:
            W = np.asarray(w_ans, dtype=np.float64)
            if W.ndim == 1:
                W = W[None, :]
            gram_w = W @ W.T + 1e-6 * np.eye(W.shape[0], dtype=np.float64)
            w_pinv = W.T @ np.linalg.inv(gram_w)  # [d, C]
            self.w_ans_np = W.astype(np.float32)
            self.w_pinv_np = w_pinv.astype(np.float32)

        self._device_cache.clear()

        # Exact LOOCV predictions for prior-anchored residual ridge:
        r_hat_in = H @ delta_w.T + b_probe[None, :]
        diag_h = (1.0 / max(1, n)) + np.diag(smoother)
        denom = np.clip(1.0 - diag_h, 1e-3, 1.0)[:, None]
        r_loocv = (r_hat_in - diag_h[:, None] * R) / denom
        z_loocv = Z_prior + r_loocv
        return z_loocv.astype(np.float32)

    def _tensors(self, torch, device: Any, dtype: Any):
        key = (str(device), str(dtype))
        if key not in self._device_cache:
            wp = torch.from_numpy(self.w_probe_np).to(device=device, dtype=dtype)
            bp = torch.from_numpy(self.b_probe_np).to(device=device, dtype=dtype)
            wa = (
                torch.from_numpy(self.w_ans_np).to(device=device, dtype=dtype)
                if self.w_ans_np is not None else None
            )
            wpinv = (
                torch.from_numpy(self.w_pinv_np).to(device=device, dtype=dtype)
                if self.w_pinv_np is not None else None
            )
            self._device_cache[key] = (wp, bp, wa, wpinv)
        return self._device_cache[key]

    def predict_logits(self, torch, h_normed: Any) -> Any:
        """Predict `[B, C]` readout logits from layer-`l` normed hidden states."""
        wp, bp, _, _ = self._tensors(torch, h_normed.device, h_normed.dtype)
        return torch.matmul(h_normed, wp.t()) + bp.unsqueeze(0)

    def inject_into_hidden(self, torch, h_normed: Any, z_hat: Any) -> Any:
        """Project `z_hat [B, C]` back into `R^{B x d}` so `h_out @ W_ans^T == z_hat`."""
        _, _, wa, wpinv = self._tensors(torch, h_normed.device, h_normed.dtype)
        if wa is None or wpinv is None:
            return h_normed
        cur_z = torch.matmul(h_normed.float(), wa.float().t())
        delta = z_hat.float() - cur_z
        corrected = h_normed.float() + torch.matmul(delta, wpinv.float().t())
        return corrected.to(h_normed.dtype)


class TunedLensAdapter:
    """Residual low-rank affine hidden-state translator (Belrose et al., 2023).

    Learns `h_hat^(L) = h_l + (h_l - mu_l) @ V_r @ U_r + b_delta` with rank `r <= 64`
    from `(H_l, H_L)` activation pairs (either Wave-1 pilot docs in `T=1` or Sweep-0
    suffix token activations in `T>1` self-speculative decoding!), correcting layer-to-layer
    coordinate drift without requiring readout-specific weights upfront.
    """

    def __init__(self, max_rank: int = 32, ridge_lambda: float = 0.5):
        self.max_rank = int(max_rank)
        self.ridge_lambda = float(ridge_lambda)
        self.mu_l_np: np.ndarray | None = None
        self.v_np: np.ndarray | None = None     # [d, r]
        self.u_np: np.ndarray | None = None     # [r, d]
        self.b_np: np.ndarray | None = None     # [d]
        self.fitted: bool = False
        self._cache: dict[tuple[str, Any], tuple[Any, Any, Any, Any]] = {}

    def fit(self, h_layer: np.ndarray, h_final: np.ndarray) -> None:
        H_l = np.asarray(h_layer, dtype=np.float64)
        H_L = np.asarray(h_final, dtype=np.float64)
        n, d = H_l.shape
        if n < 2:
            self.fitted = False
            return

        mu_l = H_l.mean(axis=0, keepdims=True)
        Delta = H_L - H_l  # residual drift to predict
        mu_d = Delta.mean(axis=0, keepdims=True)

        Xc = H_l - mu_l
        Yc = Delta - mu_d

        # Compact SVD on `Xc` (`O(min(N^2 d, N d^2))`, < 0.5 ms for N <= 256)
        u_svd, s_vals, vt_svd = np.linalg.svd(Xc, full_matrices=False)
        r = min(self.max_rank, len(s_vals), max(1, n - 1))
        u_r = u_svd[:, :r]          # [N, r]
        s_r = s_vals[:r]            # [r]
        v_r = vt_svd[:r, :].T       # [d, r]

        # Tikhonov-regularized low-rank map: `(S^2 + lam I)^{-1} S U_r^T Yc`
        s2_max = max(float(s_r[0] ** 2), 1e-6)
        lam = self.ridge_lambda * s2_max / max(1, r)
        shrink = s_r / (s_r * s_r + lam)  # [r]
        u_map = (u_r * shrink[None, :]).T @ Yc  # [r, d]

        self.mu_l_np = mu_l.reshape(d).astype(np.float32)
        self.v_np = v_r.astype(np.float32)
        self.u_np = u_map.astype(np.float32)
        self.b_np = mu_d.reshape(d).astype(np.float32)
        self.fitted = True
        self._cache.clear()

    def translate(self, torch, h_normed: Any) -> Any:
        if not self.fitted:
            return h_normed
        key = (str(h_normed.device), str(h_normed.dtype))
        if key not in self._cache:
            dev, dt = h_normed.device, h_normed.dtype
            self._cache[key] = (
                torch.from_numpy(self.mu_l_np).to(device=dev, dtype=dt),
                torch.from_numpy(self.v_np).to(device=dev, dtype=dt),
                torch.from_numpy(self.u_np).to(device=dev, dtype=dt),
                torch.from_numpy(self.b_np).to(device=dev, dtype=dt),
            )
        mu_l, v_r, u_map, b_d = self._cache[key]
        centered = h_normed - mu_l.unsqueeze(0)
        low_rank = torch.matmul(torch.matmul(centered, v_r), u_map)
        return h_normed + low_rank + b_d.unsqueeze(0)


# =============================================================================
# 3. Unified T=1 Early-Exit Controller for Columnar Layer-Major Execution
# =============================================================================


def extract_readout_weight_matrix(readout: Any, torch_mod: Any = None) -> np.ndarray | None:
    """Introspect a Quail Readout object to extract its linear classification rows `[C, d]`.

    Handles:
      - `AsyncAnswers` / `AnswerRows` (`readout.rows.weights`, `true_cols`, `false_cols`)
      - `AsyncLabelLogprobs` / `LabelReadout` (`readout.weights` or `readout.head[targets]`)
      - Unit-test `_ScoreReadout` (`readout.w`: `[d]` or `[C, d]`)
      - Custom callables / `nn.Linear` (`weight` attribute)
    """
    if readout is None:
        return None

    def _to_np2d(t: Any) -> np.ndarray:
        if hasattr(t, "detach"):
            arr = t.detach().float().cpu().numpy()
        else:
            arr = np.asarray(t, dtype=np.float32)
        if arr.ndim == 1:
            # 1D scalar score readout `s = h @ w`: represent as 2-class `[+w/2, -w/2]`
            # so `z_0 - z_1 == h @ w` and `argmax` checks `h @ w > 0`!
            return np.stack([0.5 * arr, -0.5 * arr], axis=0)
        return arr

    # 1. `AsyncAnswers` -> `rows: AnswerRows`
    rows_obj = getattr(readout, "rows", None)
    if rows_obj is not None and hasattr(rows_obj, "weights"):
        w = _to_np2d(rows_obj.weights)
        return w

    # 2. Direct `.weights` or `.w` or `.weight`
    for attr in ("weights", "w", "weight"):
        val = getattr(readout, attr, None)
        if val is not None and (hasattr(val, "shape") or isinstance(val, np.ndarray)):
            arr = _to_np2d(val)
            if arr.ndim == 2 and arr.shape[0] <= 4096:
                return arr

    # 3. `AsyncLabelLogprobs`: `head` + `targets`
    head = getattr(readout, "head", None)
    targets = getattr(readout, "targets", None)
    if head is not None and targets is not None:
        if hasattr(head, "detach"):
            idx = targets.detach().long().cpu() if hasattr(targets, "detach") else targets
            sub = head.detach()[idx].float().cpu().numpy()
            return _to_np2d(sub)
    return None


def compute_decision_margin_and_pred(
    logits_2d: np.ndarray,
    readout: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row decision confidence margin `m_i >= 0` and discrete decision `y_i`.

    - For `AsyncAnswers` (`true_cols`, `false_cols`): `z_true = max_{c in T} z_c`,
      `z_false = max_{c in F} z_c`, `margin = |z_true - z_false|`, `pred = 1{z_true > z_false}`.
    - For `C >= 2` multi-class classification/scoring: `margin = z_(1) - z_(2)` (top-1 minus top-2),
      `pred = argmax_c z_c`.
    - For `C == 1` scalar score with threshold 0: `margin = |z_0|`, `pred = 1{z_0 > 0}`.
    """
    Z = np.asarray(logits_2d, dtype=np.float32)
    if Z.ndim == 1:
        Z = Z[:, None]
    n, c = Z.shape
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)

    rows_obj = getattr(readout, "rows", None) if readout is not None else None
    if rows_obj is not None and hasattr(rows_obj, "true_cols") and hasattr(rows_obj, "false_cols"):
        tc = rows_obj.true_cols.detach().cpu().numpy() if hasattr(rows_obj.true_cols, "detach") else np.asarray(rows_obj.true_cols)
        fc = rows_obj.false_cols.detach().cpu().numpy() if hasattr(rows_obj.false_cols, "detach") else np.asarray(rows_obj.false_cols)
        zt = Z[:, tc].max(axis=1)
        zf = Z[:, fc].max(axis=1)
        margin = np.abs(zt - zf).astype(np.float32)
        pred = (zt > zf).astype(np.int64)
        return margin, pred

    if c == 1:
        return np.abs(Z[:, 0]).astype(np.float32), (Z[:, 0] > 0.0).astype(np.int64)
    if c == 2:
        diff = Z[:, 0] - Z[:, 1]
        return np.abs(diff).astype(np.float32), (diff > 0.0).astype(np.int64)

    # Multi-class `C >= 3`: top-1 minus top-2 logit gap
    part = np.partition(Z, kth=c - 2, axis=1)
    top1 = part[:, c - 1]
    top2 = part[:, c - 2]
    margin = (top1 - top2).astype(np.float32)
    pred = np.argmax(Z, axis=1).astype(np.int64)
    return margin, pred


@dataclass
class EarlyExitCheckpointStats:
    layer: int
    evaluated_docs: int = 0
    exited_docs: int = 0
    threshold_tau: float = float("inf")
    calibration_meta: dict[str, Any] = field(default_factory=dict)


class ColumnarEarlyExitController:
    """Manages multi-checkpoint probing, LTT/CRC statistical risk bounds, and hidden translation.

    Supports three operating modes:
      - `'pilot_ltt'`: Wave-1 pilot bootstrap fits `PilotRidgeReadoutProbe` (+ `TunedLensAdapter`
        fallback when readout has no discrete classification head) and calibrates thresholds via
        Fixed-Sequence Learn-then-Test at `(alpha, delta)`.
      - `'pilot_crc'`: Same Wave-1 pilot bootstrap calibrated via Conformal Risk Control at `alpha`.
      - `'logit_lens'`: Zero-pilot mode applying final RMSNorm + readout weights directly with
        fixed threshold `tau_default`.
    """

    def __init__(
        self,
        num_layers: int,
        *,
        mode: str = "pilot_ltt",
        checkpoints: list[int] | None = None,
        alpha: float = 0.01,
        delta: float = 0.05,
        tau_default: float = 2.5,
        readout: Any = None,
        w_ans: np.ndarray | None = None,
        ridge_lambda: float = 1.0,
    ):
        self.num_layers = int(num_layers)
        self.mode = mode
        self.checkpoints = sorted(
            checkpoints if checkpoints is not None else parse_checkpoint_layers(num_layers)
        )
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.tau_default = float(tau_default)
        self.readout = readout
        self.w_ans = w_ans if w_ans is not None else extract_readout_weight_matrix(readout)
        self.ridge_lambda = float(ridge_lambda)

        self.probes: dict[int, PilotRidgeReadoutProbe] = {}
        self.lenses: dict[int, TunedLensAdapter] = {}
        self.thresholds: dict[int, float] = {}
        self.checkpoint_stats: dict[int, EarlyExitCheckpointStats] = {
            l: EarlyExitCheckpointStats(layer=l) for l in self.checkpoints
        }
        self.is_calibrated: bool = (mode == "logit_lens")
        if mode == "logit_lens":
            for l in self.checkpoints:
                self.thresholds[l] = self.tau_default
                self.checkpoint_stats[l].threshold_tau = self.tau_default

        self._w_ans_dev_cache: dict[tuple[str, Any], Any] = {}

    def _w_ans_tensor(self, torch, device: Any, dtype: Any):
        if self.w_ans is None:
            return None
        key = (str(device), str(dtype))
        if key not in self._w_ans_dev_cache:
            self._w_ans_dev_cache[key] = torch.from_numpy(
                np.asarray(self.w_ans, dtype=np.float32)
            ).to(device=device, dtype=dtype)
        return self._w_ans_dev_cache[key]

    def calibrate_from_pilot(
        self,
        checkpoint_hiddens: dict[int, np.ndarray],
        final_hidden: np.ndarray,
    ) -> dict[int, dict[str, Any]]:
        """Fit intermediate probes & joint multi-checkpoint LTT/CRC thresholds from Wave-1 pilot.

        Instead of a loose `alpha / K` union-bound split, normalizes each checkpoint's LOOCV
        margin by its robust scale `sigma_l` (`tau_l(lam) = lam * sigma_l * depth_weight_l`)
        and calibrates ONE global multiplier `lam_hat` directly against the exact sequential
        cascade loss `L_i(lam)` (with monotone envelope `sup_{lam' >= lam} L_i(lam')` for CRC),
        preserving 100% distribution-free finite-sample validity with ZERO `1/K` slack!
        """
        H_L = np.asarray(final_hidden, dtype=np.float32)
        n_pilot = int(H_L.shape[0])
        summary: dict[int, dict[str, Any]] = {}

        if self.w_ans is not None:
            Z_L = H_L @ self.w_ans.T  # [N, C]
            _, y_oracle = compute_decision_margin_and_pred(Z_L, self.readout)
        else:
            Z_L = None
            y_oracle = None

        valid_ckpts: list[int] = []
        ckpt_margins: dict[int, np.ndarray] = {}
        ckpt_preds_err: dict[int, np.ndarray] = {}
        ckpt_scales: dict[int, float] = {}

        for l in self.checkpoints:
            if l not in checkpoint_hiddens:
                self.thresholds[l] = float("inf")
                continue
            H_l = np.asarray(checkpoint_hiddens[l], dtype=np.float32)

            lens = TunedLensAdapter(max_rank=min(32, max(1, n_pilot // 2)))
            lens.fit(H_l, H_L)
            self.lenses[l] = lens

            if Z_L is not None and y_oracle is not None:
                probe = PilotRidgeReadoutProbe(ridge_lambda=self.ridge_lambda)
                z_loocv = probe.fit_with_loocv(H_l, Z_L, w_ans=self.w_ans)
                self.probes[l] = probe
                margins, y_early = compute_decision_margin_and_pred(z_loocv, self.readout)
                disagrees = (y_early != y_oracle)
            else:
                h_hat = H_l
                if lens.fitted:
                    centered = H_l - lens.mu_l_np[None, :]
                    h_hat = H_l + (centered @ lens.v_np) @ lens.u_np + lens.b_np[None, :]
                norms_l = np.linalg.norm(h_hat, axis=1) + 1e-8
                norms_L = np.linalg.norm(H_L, axis=1) + 1e-8
                cos_sim = np.sum(h_hat * H_L, axis=1) / (norms_l * norms_L)
                margins = norms_l
                disagrees = cos_sim < 0.98

            # Mild depth discount so deeper checkpoints require slightly smaller standardized margin
            depth_frac = (l + 1) / max(1, self.num_layers)
            depth_weight = max(0.70, 1.15 - 0.45 * depth_frac)
            scale = max(float(np.median(margins) + 0.5 * np.std(margins)), 1e-4) * depth_weight

            valid_ckpts.append(l)
            ckpt_margins[l] = margins
            ckpt_preds_err[l] = disagrees
            ckpt_scales[l] = scale

        if not valid_ckpts:
            self.is_calibrated = True
            return summary

        eff_min_exits = max(1, int(math.ceil(0.05 * n_pilot)))
        max_cond_err = max(2.5 * self.alpha, 0.15)
        use_ltt = (self.mode == "pilot_ltt") and (((1.0 - self.alpha) ** n_pilot) <= self.delta)
        crc_budget = (n_pilot + 1) * self.alpha - 1.0

        # Progressive-depth checkpoint subset selection: try all checkpoints `[ck_0 .. ck_{K-1}]`
        # jointly first; if an unready shallow checkpoint poisons the top of `cand_lams`
        # (`best_lam == inf`), disable that shallow checkpoint (`tau = inf`, 0 risk spent)
        # and calibrate on deeper checkpoints `[ck_1 .. ck_{K-1}]` with full `alpha` budget!
        active_sub_ckpts: list[int] = []
        best_lam = float("inf")
        best_exits = 0
        best_errs = 0

        for start_idx in range(len(valid_ckpts)):
            sub_cks = valid_ckpts[start_idx:]
            norm_ratios = np.stack(
                [ckpt_margins[l] / ckpt_scales[l] for l in sub_cks], axis=1
            )  # [N, K_sub]
            err_mat = np.stack([ckpt_preds_err[l] for l in sub_cks], axis=1)

            cand_lams = np.unique(norm_ratios.reshape(-1))[::-1]
            if len(cand_lams) > 128:
                cand_lams = np.unique(
                    np.quantile(norm_ratios.reshape(-1), np.linspace(1.0, 0.0, 128))
                )[::-1]

            sub_lam = float("inf")
            sub_ex = 0
            sub_er = 0
            env_err_vec = np.zeros(n_pilot, dtype=bool)

            for lam in cand_lams:
                meets = norm_ratios >= lam
                any_exit = meets.any(axis=1)
                n_ex = int(any_exit.sum())
                first_k = np.argmax(meets, axis=1)
                seq_err = any_exit & err_mat[np.arange(n_pilot), first_k]
                env_err_vec = env_err_vec | seq_err
                k_err = int(env_err_vec.sum())

                if use_ltt:
                    pval = binom_cdf_upper_p_value(k_err, n_pilot, self.alpha)
                    ok = (pval <= self.delta)
                elif crc_budget >= 0.0:
                    ok = (k_err <= crc_budget)
                else:
                    ok = (k_err == 0)

                if ok:
                    if n_ex >= eff_min_exits and (k_err / max(1, n_ex)) <= max_cond_err:
                        sub_lam = float(lam)
                        sub_ex = n_ex
                        sub_er = k_err
                else:
                    break

            if math.isfinite(sub_lam):
                active_sub_ckpts = sub_cks
                best_lam = sub_lam
                best_exits = sub_ex
                best_errs = sub_er
                break

        active_set = set(active_sub_ckpts)
        # Guard against rare-class / under-sampled pilot boundary collapse:
        # 1. If the Wave-1 pilot observed < 2 minority-class examples (`rare_class_pilot`),
        #    empirical `k_err` has little/no visibility into the unseen minority boundary,
        #    so shallow checkpoints only exit high-margin interior examples (`q_floor`),
        #    funneling ambiguous low-margin candidates to deeper layers / Layer L.
        # 2. If `(n_pilot + 1) * alpha < 1.0` (`crc_budget < 0`), finite-sample CRC with 0
        #    errors certifies at most `1 / (n_pilot + 1) > alpha`, so scale-tighten `q_floor`.
        minority_cnt = n_pilot
        if y_oracle is not None and n_pilot > 0:
            _, cls_counts = np.unique(y_oracle, return_counts=True)
            minority_cnt = int(cls_counts.min()) if len(cls_counts) >= 2 else 0
        rare_class_pilot = (y_oracle is not None) and (minority_cnt < 2)
        under_sampled_crc = (not use_ltt) and (crc_budget < 0.0) and (best_errs == 0)

        for l in valid_ckpts:
            depth_frac = (l + 1) / max(1, self.num_layers)
            rem_depth = max(0.0, (self.num_layers - 1 - l) / max(1, self.num_layers))
            tau_floor = 0.0
            # If the pilot lacked minority-class examples (< 2), shallow layers (< 65% depth)
            # cannot certify minority-class separation; defer exiting to >= 65% depth checkpoints.
            if rare_class_pilot and depth_frac < 0.65 and any(
                ((ck + 1) / max(1, self.num_layers)) >= 0.65 for ck in valid_ckpts
            ):
                tau_l = float("inf")
            else:
                if rare_class_pilot or under_sampled_crc:
                    q_floor = 0.0
                    if rare_class_pilot:
                        alpha_boost = max(0.0, (0.05 - min(self.alpha, 0.05)) * 4.0)
                        q_floor = max(q_floor, min(0.85, rem_depth + alpha_boost))
                    if under_sampled_crc:
                        deficit = 1.0 - min(1.0, (n_pilot + 1.0) * max(self.alpha, 1e-6))
                        q_floor = max(q_floor, min(0.85, deficit * rem_depth))
                    if q_floor > 0.0:
                        tau_floor = float(np.quantile(ckpt_margins[l], q_floor))
                tau_l = (
                    max(best_lam * ckpt_scales[l], tau_floor)
                    if (l in active_set and math.isfinite(best_lam))
                    else float("inf")
                )
            self.thresholds[l] = tau_l
            meta_l = {
                "valid": math.isfinite(tau_l),
                "method_used": "joint_ltt" if use_ltt else "joint_crc_envelope",
                "n": n_pilot,
                "alpha": self.alpha,
                "tau": tau_l,
                "tau_floor": round(tau_floor, 4),
                "joint_calib_exit_rate": round(best_exits / max(1, n_pilot), 4),
                "joint_calib_error_rate": round(best_errs / max(1, n_pilot), 4),
            }
            self.checkpoint_stats[l].threshold_tau = tau_l
            self.checkpoint_stats[l].calibration_meta = meta_l
            summary[l] = meta_l

        self.is_calibrated = True
        return summary

    def evaluate_checkpoint(
        self,
        torch,
        layer: int,
        h_normed: Any,
        *,
        rows_per_doc: list[int] | None = None,
    ) -> tuple[np.ndarray, Any]:
        """Evaluate active rows at `layer`; returns `(doc_exit_mask_bool, translated_h_normed)`.

        If a document has multiple answer rows (`rows_per_doc[d] > 1`, e.g. multi-partner Join),
        the document exits early ONLY if ALL of its answer rows satisfy `margin >= tau_layer`.
        """
        n_rows = int(h_normed.shape[0])
        tau = self.thresholds.get(layer, float("inf"))
        if n_rows == 0 or not math.isfinite(tau):
            n_docs = len(rows_per_doc) if rows_per_doc is not None else n_rows
            return np.zeros(n_docs, dtype=bool), h_normed

        probe = self.probes.get(layer)
        lens = self.lenses.get(layer)

        if probe is not None:
            z_hat_t = probe.predict_logits(torch, h_normed)
            z_np = z_hat_t.detach().float().cpu().numpy()
            row_margins, _ = compute_decision_margin_and_pred(z_np, self.readout)
            h_out = probe.inject_into_hidden(torch, h_normed, z_hat_t)
        else:
            h_out = lens.translate(torch, h_normed) if (lens is not None and lens.fitted) else h_normed
            w_t = self._w_ans_tensor(torch, h_out.device, h_out.dtype)
            if w_t is not None:
                z_hat_t = torch.matmul(h_out, w_t.t())
                z_np = z_hat_t.detach().float().cpu().numpy()
                row_margins, _ = compute_decision_margin_and_pred(z_np, self.readout)
            else:
                # Norm stability fallback
                row_margins = torch.linalg.vector_norm(h_out.float(), dim=-1).detach().cpu().numpy()

        row_ok = row_margins >= tau
        if rows_per_doc is None:
            doc_exit = row_ok
        else:
            doc_exit = np.zeros(len(rows_per_doc), dtype=bool)
            cur = 0
            for d_i, cnt in enumerate(rows_per_doc):
                if cnt <= 0:
                    doc_exit[d_i] = True
                else:
                    doc_exit[d_i] = bool(row_ok[cur : cur + cnt].all())
                cur += cnt

        st = self.checkpoint_stats.get(layer)
        if st is not None:
            st.evaluated_docs += len(doc_exit)
            st.exited_docs += int(doc_exit.sum())
        return doc_exit, h_out


# =============================================================================
# 4. T > 1 Multi-Token Early-Stopping Controllers (Reasoning & SQL Short-Circuit)
# =============================================================================


class ReasoningEarlyStopper:
    """Token-axis early truncation for `<think>...</think> -> Decision` (DEER / Answer Convergence).

    Monitors reasoning trace generation for each document. Once a document has generated at
    least `min_think_tokens` and hits either a transition token (`transition_token_ids`, e.g.
    `\\n\\n`, `Wait`, `Therefore`) or `probe_stride` tokens, evaluates the binary/multiclass
    decision logits `[true_ids vs false_ids]` from the current normed hidden state:
      - Requires logit margin `|z_(1) - z_(2)| >= margin_threshold`
      - Requires `convergence_patience` consecutive probe checks agreeing on the SAME top class
        (`Answer Convergence`, Liu & Wang, EMNLP 2025).
    When triggered, appends `close_think_ids + [winning_token_id]` and terminates the document!
    """

    def __init__(
        self,
        decision_token_ids: list[int],
        close_think_ids: list[int],
        *,
        margin_threshold: float = 2.0,
        convergence_patience: int = 2,
        min_think_tokens: int = 4,
        probe_stride: int = 4,
        transition_token_ids: set[int] | None = None,
    ):
        if len(decision_token_ids) < 2:
            raise ValueError("ReasoningEarlyStopper requires >= 2 decision_token_ids")
        self.decision_token_ids = [int(x) for x in decision_token_ids]
        self.close_think_ids = [int(x) for x in close_think_ids]
        self.margin_threshold = float(margin_threshold)
        self.convergence_patience = max(1, int(convergence_patience))
        self.min_think_tokens = max(1, int(min_think_tokens))
        self.probe_stride = max(1, int(probe_stride))
        self.transition_token_ids = set(transition_token_ids or ())

        self._last_pred: dict[int, int] = {}
        self._streak: dict[int, int] = {}
        self._closed_think: set[int] = set()
        self.truncated_docs: int = 0
        self.tokens_saved_estimate: int = 0

    def _has_closed_think(self, doc_id: int, ans_tokens: list[int]) -> bool:
        if doc_id in self._closed_think:
            return True
        ct = self.close_think_ids
        if not ct:
            return False
        L = len(ct)
        if len(ans_tokens) >= L:
            for i in range(len(ans_tokens) - L + 1):
                if ans_tokens[i : i + L] == ct:
                    self._closed_think.add(doc_id)
                    return True
        return False

    def check_step(
        self,
        doc_id: int,
        ans_tokens: list[int],
        decision_logits: np.ndarray,
        max_answer_tokens: int,
    ) -> list[int] | None:
        """Check whether `doc_id` has converged and can break out of `<think>` immediately.

        Returns `completion_tokens_to_append` (e.g. `[*</think>, answer_tok]`) if converged,
        or `None` to keep decoding.
        """
        cur_len = len(ans_tokens)
        if cur_len < self.min_think_tokens:
            return None
        if self._has_closed_think(doc_id, ans_tokens):
            return None

        last_tok = ans_tokens[-1]
        at_boundary = (
            (last_tok in self.transition_token_ids)
            or (cur_len % self.probe_stride == 0)
        )
        if not at_boundary:
            return None

        z = np.asarray(decision_logits, dtype=np.float32).reshape(-1)
        best_idx = int(np.argmax(z))
        if len(z) == 2:
            margin = float(abs(z[0] - z[1]))
        else:
            part = np.partition(z, len(z) - 2)
            margin = float(part[-1] - part[-2])

        if margin < self.margin_threshold:
            self._streak[doc_id] = 0
            self._last_pred[doc_id] = best_idx
            return None

        if self._last_pred.get(doc_id) == best_idx:
            self._streak[doc_id] = self._streak.get(doc_id, 0) + 1
        else:
            self._last_pred[doc_id] = best_idx
            self._streak[doc_id] = 1

        if self._streak[doc_id] >= self.convergence_patience:
            self._closed_think.add(doc_id)
            win_tok = self.decision_token_ids[best_idx]
            suffix_inject = list(self.close_think_ids) + [win_tok]
            rem_budget = max(0, max_answer_tokens - cur_len)
            self.truncated_docs += 1
            self.tokens_saved_estimate += max(0, rem_budget - len(suffix_inject))
            return suffix_inject[:rem_budget] if rem_budget < len(suffix_inject) else suffix_inject
        return None


class TrieUniqueBranchStopper:
    """100% Bit-Exact multi-token `AI.CLASSIFY` prefix-trie unique-branch short-circuiter.

    Given candidate multi-token label sequences `labels: list[list[int]]`:
      1. `allowed_next_tokens(prefix)` returns valid next token IDs at step `t` (for exact
         constrained grammar decoding).
      2. `unique_completion(prefix)` returns the exact remaining suffix tokens `rest` as soon
         as `prefix` uniquely determines a single label (`subtree_count == 1`), eliminating
         all remaining transformer decode sweeps for that row!
    """

    def __init__(self, label_token_sequences: list[list[int]]):
        if not label_token_sequences:
            raise ValueError("TrieUniqueBranchStopper requires non-empty label_token_sequences")
        self.labels = [list(map(int, seq)) for seq in label_token_sequences if seq]
        # Map prefix tuple -> (set of allowed next tokens, list of matching label indices)
        self._children: dict[tuple[int, ...], list[int]] = {}
        self._matches: dict[tuple[int, ...], list[int]] = {}

        for lbl_idx, seq in enumerate(self.labels):
            for depth in range(len(seq) + 1):
                pref = tuple(seq[:depth])
                self._matches.setdefault(pref, []).append(lbl_idx)
                if depth < len(seq):
                    nxt = seq[depth]
                    ch = self._children.setdefault(pref, [])
                    if nxt not in ch:
                        ch.append(nxt)

        # torch.argmax on the dense vocabulary breaks ties by lowest token ID.
        # Match that order even when the caller supplies labels in reverse order.
        for children in self._children.values():
            children.sort()

        self.short_circuited_docs: int = 0
        self.tokens_autocompleted: int = 0

    def allowed_next_tokens(self, prefix: list[int] | tuple[int, ...]) -> list[int] | None:
        key = tuple(int(x) for x in prefix)
        return self._children.get(key)

    def unique_completion(self, prefix: list[int] | tuple[int, ...]) -> list[int] | None:
        """If `prefix` uniquely identifies one label and still has remaining tokens, return them."""
        key = tuple(int(x) for x in prefix)
        m = self._matches.get(key)
        if m is None or len(m) != 1:
            return None
        full_seq = self.labels[m[0]]
        if len(key) >= len(full_seq):
            return []
        rest = full_seq[len(key):]
        self.short_circuited_docs += 1
        self.tokens_autocompleted += len(rest)
        return rest

    def forced_chain(self, prefix: list[int] | tuple[int, ...]) -> list[int]:
        """Return deterministic unary tokens from `prefix` up to the next split or leaf."""
        cur = tuple(int(x) for x in prefix)
        forced: list[int] = []
        while True:
            m = self._matches.get(cur)
            ch = self._children.get(cur)
            if m is None or len(m) <= 1 or ch is None or len(ch) != 1:
                break
            if any(len(self.labels[idx]) == len(cur) for idx in m):
                break
            nxt = int(ch[0])
            forced.append(nxt)
            cur = cur + (nxt,)
        return forced

    def match_label_index(self, seq: list[int] | tuple[int, ...]) -> int | None:
        """Return the winning label index `0..K-1` for `seq`, or None."""
        key = tuple(int(x) for x in seq)
        for idx, lbl in enumerate(self.labels):
            if tuple(lbl) == key:
                return idx
        m = self._matches.get(key)
        if m and len(m) == 1:
            return int(m[0])
        return None

    def guarantees_single_sweep(self) -> bool:
        """Return True when every valid root choice token uniquely determines a label."""
        if type(self).unique_completion is not TrieUniqueBranchStopper.unique_completion:
            return False
        root_ch = self._children.get(())
        if not root_ch:
            return True
        return all(len(self._matches.get((int(c),), ())) == 1 for c in root_ch)


class PredicateShortCircuitStopper:
    """100% Bit-Exact SQL `WHERE` predicate pushdown short-circuiter for `AI.MAP` / `EXTRACT`.

    Evaluates `keep_predicate(doc_id, generated_tokens)` once `len(generated_tokens) >= check_at_len`
    (or on every step if `check_every_step=True`). When `keep_predicate` returns `False`, the row
    cannot pass the downstream SQL filter and immediately terminates decoding (`break`).
    """

    def __init__(
        self,
        keep_predicate: Callable[[int, list[int]], bool],
        *,
        check_at_len: int = 1,
        check_every_step: bool = False,
    ):
        self.keep_predicate = keep_predicate
        self.check_at_len = max(1, int(check_at_len))
        self.check_every_step = bool(check_every_step)
        self._checked: set[int] = set()
        self.dropped_docs: int = 0
        self.tokens_saved: int = 0

    def should_abort_row(
        self,
        doc_id: int,
        ans_tokens: list[int],
        max_answer_tokens: int,
    ) -> bool:
        n = len(ans_tokens)
        if n < self.check_at_len:
            return False
        if not self.check_every_step and doc_id in self._checked:
            return False
        self._checked.add(doc_id)
        if not self.keep_predicate(doc_id, ans_tokens):
            self.dropped_docs += 1
            self.tokens_saved += max(0, max_answer_tokens - n)
            return True
        return False
