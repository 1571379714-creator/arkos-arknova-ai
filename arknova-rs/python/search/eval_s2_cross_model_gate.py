#!/usr/bin/env python3
"""Arkos 2.2 V2.1 Stage S2 Two-Part Statistical Cross-Model Gate Utility.

Evaluates a search upgrade across **dev** model(s) (e.g. `2.0-5.5B`) and **held-out** model(s)
(e.g. `4.5B` + `1B-v20w512` / `T_bu_20m`) using exact Student-t / Welch-Satterthwaite inference
and zero-dependency regularized incomplete beta (`I_x(a, b)`).

Two-Part Statistical Gate + Hygiene Contract (Arkos 2.2 V2.1):
  Part 1 — Held-Out Efficacy (IVW pooled across held-out models):
    - `VP_heldout_pooled >= 1.5` (configurable `--min-heldout-vp`)
    - Exact two-sided Student-t `p_heldout_pooled < 0.01` (`--max-heldout-p`)
    - Every individual held-out model point `VP_i > 0.0` (`--min-heldout-point-vp`)
  Part 2 — Cross-Model Interaction Test (`delta_cross = VP_heldout_pooled - VP_dev_pooled`):
    - Welch-Satterthwaite `SE_delta = sqrt(SE_heldout^2 + SE_dev^2)`, `df_delta`, 95% Student-t CI
    - One-sided degradation test (`H1: delta_cross < 0`): `p_deg = CDF_t(delta_cross / SE_delta, df_delta) > 0.10`
    - Effect-size retention: `VP_heldout_pooled >= 0.50 * VP_dev_pooled` (when `VP_dev_pooled > 0`)
  Part 3 — Compute & Runtime Hygiene (checked on EVERY dev + held-out JSON):
    - `failed == 0`, `truncated == 0`, `cg_eager_fallbacks == 0` (policy + value)
    - `gpu_time_ratio <= 1.05` (configurable `--max-gpu-ratio`)

Supports BOTH `run_macro_v5.py` and `run_v8_search.py` H2H/SPRT JSON schemas.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


# ============================================================================
# Exact Student-t Distribution via Regularized Incomplete Beta I_x(a, b)
# ============================================================================


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz's algorithm for continued fraction of incomplete beta `I_x(a, b)`."""
    max_iter = 300
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function `I_x(a, b)` for `a > 0, b > 0, x in [0, 1]`."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"beta parameters must be > 0 (got a={a}, b={b})")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value `P(|T_df| >= |t_stat|)` for real `df > 0`."""
    if not math.isfinite(t_stat) or not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"invalid Student-t arguments: t={t_stat}, df={df}")
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return regularized_incomplete_beta(0.5 * df, 0.5, x)


def student_t_cdf(t_stat: float, df: float) -> float:
    """Exact Student-t CDF `P(T_df <= t_stat)` for real `df > 0`."""
    if not math.isfinite(t_stat) or not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"invalid Student-t arguments: t={t_stat}, df={df}")
    if t_stat == 0.0:
        return 0.5
    p2 = student_t_two_sided_p(t_stat, df)
    if t_stat > 0.0:
        return max(0.0, min(1.0, 1.0 - 0.5 * p2))
    return max(0.0, min(1.0, 0.5 * p2))


def student_t_crit_two_sided(alpha: float, df: float) -> float:
    """Exact positive critical value `t*` such that `P(|T_df| >= t*) == alpha`."""
    if not (0.0 < alpha < 1.0) or not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"invalid alpha={alpha} or df={df}")
    lo = 0.0
    hi = 1.0
    while student_t_two_sided_p(hi, df) > alpha and hi < 1e9:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


# ============================================================================
# Schema Adapter (`run_macro_v5.py` + `run_v8_search.py` JSONs)
# ============================================================================


@dataclass
class RunEvalRecord:
    label: str
    path: str
    role: str  # "dev" or "heldout"
    n_deals: int
    paired_vp: float
    se_vp: float
    paired_sd: float | None
    p_vp: float
    win_rate: float | None
    failed: int
    truncated: int
    cg_eager_fallbacks: int
    gpu_time_ratio: float | None
    nn_state_ratio: float | None


def _extract_cg_fallbacks(d: dict[str, Any]) -> int:
    total = 0
    seen_ids: set[int] = set()
    containers: list[Any] = []
    perf = d.get("perf")
    if isinstance(perf, dict):
        containers.extend([perf.get("cg_a"), perf.get("cg_b")])
    cp = d.get("compute_parity")
    if isinstance(cp, dict):
        containers.extend([cp.get("graph_stats_a"), cp.get("graph_stats_b")])
    for top_k in ("cg_a", "cg_b", "graph_stats_a", "graph_stats_b"):
        if top_k in d:
            containers.append(d.get(top_k))
    for cg in containers:
        if isinstance(cg, dict) and id(cg) not in seen_ids:
            seen_ids.add(id(cg))
            total += int(cg.get("eager_fallbacks") or 0)
            total += int(cg.get("value_eager_fallbacks") or 0)
    if "cg_eager_fallbacks" in d and d["cg_eager_fallbacks"] is not None:
        total = max(total, int(d["cg_eager_fallbacks"]))
    return total


def parse_eval_dict(d: dict[str, Any], *, role: str, path: str = "<in-memory>") -> RunEvalRecord:
    """Parse either a `run_macro_v5.py` or `run_v8_search.py` H2H/SPRT JSON dict."""
    # `run_v8_search.py` nests primary stats under `d["all"]` (`mean_vp`, `paired_deals`, `wr_pct`);
    # `run_macro_v5.py` puts them top-level (`paired_vp`, `n_deals`, `win_rate`).
    core = (
        d["all"]
        if (isinstance(d.get("all"), dict) and ("paired_vp" in d["all"] or "mean_vp" in d["all"]))
        else d
    )
    label = str(d.get("label") or (d.get("config") or {}).get("label") or Path(path).stem)

    n_deals_raw = core.get("n_deals")
    if n_deals_raw is None:
        n_deals_raw = core.get("paired_deals")
    if n_deals_raw is None:
        n_deals_raw = core.get("deals")
    if n_deals_raw is None and isinstance(d.get("power"), dict):
        n_deals_raw = d["power"].get("paired_deals")
    if n_deals_raw is None:
        raise ValueError(f"[{label}] missing n_deals / paired_deals / deals in {path}")
    n_deals = int(n_deals_raw)
    if n_deals < 2:
        raise ValueError(f"[{label}] n_deals must be >= 2 (got {n_deals}) in {path}")

    vp_raw = core.get("paired_vp")
    if vp_raw is None:
        vp_raw = core.get("mean_vp")
    if vp_raw is None:
        raise ValueError(f"[{label}] missing paired_vp / mean_vp in {path}")
    paired_vp = float(vp_raw)

    paired_sd_raw = core.get("paired_sd")
    paired_sd = float(paired_sd_raw) if paired_sd_raw is not None else None

    se_raw = core.get("se_vp")
    if se_raw is None and paired_sd is not None:
        se_raw = paired_sd / math.sqrt(float(n_deals))
    if se_raw is None:
        raise ValueError(f"[{label}] missing se_vp (and paired_sd) in {path}")
    se_vp = float(se_raw)
    if not math.isfinite(se_vp) or se_vp <= 0.0:
        raise ValueError(f"[{label}] se_vp must be finite & > 0 (got {se_vp}) in {path}")

    df_i = float(max(1, n_deals - 1))
    p_vp = student_t_two_sided_p(paired_vp / se_vp, df_i)

    win_rate_raw = core.get("win_rate")
    if win_rate_raw is None:
        win_rate_raw = core.get("paired_wr")
    if win_rate_raw is None and core.get("wr_pct") is not None:
        win_rate_raw = float(core["wr_pct"]) / 100.0
    win_rate = float(win_rate_raw) if win_rate_raw is not None else None

    failed = int(core.get("failed", d.get("failed", 0)) or 0)
    truncated = int(core.get("truncated", d.get("truncated", 0)) or 0)
    cg_fb = _extract_cg_fallbacks(d)

    cp = d.get("compute_parity") if isinstance(d.get("compute_parity"), dict) else {}
    perf = d.get("perf") if isinstance(d.get("perf"), dict) else {}
    gpu_ratio_raw = (
        cp.get("gpu_time_ratio_ab")
        if cp.get("gpu_time_ratio_ab") is not None
        else cp.get("gpu_time_ratio_a_over_b")
        if cp.get("gpu_time_ratio_a_over_b") is not None
        else perf.get("gpu_time_ratio_ab")
        if perf.get("gpu_time_ratio_ab") is not None
        else d.get("gpu_time_ratio")
    )
    gpu_ratio = float(gpu_ratio_raw) if gpu_ratio_raw is not None else None

    nn_ratio_raw = (
        cp.get("total_states_ratio_ab")
        if cp.get("total_states_ratio_ab") is not None
        else cp.get("nn_state_ratio_a_over_b")
        if cp.get("nn_state_ratio_a_over_b") is not None
        else perf.get("pol_states_ratio_ab")
    )
    nn_ratio = float(nn_ratio_raw) if nn_ratio_raw is not None else None

    return RunEvalRecord(
        label=label,
        path=str(path),
        role=role,
        n_deals=n_deals,
        paired_vp=paired_vp,
        se_vp=se_vp,
        paired_sd=paired_sd,
        p_vp=p_vp,
        win_rate=win_rate,
        failed=failed,
        truncated=truncated,
        cg_eager_fallbacks=cg_fb,
        gpu_time_ratio=gpu_ratio,
        nn_state_ratio=nn_ratio,
    )


def load_eval_json(path: str | Path, *, role: str) -> RunEvalRecord:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}")
    return parse_eval_dict(data, role=role, path=str(p))


# ============================================================================
# IVW Pooling & Two-Part Cross-Model Gate
# ============================================================================


@dataclass
class PooledEstimate:
    k_runs: int
    total_deals: int
    mu_pooled: float
    se_pooled: float
    df_pooled: float
    t_pooled: float
    p_two_sided: float
    ci_95_low: float
    ci_95_high: float
    cochran_q: float
    i2_pct: float


def ivw_pool(records: Sequence[RunEvalRecord]) -> PooledEstimate:
    """Inverse-Variance Weighted (IVW) pooling with exact Welch-Satterthwaite df & Student-t p."""
    if not records:
        raise ValueError("ivw_pool requires at least 1 record")
    weights = [1.0 / (r.se_vp * r.se_vp) for r in records]
    w_sum = sum(weights)
    mu_pool = sum(w * r.paired_vp for w, r in zip(weights, records)) / w_sum
    se_pool = 1.0 / math.sqrt(w_sum)
    # Welch-Satterthwaite df for linear combination sum((w_i / W) * X_i):
    # v_i = (w_i / W)^2 * (1 / w_i) = w_i / W^2  =>  df_pool = W^2 / sum(w_i^2 / df_i)
    denom_df = sum((w * w) / float(max(1, r.n_deals - 1)) for w, r in zip(weights, records))
    df_pool = (w_sum * w_sum) / denom_df
    t_pool = mu_pool / se_pool
    p2 = student_t_two_sided_p(t_pool, df_pool)
    t_crit = student_t_crit_two_sided(0.05, df_pool)
    ci_lo = mu_pool - t_crit * se_pool
    ci_hi = mu_pool + t_crit * se_pool
    q_stat = sum(w * ((r.paired_vp - mu_pool) ** 2) for w, r in zip(weights, records))
    k = len(records)
    i2_pct = 0.0 if (k <= 1 or q_stat <= float(k - 1)) else 100.0 * (q_stat - float(k - 1)) / q_stat
    return PooledEstimate(
        k_runs=k,
        total_deals=sum(r.n_deals for r in records),
        mu_pooled=mu_pool,
        se_pooled=se_pool,
        df_pooled=df_pool,
        t_pooled=t_pool,
        p_two_sided=p2,
        ci_95_low=ci_lo,
        ci_95_high=ci_hi,
        cochran_q=q_stat,
        i2_pct=i2_pct,
    )


def evaluate_cross_model_gate(
    dev_records: Sequence[RunEvalRecord],
    heldout_records: Sequence[RunEvalRecord],
    *,
    min_heldout_vp: float = 1.5,
    max_heldout_p: float = 0.01,
    min_heldout_point_vp: float = 0.0,
    min_p_deg: float = 0.10,
    min_retention: float = 0.50,
    max_gpu_ratio: float = 1.05,
    require_gpu_ratio: bool = True,
) -> dict[str, Any]:
    """Run the complete Arkos 2.2 V2.1 Two-Part Statistical Cross-Model Gate + Hygiene checks."""
    if not dev_records:
        raise ValueError("dev_records must be non-empty")
    if not heldout_records:
        raise ValueError("heldout_records must be non-empty")

    dev_pool = ivw_pool(dev_records)
    ho_pool = ivw_pool(heldout_records)

    # Part 1: Held-Out Efficacy
    ho_min_point = min(r.paired_vp for r in heldout_records)
    p1_vp_ok = ho_pool.mu_pooled >= float(min_heldout_vp)
    p1_p_ok = ho_pool.p_two_sided < float(max_heldout_p)
    p1_all_pos_ok = all(r.paired_vp > float(min_heldout_point_vp) for r in heldout_records)
    part1_pass = bool(p1_vp_ok and p1_p_ok and p1_all_pos_ok)

    # Part 2: Cross-Model Interaction (Welch-Satterthwaite two-sample difference)
    delta_cross = ho_pool.mu_pooled - dev_pool.mu_pooled
    var_h = ho_pool.se_pooled ** 2
    var_d = dev_pool.se_pooled ** 2
    se_delta = math.sqrt(var_h + var_d)
    df_delta = ((var_h + var_d) ** 2) / (
        (var_h ** 2) / ho_pool.df_pooled + (var_d ** 2) / dev_pool.df_pooled
    )
    t_delta = delta_cross / se_delta
    p_two_sided_delta = student_t_two_sided_p(t_delta, df_delta)
    # One-sided degradation test: H0: delta_cross >= 0 vs H1: delta_cross < 0
    p_deg = student_t_cdf(t_delta, df_delta)
    t_crit_95 = student_t_crit_two_sided(0.05, df_delta)
    delta_ci_lo = delta_cross - t_crit_95 * se_delta
    delta_ci_hi = delta_cross + t_crit_95 * se_delta

    if dev_pool.mu_pooled > 0.0:
        retention_ratio: float | None = ho_pool.mu_pooled / dev_pool.mu_pooled
        retention_ok = ho_pool.mu_pooled >= float(min_retention) * dev_pool.mu_pooled
    else:
        retention_ratio = None
        retention_ok = ho_pool.mu_pooled >= dev_pool.mu_pooled

    p2_deg_ok = p_deg > float(min_p_deg)
    part2_pass = bool(p2_deg_ok and retention_ok)

    # Part 3: Hygiene across EVERY dev + held-out run
    all_records = list(dev_records) + list(heldout_records)
    hygiene_failures: list[str] = []
    for r in all_records:
        if r.failed != 0:
            hygiene_failures.append(f"{r.label}: failed={r.failed} != 0")
        if r.truncated != 0:
            hygiene_failures.append(f"{r.label}: truncated={r.truncated} != 0")
        if r.cg_eager_fallbacks != 0:
            hygiene_failures.append(f"{r.label}: cg_eager_fallbacks={r.cg_eager_fallbacks} != 0")
        if r.gpu_time_ratio is None:
            if require_gpu_ratio:
                hygiene_failures.append(f"{r.label}: missing gpu_time_ratio")
        elif r.gpu_time_ratio > float(max_gpu_ratio):
            hygiene_failures.append(
                f"{r.label}: gpu_time_ratio={r.gpu_time_ratio:.4f} > {max_gpu_ratio:.4f}"
            )
    part3_pass = len(hygiene_failures) == 0

    reasons: list[str] = []
    if not p1_vp_ok:
        reasons.append(
            f"Part1 FAIL: VP_heldout_pooled={ho_pool.mu_pooled:+.3f} < {min_heldout_vp:+.3f}"
        )
    if not p1_p_ok:
        reasons.append(
            f"Part1 FAIL: p_heldout_pooled={ho_pool.p_two_sided:.6f} >= {max_heldout_p:.4f}"
        )
    if not p1_all_pos_ok:
        reasons.append(
            f"Part1 FAIL: min held-out point VP={ho_min_point:+.3f} <= {min_heldout_point_vp:+.3f}"
        )
    if not p2_deg_ok:
        reasons.append(
            f"Part2 FAIL: one-sided degradation p_deg={p_deg:.6f} <= {min_p_deg:.3f} "
            f"(delta_cross={delta_cross:+.3f} +/- {se_delta:.3f})"
        )
    if not retention_ok:
        ret_s = f"{retention_ratio:.3f}x" if retention_ratio is not None else "n/a"
        reasons.append(
            f"Part2 FAIL: retention={ret_s} < {min_retention:.2f}x "
            f"(VP_heldout={ho_pool.mu_pooled:+.3f} vs VP_dev={dev_pool.mu_pooled:+.3f})"
        )
    for hf in hygiene_failures:
        reasons.append(f"Part3 Hygiene FAIL: {hf}")

    overall_pass = bool(part1_pass and part2_pass and part3_pass)
    return {
        "verdict": "PASS" if overall_pass else "FAIL",
        "overall_pass": overall_pass,
        "thresholds": {
            "min_heldout_vp": float(min_heldout_vp),
            "max_heldout_p": float(max_heldout_p),
            "min_heldout_point_vp": float(min_heldout_point_vp),
            "min_p_deg": float(min_p_deg),
            "min_retention": float(min_retention),
            "max_gpu_ratio": float(max_gpu_ratio),
            "require_gpu_ratio": bool(require_gpu_ratio),
        },
        "dev_pooled": asdict(dev_pool),
        "heldout_pooled": asdict(ho_pool),
        "part1_heldout_efficacy": {
            "pass": part1_pass,
            "vp_heldout_pooled": ho_pool.mu_pooled,
            "se_heldout_pooled": ho_pool.se_pooled,
            "df_heldout_pooled": ho_pool.df_pooled,
            "p_heldout_pooled": ho_pool.p_two_sided,
            "min_heldout_point_vp": ho_min_point,
            "checks": {
                "vp_ge_min": p1_vp_ok,
                "p_lt_max": p1_p_ok,
                "all_points_positive": p1_all_pos_ok,
            },
        },
        "part2_cross_model_interaction": {
            "pass": part2_pass,
            "delta_cross": delta_cross,
            "se_delta": se_delta,
            "df_delta": df_delta,
            "t_delta": t_delta,
            "p_two_sided_delta": p_two_sided_delta,
            "p_deg_one_sided": p_deg,
            "ci_95_delta": [delta_ci_lo, delta_ci_hi],
            "retention_ratio": retention_ratio,
            "checks": {
                "p_deg_gt_min": p2_deg_ok,
                "retention_ge_min": retention_ok,
            },
        },
        "part3_hygiene": {
            "pass": part3_pass,
            "failures": hygiene_failures,
        },
        "failure_reasons": reasons,
        "dev_runs": [asdict(r) for r in dev_records],
        "heldout_runs": [asdict(r) for r in heldout_records],
    }


def format_gate_report(report: dict[str, Any]) -> str:
    dev = report["dev_pooled"]
    ho = report["heldout_pooled"]
    p1 = report["part1_heldout_efficacy"]
    p2 = report["part2_cross_model_interaction"]
    p3 = report["part3_hygiene"]
    ci = p2["ci_95_delta"]
    ret_s = f"{p2['retention_ratio']:.3f}x" if p2["retention_ratio"] is not None else "n/a"
    lines = [
        f"=== Arkos 2.2 V2.1 Stage S2 Cross-Model Gate: {report['verdict']} ===",
        (
            f"Dev Pooled (k={dev['k_runs']}, deals={dev['total_deals']}): "
            f"{dev['mu_pooled']:+.3f} +/- {dev['se_pooled']:.3f} VP "
            f"(df={dev['df_pooled']:.1f}, p={dev['p_two_sided']:.6f}, "
            f"95% CI [{dev['ci_95_low']:+.3f}, {dev['ci_95_high']:+.3f}])"
        ),
        (
            f"Held-Out Pooled (k={ho['k_runs']}, deals={ho['total_deals']}): "
            f"{ho['mu_pooled']:+.3f} +/- {ho['se_pooled']:.3f} VP "
            f"(df={ho['df_pooled']:.1f}, p={ho['p_two_sided']:.6f}, "
            f"95% CI [{ho['ci_95_low']:+.3f}, {ho['ci_95_high']:+.3f}], I2={ho['i2_pct']:.1f}%)"
        ),
        (
            f"Part 1 (Held-Out Efficacy): {'PASS' if p1['pass'] else 'FAIL'} | "
            f"VP_ho={p1['vp_heldout_pooled']:+.3f}, p={p1['p_heldout_pooled']:.6f}, "
            f"min_point={p1['min_heldout_point_vp']:+.3f}"
        ),
        (
            f"Part 2 (Cross-Model Interaction): {'PASS' if p2['pass'] else 'FAIL'} | "
            f"delta_cross={p2['delta_cross']:+.3f} +/- {p2['se_delta']:.3f} VP "
            f"(df={p2['df_delta']:.1f}, 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]), "
            f"p_deg={p2['p_deg_one_sided']:.6f}, retention={ret_s}"
        ),
        f"Part 3 (Hygiene): {'PASS' if p3['pass'] else 'FAIL'}",
    ]
    if report["failure_reasons"]:
        lines.append("Failure Reasons:")
        for r in report["failure_reasons"]:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Arkos 2.2 V2.1 Stage S2 Two-Part Statistical Cross-Model Gate"
    )
    ap.add_argument("--dev-jsons", nargs="+", required=True, help="Dev model H2H/SPRT JSON path(s)")
    ap.add_argument("--heldout-jsons", nargs="+", required=True, help="Held-out model H2H/SPRT JSON path(s)")
    ap.add_argument("--min-heldout-vp", type=float, default=1.5)
    ap.add_argument("--max-heldout-p", type=float, default=0.01)
    ap.add_argument("--min-heldout-point-vp", type=float, default=0.0)
    ap.add_argument("--min-p-deg", type=float, default=0.10)
    ap.add_argument("--min-retention", type=float, default=0.50)
    ap.add_argument("--max-gpu-ratio", type=float, default=1.05)
    ap.add_argument(
        "--allow-missing-gpu-ratio",
        action="store_true",
        default=False,
        help="Allow JSONs that do not record gpu_time_ratio (e.g. CPU-only tests)",
    )
    ap.add_argument("--out-json", type=str, default="", help="Optional path to save full JSON verdict")
    args = ap.parse_args(argv)

    dev_recs = [load_eval_json(p, role="dev") for p in args.dev_jsons]
    ho_recs = [load_eval_json(p, role="heldout") for p in args.heldout_jsons]
    report = evaluate_cross_model_gate(
        dev_recs,
        ho_recs,
        min_heldout_vp=args.min_heldout_vp,
        max_heldout_p=args.max_heldout_p,
        min_heldout_point_vp=args.min_heldout_point_vp,
        min_p_deg=args.min_p_deg,
        min_retention=args.min_retention,
        max_gpu_ratio=args.max_gpu_ratio,
        require_gpu_ratio=(not args.allow_missing_gpu_ratio),
    )
    print(format_gate_report(report))
    if args.out_json.strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[SAVED] {out_p}")
    return 0 if report["overall_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
