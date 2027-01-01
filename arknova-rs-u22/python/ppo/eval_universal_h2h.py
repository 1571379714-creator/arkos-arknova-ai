#!/usr/bin/env python3
"""Universal Multi-Seat (`2P/3P/4P`) x Multi-Ruleset (`Base/Marine/Draft/Peaceful/Promo`) x 25-Map
Head-to-Head Evaluator supporting ALL three generations:
  - `v21u` `FastArkNovaV21UFPNet` (Arkos 2.2 Universal, native `encode_v21_batch_slabs`)
  - `v18`  `FastArkNovaPPONet` (`max_seats=2` or `max_seats=4`: Arkos 1.9 Universal 600M, Arkos 2.0 4.5B)
  - `v16`  `ArkNovaNet` (`ema_289M.pt`: legacy 1.6 Universal)

Runs batched paired games with full cyclic seat rotation (2P: 2 perms, 3P: 3 perms, 4P: 4 perms per deal)
and reports full `AGENTS.md §4` deal-level paired statistics:
  - 1st-place WR (exact two-sided Student-t vs `1 / n_players` null)
  - Zero-sum `HybridScore` (vs `0.0` null), `AvgRank`, `AvgVP`, `PairedVP`, `AvgT`, `EF = (VP + 114) / T`
  - `paired_sd`, `se_vp`, exact non-central Student-t `mde_80pct_vp`, `power_at_1vp`, `power_warnings`
  - Full `All` + `Fast` (`{map0, plana, plan3, plan3a}`) + `NonFast` breakdown!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

U22_ROOT = Path(os.environ.get("ARKNOVA_RS_ROOT", str(Path(__file__).resolve().parents[2])))
ORACLE_ROOT = Path(
    os.environ.get(
        "ARKNOVA_ORACLE_ROOT",
        "/mnt/f/OpenAI/Documents/Codex/2026-10-07/"
        "referenced-chatgpt-conversation-this-is-an/outputs/arknova-training/"
        "research/python-universal-audit-20261230",
    )
)
for p in (str(U22_ROOT), str(ORACLE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
_PY_EXT_DIR = U22_ROOT / "py_ext"
if _PY_EXT_DIR.is_dir():
    _py_ext_s = str(_PY_EXT_DIR)
    if _py_ext_s in sys.path:
        sys.path.remove(_py_ext_s)
    sys.path.insert(0, _py_ext_s)

import arknova_rs
from arknova import cards as py_cards, engine as py_engine
from arknova.rl import match as py_match, model as py_model
from python.parity.snapshot import canonical_option_keys
from python.ppo.model_ppo import configure_rocm_sdpa, load_ppo_checkpoint
from python.ppo.model_v21u_fp import is_v21u_fp_checkpoint, load_v21u_fp_checkpoint

configure_rocm_sdpa()

SACRED_HOLDOUT_RANGES: tuple[tuple[int, int], ...] = (
    (20261200, 20261299),
    (20262000, 20264499),
)

ALL_25 = [
    "map0", "plana", "plant1",
    "plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8",
    "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
    "plan9", "plan10", "plan11", "plan12", "plan13", "plan14",
]
MAPS_10 = ["map0", "plana", "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a"]
MAPS_EXP7 = ["plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14"]
FAST_RUSH_MAPS = frozenset({"plana", "map0", "plan3", "plan3a"})


# ---------------------------------------------------------------------------
# Exact Two-Sided Student-t & Non-Central Student-t Power (No Scipy Required)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    max_it = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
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


def _betainc_reg(a: float, b: float, x: float) -> float:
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
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return float(max(0.0, min(1.0, val)))


def _norm_ppf(p: float) -> float:
    p = float(p)
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    if p == 0.5:
        return 0.0
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= 1.0 - p_low:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    t = abs(float(t_stat))
    if not math.isfinite(t):
        return 0.0
    if t == 0.0:
        return 1.0
    if df <= 0:
        return float(math.erfc(t / math.sqrt(2.0)))
    x = float(df) / (float(df) + t * t)
    return _betainc_reg(0.5 * float(df), 0.5, x)


def _student_t_quantile(p: float, df: int) -> float:
    p = float(p)
    if p <= 0.5:
        return 0.0
    if df <= 0:
        return _norm_ppf(p)
    target_two_sided = 2.0 * (1.0 - p)
    lo = 0.0
    hi = max(4.0, _norm_ppf(p) * 2.0 + 2.0)
    while _student_t_two_sided_p(hi, df) > target_two_sided and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > target_two_sided:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_GL8_NODES = (
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
)
_GL8_WEIGHTS = (
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
)


def _noncentral_t_two_sided_power(df: int, t_crit: float, ncp: float) -> float:
    nu = int(df)
    tc = abs(float(t_crit))
    mu = abs(float(ncp))
    if nu <= 0:
        inv_s2 = 1.0 / math.sqrt(2.0)
        return float(min(1.0, max(0.0, 0.5 * math.erfc((tc - mu) * inv_s2) + 0.5 * math.erfc((tc + mu) * inv_s2))))
    if tc <= 0.0 or not math.isfinite(mu):
        return 1.0
    half_nu = 0.5 * float(nu)
    log_norm = math.log(2.0) + half_nu * math.log(half_nu) - math.lgamma(half_nu)
    mode = math.sqrt(float(nu - 1) / float(nu)) if nu > 1 else 0.0
    sigma_x = 1.0 / math.sqrt(2.0 * float(nu))
    x_lo = max(0.0, mode - 12.0 * sigma_x)
    x_hi = min(mode + 12.0 * sigma_x, (mu + 9.5) / tc)
    if x_hi <= x_lo:
        return 0.0
    x_star = mu / tc
    trans_w = 6.0 / tc
    cuts = [x_lo, x_hi]
    for pt in (x_star - trans_w, x_star, x_star + trans_w, mode):
        if x_lo < pt < x_hi:
            cuts.append(pt)
    cuts.sort()
    spans = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 1e-14]
    inv_s2 = 1.0 / math.sqrt(2.0)
    nu_m1 = float(nu - 1)
    n_panels = 8
    total = 0.0
    for sa, sb in spans:
        panel_w = (sb - sa) / float(n_panels)
        half_w = 0.5 * panel_w
        for p in range(n_panels):
            mid = sa + (p + 0.5) * panel_w
            panel_acc = 0.0
            for node, weight in zip(_GL8_NODES, _GL8_WEIGHTS):
                x = mid + half_w * node
                if x <= 0.0:
                    continue
                log_fx = log_norm + (nu_m1 * math.log(x) if nu > 1 else 0.0) - half_nu * x * x
                if log_fx < -700.0:
                    continue
                fx = math.exp(log_fx)
                tcx = tc * x
                cond_p = 0.5 * math.erfc((tcx - mu) * inv_s2) + 0.5 * math.erfc((tcx + mu) * inv_s2)
                panel_acc += weight * cond_p * fx
            total += half_w * panel_acc
    return float(max(0.0, min(1.0, total)))


def _noncentral_t_ncp_for_power(df: int, t_crit: float, target_power: float) -> float:
    tp = float(target_power)
    if tp <= 0.0:
        return 0.0
    if tp <= _noncentral_t_two_sided_power(df, t_crit, 0.0):
        return 0.0
    lo = 0.0
    hi = max(1.0, t_crit + _norm_ppf(min(0.999999, tp)))
    while _noncentral_t_two_sided_power(df, t_crit, hi) < tp and hi < 1e6:
        hi *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _noncentral_t_two_sided_power(df, t_crit, mid) < tp:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_t_summary(vals: list[float], *, null_mean: float = 0.0) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return {
            "deals": n,
            "mean": round(float(arr.mean()), 4) if n == 1 else None,
            "sd": None,
            "se": None,
            "t": None,
            "p": None,
        }
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(float(n))
    if se <= 1e-12:
        t_val = 0.0 if abs(mean - null_mean) <= 1e-12 else math.copysign(float("inf"), mean - null_mean)
        p_val = 1.0 if abs(mean - null_mean) <= 1e-12 else 0.0
    else:
        t_val = (mean - float(null_mean)) / se
        p_val = _student_t_two_sided_p(t_val, n - 1)
    return {
        "deals": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "se": round(se, 4),
        "t": round(t_val, 3) if math.isfinite(t_val) else None,
        "p": round(p_val, 6),
    }


def compute_paired_power_stats(
    vals: list[float],
    *,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return {
            "paired_deals": n,
            "paired_sd": None,
            "se_vp": None,
            "mde_80pct_vp": None,
            "power_at_1vp": None,
            "power_at_2vp": None,
            "power_warnings": ["<2 paired deals: insufficient for Student-t inference"],
        }
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(float(n))
    df = n - 1
    t_crit = _student_t_quantile(1.0 - 0.5 * alpha, df)
    ncp_target = _noncentral_t_ncp_for_power(df, t_crit, target_power)
    mde_80 = ncp_target * se
    if se > 1e-12:
        pwr1 = _noncentral_t_two_sided_power(df, t_crit, 1.0 / se)
        pwr2 = _noncentral_t_two_sided_power(df, t_crit, 2.0 / se)
    else:
        pwr1 = 1.0
        pwr2 = 1.0
    warnings: list[str] = []
    if n < 25:
        warnings.append(f"low_deals(n={n}<25)")
    if pwr1 < 0.80:
        warnings.append(f"underpowered_at_1vp(power={pwr1:.3f}<0.80,mde80={mde_80:.2f}VP)")
    return {
        "paired_deals": n,
        "paired_sd": round(sd, 3),
        "se_vp": round(se, 3),
        "mde_80pct_vp": round(mde_80, 3),
        "power_at_1vp": round(pwr1, 4),
        "power_at_2vp": round(pwr2, 4),
        "power_warnings": warnings,
    }


def assert_safe_eval_seeds(seed_base: int, n_deals: int, *, max_offset: int = 8000, allow_holdout: bool = False) -> None:
    if allow_holdout:
        return
    lo = int(seed_base)
    hi = int(seed_base) + int(max_offset) + max(1, int(n_deals))
    for flo, fhi in SACRED_HOLDOUT_RANGES:
        if max(lo, flo) <= min(hi, fhi):
            raise ValueError(
                f"seed_base={seed_base} ([{lo}..{hi}]) overlaps SACRED HOLDOUT [{flo}..{fhi}]! "
                "Use clean Dev seeds (e.g., >=20390000) or pass --allow-holdout-seeds ONLY on user-authorized final gates."
            )


def hybrid_rank_score(scores: list[int], tiebreaks: list[int]) -> tuple[list[float], list[float]]:
    n = len(scores)
    slots = {
        2: [1.0, -1.0],
        3: [1.0, -0.3, -0.7],
        4: [1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0],
    }[n]
    order = sorted(range(n), key=lambda i: (scores[i], tiebreaks[i]), reverse=True)
    outs = [0.0] * n
    ranks = [0.0] * n
    i = 0
    while i < n:
        key = (scores[order[i]], tiebreaks[order[i]])
        j = i + 1
        while j < n and (scores[order[j]], tiebreaks[order[j]]) == key:
            j += 1
        avg_s = sum(slots[r] for r in range(i, j)) / (j - i)
        avg_r = sum(r + 1 for r in range(i, j)) / (j - i)
        for r in range(i, j):
            outs[order[r]] = avg_s
            ranks[order[r]] = avg_r
        i = j
    return outs, ranks


def _to_device_v21_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    nb = device.type == "cuda"
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = _to_device_v21_batch(v, device)
        elif isinstance(v, torch.Tensor):
            t = v.view(torch.float16) if v.dtype == torch.uint16 else v
            out[k] = t.to(device, non_blocking=nb)
        elif isinstance(v, np.ndarray):
            arr = np.ascontiguousarray(v)
            if arr.dtype == np.uint16 and k in ("fp16_slab", "fp16", "priv_fp16_slab"):
                arr = arr.view(np.float16)
            out[k] = torch.from_numpy(arr).to(device, non_blocking=nb)
        else:
            out[k] = v
    return out


class AgentWrapper:
    def __init__(self, ckpt_path: str, device: torch.device, label: str = ""):
        self.path = str(ckpt_path)
        self.label = label or Path(ckpt_path).stem
        self.device = device
        raw = torch.load(self.path, map_location="cpu", weights_only=False)
        if is_v21u_fp_checkpoint(raw):
            self.kind = "v21u"
            self.net, self.meta = load_v21u_fp_checkpoint(self.path, device, use_ema=True, strict_v21_inputs=True)
            self.net.eval()
            self.max_seats = int(self.net.max_seats)
            self.encoder = None
        elif "ppo_schema_version" in raw and "cfg" in raw:
            self.kind = "v18"
            self.net, self.meta = load_ppo_checkpoint(self.path, device, use_ema=True)
            self.net.eval()
            self.max_seats = int(self.net.max_seats)
            self.encoder = None
        else:
            self.kind = "v16"
            self.net, self.encoder = py_match.load(self.path, device)
            self.net.eval()
            self.max_seats = int(getattr(self.net, "max_seats", 4))
            self.meta = {"version": raw.get("version", 16), "decisions": raw.get("decisions", 0)}

    @torch.inference_mode(False)
    @torch.no_grad()
    def choose_batch(self, items: list[dict[str, Any]], use_bf16: bool = True) -> list[int]:
        if not items:
            return []
        if self.kind == "v21u":
            slab = arknova_rs.encode_v21_batch_slabs(
                [it["rs_env"] for it in items],
                privileged=False,
                include_options=True,
            )
            gb = _to_device_v21_batch(slab, self.device)
            pk = int(gb.get("pack_len", 1))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")):
                pout = self.net.forward_policy_only(gb, pack_len=pk)
            logp = pout["logp"].float()
            counts_list = [int(c) for c in gb["opt_slab"]["counts"].detach().cpu().tolist()]
            return [int(part.argmax().item()) for part in torch.split(logp, counts_list)]
        elif self.kind == "v16":
            enc = self.encoder
            extra: dict[str, Any] = {}
            if getattr(self.net, "lookahead", False):
                extra["lookahead"] = True
            if getattr(self.net, "map_encoder", False) and getattr(enc, "VERSION", 0) >= 16:
                extra["compact_maps"] = True
            if getattr(enc, "VERSION", 0) >= 17:
                extra["max_seats"] = self.max_seats
            obs_list = [enc.observe(it["py_st"], it["py_opts"], **extra) for it in items]
            batch = py_model.to_tensors(enc.collate(obs_list), self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")):
                logits, _, _ = self.net(batch, need_value=False)
            return [int(part.argmax().item()) for part in torch.split(logits.float(), batch["counts"].tolist())]
        else:
            obs_list = [
                it["rs_env"].encode_v17(
                    privileged=False,
                    max_seats=self.max_seats,
                    compact_option_cells=True,
                    omit_option_effects=True,
                    v18_housing=True,
                )
                for it in items
            ]
            counts_list = [int(o["option_words"].shape[0]) for o in obs_list]
            owners = np.concatenate([np.full(c, i, dtype=np.int64) for i, c in enumerate(counts_list)])
            keys = list(obs_list[0].keys())
            batch: dict[str, torch.Tensor] = {}
            for k in keys:
                a0 = np.asarray(obs_list[0][k])
                if a0.ndim == 0:
                    continue
                arr = np.concatenate([np.asarray(o[k]) for o in obs_list], axis=0)
                batch[k] = torch.from_numpy(arr).to(self.device)
            batch["counts"] = torch.tensor(counts_list, dtype=torch.long, device=self.device)
            batch["owner"] = torch.from_numpy(owners).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")):
                logp, _, _ = self.net.forward_act(batch, need_value=False)
            return [int(part.argmax().item()) for part in torch.split(logp.float(), counts_list)]


def _advance_forced(g: dict[str, Any]) -> None:
    rs_env = g["rs_env"]
    py_st = g["py_st"]
    while not rs_env.is_over():
        rs_keys = rs_env.legal_keys_json()
        if len(rs_keys) != 1:
            g["rs_keys"] = rs_keys
            if py_st is not None:
                py_opts = py_engine.legal_options(py_st)
                py_keys = canonical_option_keys(py_opts)
                g["py_opts"] = py_opts
                g["py_keys"] = py_keys
            return
        rs_env.step_by_key_json(rs_keys[0])
        if py_st is not None:
            py_opts = py_engine.legal_options(py_st)
            py_engine.step(py_st, py_opts[0])


def run_suite(
    agent_a: AgentWrapper,
    agent_b: AgentWrapper,
    *,
    n_players: int,
    ruleset: str,
    marine_draft: bool,
    peaceful: bool,
    promo_packs: str,
    maps: list[str],
    n_deals: int,
    seed_base: int,
    batch_games: int = 24,
    max_decisions_per_seat: int = 1200,
    two_vs_two: bool = False,
    use_bf16: bool = True,
) -> dict[str, Any]:
    need_py = (agent_a.kind == "v16" or agent_b.kind == "v16")
    py_promos = py_cards.parse_promo_packs(promo_packs) if need_py else ()
    max_dec = max_decisions_per_seat * n_players

    # Build paired cyclic seat assignments per deal
    schedule: list[tuple[int, int, str, list[str], list[int]]] = []
    deal_maps: list[str] = []
    for d in range(n_deals):
        deal_seed = seed_base + d
        m = maps[d % len(maps)]
        deal_maps.append(m)
        seat_maps = [m] * n_players
        if n_players == 4 and two_vs_two:
            for rot in ([0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]):
                schedule.append((d, deal_seed, m, seat_maps, rot))
        else:
            for a_seat in range(n_players):
                assign = [1] * n_players
                assign[a_seat] = 0
                schedule.append((d, deal_seed, m, seat_maps, assign))

    agents = [agent_a, agent_b]
    a_wins = 0.0
    a_hyb = 0.0
    a_rank = 0.0
    a_vp = 0.0
    b_vp = 0.0
    a_turns = 0.0
    b_turns = 0.0
    a_cnt = 0
    b_cnt = 0
    finished = 0
    truncated = 0
    failed = 0

    # Per-deal accumulators for exact deal-level paired Student-t stats
    per_deal_wr: list[list[float]] = [[] for _ in range(n_deals)]
    per_deal_vp: list[list[float]] = [[] for _ in range(n_deals)]
    per_deal_hyb: list[list[float]] = [[] for _ in range(n_deals)]

    t0 = time.time()
    idx = 0
    while idx < len(schedule):
        chunk = schedule[idx : idx + batch_games]
        idx += len(chunk)
        active: list[dict[str, Any]] = []
        for deal_idx, deal_seed, mname, seat_maps, assign in chunk:
            rs_env = arknova_rs.ParityEnv(
                seed=deal_seed,
                use_py_rng=need_py,
                map_name=seat_maps[0],
                seat_maps=seat_maps,
                n_players=n_players,
                ruleset=ruleset,
                marine_draft=marine_draft,
                peaceful=peaceful,
                promo_packs=promo_packs,
            )
            py_st = (
                py_engine.new_game(
                    n_players=n_players,
                    seed=deal_seed,
                    map_name=seat_maps[0],
                    marine_preview=(ruleset == "marine"),
                    marine_draft=marine_draft,
                    peaceful=peaceful,
                    seat_maps=seat_maps,
                    promo_packs=py_promos,
                )
                if need_py
                else None
            )
            g = {
                "deal_idx": deal_idx,
                "map_name": mname,
                "rs_env": rs_env,
                "py_st": py_st,
                "assign": assign,
                "steps": 0,
            }
            _advance_forced(g)
            active.append(g)

        while active:
            by_agent: list[list[dict[str, Any]]] = [[], []]
            still = []
            for g in active:
                if g["rs_env"].is_over():
                    finished += 1
                    scores = list(g["rs_env"].scores())
                    snap = json.loads(g["rs_env"].snapshot_json())
                    turns_list = [int(pl["turns_taken"]) for pl in snap["players"]]
                    tb_list = [int(pl.get("projects_supported", len(pl.get("support_history", [])))) for pl in snap["players"]]
                    winners = set(g["rs_env"].winners())
                    outs, rnks = hybrid_rank_score(scores, tb_list)
                    g_a_scores: list[float] = []
                    g_b_scores: list[float] = []
                    g_a_w: list[float] = []
                    g_a_h: list[float] = []
                    for s, ag in enumerate(g["assign"]):
                        if ag == 0:
                            a_cnt += 1
                            a_vp += scores[s]
                            a_turns += turns_list[s]
                            a_hyb += outs[s]
                            a_rank += rnks[s]
                            w_s = (1.0 / len(winners)) if s in winners else 0.0
                            a_wins += w_s
                            g_a_scores.append(float(scores[s]))
                            g_a_w.append(w_s)
                            g_a_h.append(float(outs[s]))
                        else:
                            b_cnt += 1
                            b_vp += scores[s]
                            b_turns += turns_list[s]
                            g_b_scores.append(float(scores[s]))
                    if g_a_scores and g_b_scores:
                        di = int(g["deal_idx"])
                        per_deal_wr[di].append(float(np.mean(g_a_w)))
                        per_deal_vp[di].append(float(np.mean(g_a_scores) - np.mean(g_b_scores)))
                        per_deal_hyb[di].append(float(np.mean(g_a_h)))
                    continue
                if g["steps"] >= max_dec:
                    truncated += 1
                    continue
                tm = int(g["rs_env"].to_move())
                ag = g["assign"][tm]
                by_agent[ag].append(g)
                still.append(g)
            active = still
            if not active:
                break

            for ag_idx in (0, 1):
                grp = by_agent[ag_idx]
                if not grp:
                    continue
                picks = agents[ag_idx].choose_batch(grp, use_bf16=use_bf16)
                for g, pick in zip(grp, picks):
                    if agents[ag_idx].kind == "v16":
                        chosen_key = g["py_keys"][pick]
                        py_engine.step(g["py_st"], g["py_opts"][pick])
                        g["rs_env"].step_by_key_json(chosen_key)
                    else:
                        chosen_key = g["rs_keys"][pick]
                        g["rs_env"].step_by_key_json(chosen_key)
                        if g["py_st"] is not None:
                            py_i = g["py_keys"].index(chosen_key)
                            py_engine.step(g["py_st"], g["py_opts"][py_i])
                    g["steps"] += 1
                    _advance_forced(g)

    # Aggregate complete paired deals (`len(rotations) == expected_rot`) + Fast/NonFast split
    exp_rot = 4 if (n_players == 4 and two_vs_two) else n_players
    deal_wr_all: list[float] = []
    deal_vp_all: list[float] = []
    deal_hyb_all: list[float] = []
    deal_vp_fast: list[float] = []
    deal_wr_fast: list[float] = []
    deal_vp_nonfast: list[float] = []
    deal_wr_nonfast: list[float] = []
    for d in range(n_deals):
        if len(per_deal_vp[d]) == exp_rot:
            m_wr = float(np.mean(per_deal_wr[d]))
            m_vp = float(np.mean(per_deal_vp[d]))
            m_hyb = float(np.mean(per_deal_hyb[d]))
            deal_wr_all.append(m_wr)
            deal_vp_all.append(m_vp)
            deal_hyb_all.append(m_hyb)
            if deal_maps[d] in FAST_RUSH_MAPS:
                deal_vp_fast.append(m_vp)
                deal_wr_fast.append(m_wr)
            else:
                deal_vp_nonfast.append(m_vp)
                deal_wr_nonfast.append(m_wr)

    wr_null = 1.0 / float(n_players)
    wr_stats = paired_t_summary(deal_wr_all, null_mean=wr_null)
    vp_stats = paired_t_summary(deal_vp_all, null_mean=0.0)
    hyb_stats = paired_t_summary(deal_hyb_all, null_mean=0.0)
    pwr_stats = compute_paired_power_stats(deal_vp_all)
    fast_vp_stats = paired_t_summary(deal_vp_fast, null_mean=0.0)
    fast_wr_stats = paired_t_summary(deal_wr_fast, null_mean=wr_null)
    nonfast_vp_stats = paired_t_summary(deal_vp_nonfast, null_mean=0.0)
    nonfast_wr_stats = paired_t_summary(deal_wr_nonfast, null_mean=wr_null)

    avg_a_vp = a_vp / max(1, a_cnt)
    avg_b_vp = b_vp / max(1, b_cnt)
    avg_a_t = a_turns / max(1, a_cnt)
    avg_b_t = b_turns / max(1, b_cnt)
    return {
        "n_players": n_players,
        "ruleset": ruleset,
        "draft": marine_draft,
        "peaceful": peaceful,
        "games": len(schedule),
        "finished": finished,
        "truncated": truncated,
        "failed": failed,
        "complete_deals": len(deal_vp_all),
        "a_wr": round(a_wins / max(1, a_cnt), 5),
        "wr_null": round(wr_null, 5),
        "p_wr": wr_stats["p"],
        "t_wr": wr_stats["t"],
        "a_hybrid": round(a_hyb / max(1, a_cnt), 5),
        "p_hyb": hyb_stats["p"],
        "t_hyb": hyb_stats["t"],
        "a_rank": round(a_rank / max(1, a_cnt), 4),
        "a_vp": round(avg_a_vp, 3),
        "b_vp": round(avg_b_vp, 3),
        "paired_vp": round(avg_a_vp - avg_b_vp, 3),
        "p_vp": vp_stats["p"],
        "t_vp": vp_stats["t"],
        "paired_sd": pwr_stats["paired_sd"],
        "se_vp": pwr_stats["se_vp"],
        "mde_80pct_vp": pwr_stats["mde_80pct_vp"],
        "power_at_1vp": pwr_stats["power_at_1vp"],
        "power_at_2vp": pwr_stats["power_at_2vp"],
        "power_warnings": pwr_stats["power_warnings"],
        "fast_maps": {
            "deals": fast_vp_stats["deals"],
            "wr": fast_wr_stats["mean"],
            "p_wr": fast_wr_stats["p"],
            "paired_vp": fast_vp_stats["mean"],
            "se_vp": fast_vp_stats["se"],
            "p_vp": fast_vp_stats["p"],
        },
        "nonfast_maps": {
            "deals": nonfast_vp_stats["deals"],
            "wr": nonfast_wr_stats["mean"],
            "p_wr": nonfast_wr_stats["p"],
            "paired_vp": nonfast_vp_stats["mean"],
            "se_vp": nonfast_vp_stats["se"],
            "p_vp": nonfast_vp_stats["p"],
        },
        "a_turns": round(avg_a_t, 2),
        "b_turns": round(avg_b_t, 2),
        "a_ef": round((avg_a_vp + 114.0) / max(1e-6, avg_a_t), 4),
        "b_ef": round((avg_b_vp + 114.0) / max(1e-6, avg_b_t), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Universal 2P/3P/4P x Base/Marine/Draft/Peaceful x 25-Map H2H Evaluator (`v21u`/`v18`/`v16`)."
    )
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bf16", action="store_true", default=False)
    ap.add_argument("--n-deals", type=int, default=25, help="Deals per mode (25 = full 25-map coverage)")
    ap.add_argument("--seed-base", type=int, default=20390000, help="Clean Dev seed base (Sacred Holdout guarded)")
    ap.add_argument("--allow-holdout-seeds", action="store_true", default=False, help="Override Sacred Holdout guard ONLY for user-authorized final gates")
    ap.add_argument("--batch-games", type=int, default=24)
    ap.add_argument("--suite", default="full", choices=["quick", "full", "2p_only", "retention_2p"])
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    assert_safe_eval_seeds(args.seed_base, args.n_deals, max_offset=8000, allow_holdout=bool(args.allow_holdout_seeds))

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and dev.type == "cuda"
    ag_a = AgentWrapper(args.ckpt_a, dev, args.label_a)
    ag_b = AgentWrapper(args.ckpt_b, dev, args.label_b)
    print(f"Agent A ({ag_a.label}): kind={ag_a.kind} max_seats={ag_a.max_seats} | {ag_a.path}")
    print(f"Agent B ({ag_b.label}): kind={ag_b.kind} max_seats={ag_b.max_seats} | {ag_b.path}", flush=True)

    if args.suite == "retention_2p":
        specs = [
            ("2P_Marine_Draft_25m", 2, "marine", True, False, "all", ALL_25, args.n_deals, 0),
        ]
    elif args.suite == "2p_only":
        specs = [
            ("2P_Marine_Draft_25m", 2, "marine", True, False, "all", ALL_25, args.n_deals, 0),
            ("2P_Marine_NoDraft_25m", 2, "marine", False, False, "all", ALL_25, args.n_deals, 1000),
            ("2P_Base_25m", 2, "base", False, False, "none", ALL_25, args.n_deals, 2000),
            ("2P_Peaceful_25m", 2, "marine", False, True, "all", ALL_25, args.n_deals, 3000),
        ]
    elif args.suite == "quick":
        specs = [
            ("2P_Marine_Draft_25m", 2, "marine", True, False, "all", ALL_25, args.n_deals, 0),
            ("2P_Base_25m", 2, "base", False, False, "none", ALL_25, args.n_deals, 1000),
            ("3P_Marine_Draft_25m", 3, "marine", True, False, "all", ALL_25, args.n_deals, 2000),
            ("4P_Marine_Draft_25m", 4, "marine", True, False, "all", ALL_25, args.n_deals, 3000),
            ("3P_Base_25m", 3, "base", False, False, "none", ALL_25, args.n_deals, 4000),
        ]
    else:
        specs = [
            ("2P_Marine_Draft_25m", 2, "marine", True, False, "all", ALL_25, args.n_deals, 0),
            ("2P_Marine_NoDraft_25m", 2, "marine", False, False, "all", ALL_25, args.n_deals, 1000),
            ("2P_Base_25m", 2, "base", False, False, "none", ALL_25, args.n_deals, 2000),
            ("2P_Peaceful_25m", 2, "marine", False, True, "all", ALL_25, args.n_deals, 3000),
            ("3P_Marine_Draft_25m", 3, "marine", True, False, "all", ALL_25, args.n_deals, 4000),
            ("3P_Base_25m", 3, "base", False, False, "none", ALL_25, args.n_deals, 5000),
            ("4P_Marine_Draft_25m", 4, "marine", True, False, "all", ALL_25, args.n_deals, 6000),
            ("4P_Base_25m", 4, "base", False, False, "none", ALL_25, args.n_deals, 7000),
        ]

    results: dict[str, Any] = {}
    for name, np_, rs, dr, pf, pr, mps, nd, off in specs:
        if np_ > min(ag_a.max_seats, ag_b.max_seats):
            continue
        r = run_suite(
            ag_a, ag_b, n_players=np_, ruleset=rs, marine_draft=dr, peaceful=pf,
            promo_packs=pr, maps=mps, n_deals=nd, seed_base=args.seed_base + off,
            batch_games=args.batch_games, use_bf16=use_bf16,
        )
        results[name] = r
        p_vp_s = f"{r['p_vp']:.4f}" if r["p_vp"] is not None else "n/a"
        p_wr_s = f"{r['p_wr']:.4f}" if r["p_wr"] is not None else "n/a"
        mde_s = f"{r['mde_80pct_vp']:.2f}" if r["mde_80pct_vp"] is not None else "n/a"
        pw1_s = f"{r['power_at_1vp']*100:.0f}%" if r["power_at_1vp"] is not None else "n/a"
        fm = r["fast_maps"]
        nfm = r["nonfast_maps"]
        fast_s = f"{fm['paired_vp']:+.1f}({fm['deals']}d)" if fm["paired_vp"] is not None else "n/a"
        nfast_s = f"{nfm['paired_vp']:+.1f}({nfm['deals']}d)" if nfm["paired_vp"] is not None else "n/a"
        print(
            f"  {name:24s} ({r['finished']:3d}/{r['games']:3d}g trunc={r['truncated']}) | "
            f"WR={r['a_wr']*100:5.1f}%(p={p_wr_s}) | Hyb={r['a_hybrid']:+.3f} | Rank={r['a_rank']:.2f}/{np_} | "
            f"dVP={r['paired_vp']:+.2f}(sd={r['paired_sd']},p={p_vp_s},MDE80={mde_s},pwr1={pw1_s}) | "
            f"Fast={fast_s} NonFast={nfast_s} | EF={r['a_ef']:.3f} vs {r['b_ef']:.3f} ({r['elapsed_s']:.1f}s)",
            flush=True,
        )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
