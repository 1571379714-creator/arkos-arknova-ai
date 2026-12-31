#!/usr/bin/env python3
"""Pure-CPU verification & inspection tool for Arkos 2.2 export bundles (Phase A / Phase B)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HSA_ENABLE_DXG_DETECTION"] = "0"

import numpy as np

from schema import validate_npz_dataset


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=str, required=True)
    args = ap.parse_args()

    exp_dir = Path(args.export_dir)
    manifest = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    print(f"=== Manifest phase={manifest.get('phase')} teacher_sha={manifest.get('teacher_sha256')} ===")

    # 1. Verify SHA256 & byte lengths of every listed file
    for fname, meta in manifest["files"].items():
        fp = exp_dir / fname
        actual_bytes = fp.stat().st_size
        actual_sha = sha256_file(fp)
        assert actual_bytes == meta["bytes"], f"{fname}: size {actual_bytes} != {meta['bytes']}"
        assert actual_sha == meta["sha256"], f"{fname}: sha256 {actual_sha} != {meta['sha256']}"
        print(f"  [SHA256 OK] {fname}: {actual_bytes:,} B | {actual_sha}")

    # 2. Inspect & fail-closed validate train/val NPZ
    for tag, fname, sr_key in (
        ("d1_train", "a22_180b_vobs_frames_2p_train.npz", "d1_train"),
        ("d1_val", "a22_180b_vobs_frames_2p_val.npz", "d1_val"),
    ):
        fp = exp_dir / fname
        if not fp.is_file():
            continue
        with np.load(fp, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        print(f"\n--- {tag} ({fname}) keys ({len(data)}) ---")
        for k, arr in data.items():
            print(f"  {k:20s}: shape={str(arr.shape):16s} dtype={arr.dtype}")
        sr = tuple(manifest["seed_ranges"][sr_key])
        diag = validate_npz_dataset(data, expected_seed_range=sr)
        print(f"  [VALIDATE OK] {diag}")
        vw = data["v_obs_win"].astype(np.float32)
        vm = data["v_obs_mgn"].astype(np.float32)
        on = data["is_on_trajectory"] == 1
        mcw = data["mc_win"][on].astype(np.float32)
        mcm = data["mc_mgn"][on].astype(np.float32)
        print(
            f"  v_obs_win: min={vw.min():.4f} max={vw.max():.4f} mean={vw.mean():.4f} std={vw.std():.4f} | "
            f"v_obs_mgn: min={vm.min():.2f} max={vm.max():.2f} mean={vm.mean():.2f} std={vm.std():.2f}"
        )
        print(
            f"  mc_win(on): min={mcw.min():.4f} max={mcw.max():.4f} mean={mcw.mean():.4f} | "
            f"mc_mgn(on): min={mcm.min():.2f} max={mcm.max():.2f} mean={mcm.mean():.2f} | "
            f"corr(v_obs_win, mc_win)={np.corrcoef(vw[on], mcw)[0,1]:.4f}"
        )
        gids = data["root_group_id"]
        pos_g = gids[gids >= 0]
        uniq_g = np.unique(pos_g)
        print(
            f"  root_group_id>=0 rows={len(pos_g):,} unique_groups={len(uniq_g):,} "
            f"has_viewer_seat={'viewer_seat' in data} turns_ge_15={(data['phi_v2_scalars'][:,8]*40.0 >= 15.0).sum():,}"
        )
        # Check scalar distributions / NaNs / saturated clamp
        sc = data["phi_v2_scalars"].astype(np.float32)
        print(
            f"  scalars: min={sc.min():.4f} max={sc.max():.4f} "
            f"vp_diff_std={sc[:,95].std():.4f} me_vp_std={sc[:,19].std():.4f}"
        )

    # 3. Inspect D2 priors JSON structure
    p_fp = exp_dir / "a22_180b_priors_2p.json"
    if p_fp.is_file():
        pj = json.loads(p_fp.read_text(encoding="utf-8"))
        print(f"\n--- D2 priors JSON top keys: {list(pj.keys())} ---")
        t1 = pj.get("T1_cards", {})
        print(f"  T1_cards subkeys: { {k: len(v) for k, v in t1.items()} }")
        m2 = t1.get("marine_2p", {})
        if m2:
            k0 = next(iter(m2))
            print(f"  T1 sample[{k0}]: {m2[k0]}")
        t2 = pj.get("T2_action_draft", {})
        print(f"  T2 keys: {list(t2.keys())}")
        if "by_variant_map_2p" in t2:
            print(f"  T2 by_variant_map_2p shape: {len(t2['by_variant_map_2p'])} x {len(t2['by_variant_map_2p'][0])}, sample={t2['by_variant_map_2p'][0][0]}")
        if "pair_synergy_20x20" in t2:
            print(f"  T2 pair_synergy_20x20 shape: {len(t2['pair_synergy_20x20'])} x {len(t2['pair_synergy_20x20'][0])}, sample[0][1]={t2['pair_synergy_20x20'][0][1]}")
        t3 = pj.get("T3_maps_25", [])
        print(f"  T3_maps_25 len={len(t3)}, sample[0]={t3[0] if t3 else None}")
        t4 = pj.get("T4_tempo_curves", {})
        print(f"  T4 keys={list(t4.keys())}, by_mode keys={list(t4.get('by_mode', {}).keys())}")
        b8 = t4.get("by_mode", {}).get("2p_marine", {}).get("buckets_8", [])
        print(f"  T4 2p_marine buckets_8 len={len(b8)}, b[0]={b8[0] if b8 else None}, b[-1]={b8[-1] if b8 else None}")

    # 4. Inspect D3 golden JSONL
    g_fp = exp_dir / "a22_180b_parity_golden_256.jsonl"
    if g_fp.is_file():
        lines = [ln for ln in g_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        row0 = json.loads(lines[0])
        print(f"\n--- D3 golden JSONL: {len(lines)} lines ---")
        print(f"  row0 top keys: {list(row0.keys())}")
        print(f"  row0 expected_inputs keys: {list(row0.get('expected_inputs', {}).keys())}")
        print(f"  row0 teacher_v_obs: {row0.get('teacher_v_obs')}")


if __name__ == "__main__":
    main()
