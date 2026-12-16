"""In-process CPU adapter for Arkos 1.8 / v18 Rust-PPO checkpoints (M4/M3v3) — pure policy + calibrated V_obs, no search."""
from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from arknova import cards as an_cards, state as S

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
ORACLE_ROOT = Path(
    os.environ.get("ARKNOVA_ORACLE_ROOT")
    or (
        str(REPO_ROOT / "oracle" / "python-marine-draft")
        if (REPO_ROOT / "oracle" / "python-marine-draft").is_dir()
        else str(TOOLS_DIR.parents[3] / "research" / "python-marine-draft-20261114")
    )
)
RS_ROOT = Path(
    os.environ.get("ARKNOVA_RS_U19_V43_ROOT")
    or os.environ.get("ARKNOVA_RS_ROOT")
    or (
        str(REPO_ROOT / "macro-search" / "v43-mp")
        if (REPO_ROOT / "macro-search" / "v43-mp").is_dir()
        else str(TOOLS_DIR.parents[3] / "research" / "arknova-rs")
    )
)

_SPECIAL_HOUSING_KINDS = frozenset({"petting_zoo", "reptile_house", "aviary"})
_INT_KEYS = frozenset({
    "context",
    "sets",
    "option_words",
    "option_cards",
    "option_slots",
    "option_cell_ids",
    "counts",
    "owner",
    "maps_bid",
    "priv_sets",
})

_LOADED_MODULES: tuple[Any, Any] | None = None


def _ensure_v18_modules() -> tuple[Any, Any]:
    """Load `ORACLE_ROOT/arknova/rl/encode.py` and `RS_ROOT/python/ppo/model_ppo.py` without breaking `work` runtime."""
    global _LOADED_MODULES
    if _LOADED_MODULES is not None:
        return _LOADED_MODULES

    if not hasattr(an_cards, "icons_ro"):
        an_cards.icons_ro = an_cards.icons
    if not hasattr(S.Zoo, "_map_ver"):
        S.Zoo._map_ver = 0

    enc_path = ORACLE_ROOT / "arknova" / "rl" / "encode.py"
    if not enc_path.is_file():
        raise FileNotFoundError(f"缺少 v18 编码器脚本: {enc_path}")
    rs_str = str(RS_ROOT)
    if rs_str not in sys.path:
        sys.path.append(rs_str)

    enc_spec = importlib.util.spec_from_file_location("arknova_research_encode_v18", str(enc_path))
    if enc_spec is None or enc_spec.loader is None:
        raise ImportError(f"无法加载 v18 编码器: {enc_path}")
    encode_v18 = importlib.util.module_from_spec(enc_spec)

    prev_encode = sys.modules.get("arknova.rl.encode")
    prev_model_ppo = sys.modules.get("python.ppo.model_ppo")
    sys.modules["arknova.rl.encode"] = encode_v18
    try:
        encode_v18.__package__ = "arknova.rl"
        enc_spec.loader.exec_module(encode_v18)
        if prev_model_ppo is not None:
            importlib.reload(prev_model_ppo)
            model_ppo = prev_model_ppo
        else:
            from python.ppo import model_ppo  # type: ignore[no-redef]
    finally:
        if prev_encode is not None:
            sys.modules["arknova.rl.encode"] = prev_encode
        else:
            sys.modules.pop("arknova.rl.encode", None)

    _LOADED_MODULES = (encode_v18, model_ppo)
    return _LOADED_MODULES


def _determinize_hidden_for_value(state: S.State, actor: int) -> S.State:
    """Clone `state` and reshuffle opponent-hidden pools so `V_world` has zero leakage & calibrated priv."""
    w = S.clone(state)
    w.log = None
    seed_val = (int(getattr(state, "seed", 0)), actor, len(state.deck), len(state.final_deck), len(state.players[actor].hand))
    rng = random.Random(repr(seed_val))

    pool = list(w.deck)
    hide_display = bool(
        w.ruleset == "marine"
        and w.stack
        and w.stack[-1].kind in ("action_draft", "setup_keep")
        and getattr(w, "display", None)
    )
    n_disp = len(w.display) if hide_display else 0
    if hide_display:
        pool.extend(w.display)

    opp_info = []
    for pl in w.players:
        if pl.idx == actor:
            opp_info.append((pl.idx, None, 0, None, 0))
            continue
        pub = list(getattr(pl, "public_hand", ()))
        kept, hidden_cnt = [], 0
        for c in pl.hand:
            if c in pub:
                kept.append(c)
                pub.remove(c)
            else:
                pool.append(c)
                hidden_cnt += 1
        kept_stored, stored_hidden = [], 0
        for c in getattr(pl, "stored_cards", ()):
            if c in pub:
                kept_stored.append(c)
                pub.remove(c)
            else:
                pool.append(c)
                stored_hidden += 1
        opp_info.append((pl.idx, kept, hidden_cnt, kept_stored, stored_hidden))
    pool.sort()
    rng.shuffle(pool)
    pos = 0
    if hide_display:
        w.display = pool[pos : pos + n_disp]
        pos += n_disp
    for idx, kept, hidden_cnt, kept_stored, stored_hidden in opp_info:
        if kept is not None:
            w.players[idx].hand = kept + pool[pos : pos + hidden_cnt]
            pos += hidden_cnt
            if kept_stored or stored_hidden:
                w.players[idx].stored_cards = kept_stored + pool[pos : pos + stored_hidden]
                pos += stored_hidden
    w.deck = pool[pos:]

    fpool = list(w.final_deck)
    fcnt = []
    for pl in w.players:
        if pl.idx == actor:
            fcnt.append((pl.idx, 0))
        else:
            fpool.extend(pl.final_cards)
            fcnt.append((pl.idx, len(pl.final_cards)))
    fpool.sort()
    rng.shuffle(fpool)
    fpos = 0
    for idx, nf in fcnt:
        if nf:
            w.players[idx].final_cards = fpool[fpos : fpos + nf]
            fpos += nf
    w.final_deck = fpool[fpos:]
    return w


def _observe_v18(encode_v18: Any, state: S.State, options: list[S.Option], *, privileged: bool) -> dict[str, np.ndarray]:
    for pl in state.players:
        pl.zoo._enc_map_cache = None
    obs = encode_v18.observe(
        state,
        options,
        lookahead=False,
        privileged=privileged,
        compact_maps=True,
        max_seats=2,
        compact_option_cells=True,
        omit_option_effects=True,
    )
    se_old = obs["set_extras"]
    se_new = np.zeros((se_old.shape[0], se_old.shape[1] + 5), dtype=np.float32)
    se_new[:, : se_old.shape[1]] = se_old

    md_old = obs["maps_dyn"]
    md_new = np.zeros((md_old.shape[0], md_old.shape[1], md_old.shape[2] + 2), dtype=np.uint8)
    md_new[:, :, : md_old.shape[2]] = md_old

    frame = state.stack[-1]
    me = state.players[frame.player]
    opp = state.players[1 - frame.player]
    slices = encode_v18.set_slices(2)
    cidx = encode_v18.CELL_INDEX
    for row_idx, (base, pl) in enumerate(zip((slices[1].start, slices[2].start), (me, opp))):
        bldg_by_id = {b.id: b for b in pl.zoo.buildings}
        bldg_cnt: dict[int, int] = {}
        bldg_ap: dict[int, int] = {}
        for cid, (bid, _spaces) in pl.housing.items():
            bldg_cnt[bid] = bldg_cnt.get(bid, 0) + 1
            ap = max(0, int(an_cards.player_card(pl, cid).get("appeal") or 0))
            bldg_ap[bid] = bldg_ap.get(bid, 0) + ap
        for i, cid in enumerate(pl.zoo_cards[:48]):
            at = base + i
            h_info = pl.housing.get(cid)
            if h_info is not None:
                b = bldg_by_id.get(h_info[0])
                if b is not None:
                    se_new[at, 4] = float(b.size) / 5.0
                    se_new[at, 6] = 1.0 if b.kind in _SPECIAL_HOUSING_KINDS else 0.0
                    se_new[at, 7] = float(pl.zoo.adjacent_terrain(b.cells, "rock")) / 3.0
                    se_new[at, 8] = float(pl.zoo.adjacent_terrain(b.cells, "water")) / 3.0
            elif cid in pl.aquarium_animals:
                se_new[at, 4] = 0.6
                se_new[at, 5] = 1.0
        for b in pl.zoo.buildings:
            if not b.cells:
                continue
            acnt = min(255, bldg_cnt.get(b.id, 0))
            aap = min(255, bldg_ap.get(b.id, 0) // 2)
            for cell in b.cells:
                ci = cidx[cell]
                md_new[row_idx, ci, 11] = acnt
                md_new[row_idx, ci, 12] = aap
    obs["set_extras"] = se_new
    obs["maps_dyn"] = md_new
    return obs


class _U1400MBotAdapter:
    """Direct policy-only v18 Rust-PPO adapter for 2p Marine Worlds Action Draft Map 0 (NO search)."""

    def __init__(self, checkpoint: str | Path, *, device: str = "cpu", use_ema: bool = True):
        self.ckpt = Path(checkpoint)
        if not self.ckpt.is_file():
            raise FileNotFoundError(f"缺少 ema_1400M 权重: {self.ckpt}")
        if torch.get_num_threads() > 8:
            torch.set_num_threads(8)
        encode_v18, model_ppo = _ensure_v18_modules()
        self._encode = encode_v18
        self._model_ppo = model_ppo
        self.device = torch.device(device)
        self.net, self.meta = model_ppo.load_ppo_checkpoint(self.ckpt, self.device, use_ema=use_ema)
        self.net.eval()

    def _to_tensors(self, obs: dict[str, np.ndarray], keys: tuple[str, ...]) -> tuple[dict[str, torch.Tensor], int]:
        batch = self._encode.collate([obs])
        counts = batch["counts"]
        batch["owner"] = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        pk = max(1, int((batch["sets"] > 0).sum(axis=1).max()))
        tb: dict[str, torch.Tensor] = {}
        for k in keys:
            if k not in batch:
                continue
            t = torch.from_numpy(np.ascontiguousarray(batch[k]))
            if k != "maps_dyn":
                t = t.to(torch.int64 if k in _INT_KEYS else torch.float32)
            tb[k] = t.to(self.device) if self.device.type != "cpu" else t
        return tb, pk

    def probabilities(self, state: S.State, options: list[S.Option], *, need_value: bool = True) -> tuple[np.ndarray, float]:
        if not options:
            return np.zeros(0, dtype=np.float32), 0.0
        actor = int(state.stack[-1].player)
        model_ppo = self._model_ppo
        obs_pol = _observe_v18(self._encode, state, options, privileged=False)
        tb_pol, pk = self._to_tensors(obs_pol, model_ppo.UNPACKED_POL_KEYS)

        with torch.inference_mode():
            cards, card_tok, inputs, actor_cells, p_opt_slots = self.net._encode_state(tb_pol, pack_len=pk)
            s = self.net.policy_trunk(inputs)
            logp, _, _ = self.net._score_options(
                tb_pol, cards, card_tok, s, actor_cells, p_opt_slots, return_entropy=False
            )
            probs = torch.softmax(logp.float(), dim=-1).cpu().numpy()

            val = 0.0
            if need_value:
                if getattr(self.net, "use_obs_value", False) and self.net.obs_value_trunk is not None:
                    o_state = self.net.obs_value_trunk(inputs)
                    vw, _ = self.net.value_from_logits(
                        self.net.obs_val_head(o_state), self.net.obs_mgn_head(o_state), batch=tb_pol
                    )
                    val = float(vw.reshape(-1)[0].item())
                elif getattr(self.net, "privileged", False):
                    det_st = _determinize_hidden_for_value(state, actor)
                    obs_val = _observe_v18(self._encode, det_st, options, privileged=True)
                    tb_val, pk_val = self._to_tensors(obs_val, model_ppo.UNPACKED_POL_KEYS + model_ppo.PRIV_KEYS)
                    cards_v, _, inputs_v, _, _ = self.net._encode_state(tb_val, pack_len=pk_val)
                    v_state = self.net._encode_value_state(tb_val, cards_v, inputs_v)
                    vw, _ = self.net.value_from_logits(self.net.val_head(v_state), self.net.mgn_head(v_state), batch=tb_val)
                    val = float(vw.reshape(-1)[0].item())
                else:
                    v_state = self.net._encode_value_state(tb_pol, cards, inputs)
                    vw, _ = self.net.value_from_logits(self.net.val_head(v_state), self.net.mgn_head(v_state), batch=tb_pol)
                    val = float(vw.reshape(-1)[0].item())
        return probs, val
