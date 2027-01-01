"""Persistent stdin/stdout JSON worker for the authoritative Python engine in staging 8787."""
from __future__ import annotations

import atexit
import base64
from collections import OrderedDict
import json
from functools import lru_cache
import math
import os
import pickle
import random
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ["ARKNOVA_FASTFORWARD"] = "0"

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_oracle_root() -> Path:
    env_p = os.environ.get("ARKNOVA_ORACLE_ROOT")
    if env_p:
        return Path(env_p).expanduser().resolve()
    bundled = REPO_ROOT / "oracle" / "python-marine-draft"
    if bundled.is_dir():
        return bundled
    return ROOT


RESEARCH_ROOT = _default_oracle_root()
for _p in (str(RESEARCH_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arknova import cards, draft, engine, maps, state as S, tables as T  # noqa: E402

RESEARCH_EXPERIMENTS_DIR = RESEARCH_ROOT / "experiments"
ROCM_ENV_SH = Path(os.environ.get("ARKNOVA_ROCM_ENV_SH", str(REPO_ROOT / "rocm-env.sh")))

# Arkos 2.2 (1.80B FastArkNovaV21FPNet, enc_v21, max_seats=2, V_obs v2)
# + MacroSearch v10 (v10-Light/Fast/Pro/Apex, SemanticSubStrat + C*_Uniform):
# scoped to 2-player Marine Worlds Action Draft across ALL 25 maps (symmetric & asymmetric, with/without promos).
# Backward-compatible with Arkos 2.0 (4.5B / 5.5B) checkpoints via ARKNOVA_ARKOS20_CKPT.
ARKOS_22_DIR = Path(os.environ.get("ARKNOVA_ARKOS22_DIR", str(REPO_ROOT / "models" / "arkos-2.2")))
ARKOS_20_DIR = Path(os.environ.get("ARKNOVA_ARKOS20_DIR", str(REPO_ROOT / "models" / "arkos-2.0")))
_DEFAULT_P2_CKPT = (
    ARKOS_22_DIR / "arkos_2.2_1.80b_vobs_v2.pt"
    if (ARKOS_22_DIR / "arkos_2.2_1.80b_vobs_v2.pt").is_file()
    or not (ARKOS_20_DIR / "arkos_2.0_4.5b_multihead.pt").is_file()
    else ARKOS_20_DIR / "arkos_2.0_4.5b_multihead.pt"
)
ARKOS_20_CHECKPOINT = Path(os.environ.get("ARKNOVA_ARKOS20_CKPT", str(_DEFAULT_P2_CKPT)))
ARKOS_20_WSL_CHECKPOINT = os.environ.get("ARKNOVA_ARKOS20_WSL_CKPT", str(ARKOS_20_CHECKPOINT))
ARKOS_20_SENTINEL_PATH = Path("__arkos20_45b_multihead__")
WSL_ARKOS20_SCRIPT = Path(__file__).resolve().parent / "py_arkos20_wsl_worker.py"
ARKOS_20_MAPS: frozenset[str] = frozenset({
    "map0", "plana",
    "plan1a", "plan2a", "plan3a", "plan4a", "plan5a", "plan6a", "plan7a", "plan8a",
    "plan1", "plan2", "plan3", "plan4", "plan5", "plan6", "plan7", "plan8",
    "plant1", "plan9", "plan10", "plan11", "plan12", "plan13", "plan14",
})

# Arkos 2.2 Universal 600M (FastArkNovaV21UFPNet, enc_v21u, max_seats=4, RT-62 zero-leak V_obs v2)
# + MacroSearch v10 (2P) / v10-MP (3P/4P 1-ply):
# covers 3P/4P all modes and 2P Base / Non-Draft / Peaceful across all 25 maps + promos.
ARKOS_22_UNIVERSAL_CHECKPOINT = Path(
    os.environ.get("ARKNOVA_U22_CKPT", str(ARKOS_22_DIR / "arkos_2.2_universal_600m_vobs_v2.pt"))
)
ARKOS_22_UNIVERSAL_WSL_CHECKPOINT = os.environ.get(
    "ARKNOVA_U22_WSL_CKPT",
    str(ARKOS_22_UNIVERSAL_CHECKPOINT),
)
ARKOS_22_UNIVERSAL_SENTINEL_PATH = Path("__arkos22_universal_600m__")
WSL_U22_SCRIPT = Path(__file__).resolve().parent / "py_u22_wsl_worker.py"

# Legacy Arkos 1.9 Universal 600M (retained as fallback when 2.2 Universal checkpoint is unavailable).
ARKOS_19_DIR = Path(os.environ.get("ARKNOVA_ARKOS19_DIR", str(REPO_ROOT / "models" / "arkos-1.9")))
ARKOS_19_UNIVERSAL_600M = Path(os.environ.get("ARKNOVA_ARKOS19_CKPT", str(ARKOS_19_DIR / "arkos_1.9_universal_600m.pt")))
WSL_U19_SCRIPT = Path(__file__).resolve().parent / "py_u19_wsl_worker.py"


def _default_rs_v20_roots() -> tuple[Path, Path]:
    repo = Path(
        os.environ.get("ARKNOVA_RS_V20_ROOT")
        or os.environ.get("ARKOS_RS_V20_REPO")
        or str(REPO_ROOT / "arknova-rs")
    ).expanduser().resolve()
    env_pkg = os.environ.get("ARKNOVA_RS_V20_PKG") or os.environ.get("ARKOS_RS_V20_PKG")
    if env_pkg:
        return repo, Path(env_pkg).expanduser().resolve()
    for sub in ("py_ext", "pylibs", "py_pkg"):
        if (repo / sub).is_dir():
            return repo, (repo / sub).resolve()
    return repo, (repo / "py_ext").resolve()


def _default_rs_u22_roots() -> tuple[Path, Path]:
    repo = Path(
        os.environ.get("ARKNOVA_RS_U22_ROOT")
        or os.environ.get("ARKOS_RS_U22_REPO")
        or str(REPO_ROOT / "arknova-rs-u22")
    ).expanduser().resolve()
    env_pkg = os.environ.get("ARKNOVA_RS_U22_PKG") or os.environ.get("ARKOS_RS_U22_PKG")
    if env_pkg:
        return repo, Path(env_pkg).expanduser().resolve()
    for sub in ("py_ext", "pylibs", "py_pkg"):
        if (repo / sub).is_dir():
            return repo, (repo / sub).resolve()
    return repo, (repo / "py_ext").resolve()


def _default_rs_v19_roots() -> tuple[Path, Path]:
    repo = Path(
        os.environ.get("ARKNOVA_RS_U19_V43_ROOT")
        or os.environ.get("ARKOS_RS_V19_REPO")
        or str(REPO_ROOT / "macro-search" / "v43-mp")
    ).expanduser().resolve()
    env_pkg = (
        os.environ.get("ARKNOVA_RS_U19_V43_PKG")
        or os.environ.get("ARKOS_RS_V19_PKG")
        or os.environ.get("ARKOS_RS_PKG")
    )
    if env_pkg:
        return repo, Path(env_pkg).expanduser().resolve()
    for sub in ("pylibs", "py_pkg"):
        if (repo / sub).is_dir():
            return repo, (repo / sub).resolve()
    return repo, (repo / "pylibs").resolve()


RS_V20_REPO_ROOT, RS_V20_PKG_ROOT = _default_rs_v20_roots()
RS_U22_REPO_ROOT, RS_U22_PKG_ROOT = _default_rs_u22_roots()
RS_V19_REPO_ROOT, RS_V19_PKG_ROOT = _default_rs_v19_roots()
RS_REPO_ROOT = RS_V20_REPO_ROOT
PPO_289M_CHECKPOINT = RESEARCH_EXPERIMENTS_DIR / "ema_289M.pt"
ARKOS_16_UNIVERSAL_289M = PPO_289M_CHECKPOINT
ARKOS_18_DIR = Path(os.environ.get("ARKNOVA_ARKOS18_DIR", str(REPO_ROOT / "models" / "arkos-1.8")))
ARKOS_18_OMNI_3B = ARKOS_18_DIR / "arkos_1.8_omni_3b.pt"
ARKOS_18_MAP0_3B = ARKOS_18_DIR / "arkos_1.8_map0_3b.pt"
ARKOS_18_MAP0_PRO_1B = ARKOS_18_DIR / "arkos_1.8_map0_pro_1b.pt"
ARKOS_18_MAPS: dict[str, tuple[str, str]] = {
    "map0": ("map0", "Map0"), "plana": ("mapa", "MapA"),
    "plan1a": ("map1a", "Map1A"), "plan2a": ("map2a", "Map2A"),
    "plan3a": ("map3a", "Map3A"), "plan4a": ("map4a", "Map4A"),
    "plan5a": ("map5a", "Map5A"), "plan6a": ("map6a", "Map6A"),
    "plan7a": ("map7a", "Map7A"), "plan8a": ("map8a", "Map8A"),
}
PPO_3000M_CHECKPOINT = ARKOS_18_MAP0_3B if ARKOS_18_MAP0_3B.is_file() else ARKOS_18_OMNI_3B
PPO_2000M_CHECKPOINT = PPO_3000M_CHECKPOINT
PPO_1400M_CHECKPOINT = PPO_3000M_CHECKPOINT
WSL_GEN4TITAN_SCRIPT = WSL_ARKOS20_SCRIPT
PPO_286M_CHECKPOINT = RESEARCH_EXPERIMENTS_DIR / "ema_286M.pt"
ARKOS_17_MAP0_286M = PPO_286M_CHECKPOINT
WSL_U286M_SCRIPT = WSL_U19_SCRIPT
WSL_PY_BIN = os.environ.get("ARKNOVA_WSL_PY_BIN", sys.executable)
U286M_IDLE_TIMEOUT_SECONDS = 150.0

PPO_CHECKPOINTS = {
    2: ARKOS_22_UNIVERSAL_SENTINEL_PATH,
    3: ARKOS_22_UNIVERSAL_SENTINEL_PATH,
    4: ARKOS_22_UNIVERSAL_SENTINEL_PATH,
}

GO_TO_PY_TILE = {
    "money_10": "money10",
    "x_tokens_3": "xtoken3",
    "reputation_2": "reputation2",
    "university_1": "university",
    "partner_zoo_1": "partner_zoo",
    "standard_enclosure_3": "enclosure3",
    "draw_cards_3": "cards3",
    "multiplier_1": "multiplier",
    "marketing": "sponsor",
    "ignore_animal_requirements_3": "ignore_animal_requirements_3",
    "base_project_requirement_icon_1": "base_project_requirement_icon_1",
    "extra_shift_1": "extra_shift_1",
    "posturing_3": "posturing_3",
    "adaptation_3": "adaptation_3",
    "snap_and_hand_limit_1": "snap_and_hand_limit_1",
}
PY_TO_GO_TILE = {v: k for k, v in GO_TO_PY_TILE.items()}

GO_TO_PY_UNIVERSITY = {
    "reputation": "science_rep",
    "science": "science2",
    "hand": "hand",
}
PY_TO_GO_UNIVERSITY = {v: k for k, v in GO_TO_PY_UNIVERSITY.items()}

BRIDGE_SUPPORTED_FRAMES = ("action_draft", "setup_keep", "discard_hand", "discard_final")

_ROOMS: dict[str, dict[str, Any]] = {}
_PPO_BOTS: OrderedDict[Path, Any] = OrderedDict()
_PPO_CACHE_MAX = 16


DEFAULT_CUBE_BONUSES = [
    "snap",
    "free_standard_2",
    "income_money_5",
    "income_conservation_1",
    "worker_1",
    "money_12",
    "x_3",
]

_PROJECT_CUBE_LABELS_ZH: dict[str, str] = {
    "snap": "精选 1 张展示区卡牌",
    "free_standard_2": "免费建造 2 格标准饲养区",
    "income_money_5": "收入 +5 钱币（以后每次休息再领）",
    "income_conservation_1": "收入 +1 保护点数（以后每次休息再领）",
    "worker_1": "解锁 1 名协会事务员",
    "money_12": "立即获得 12 钱币",
    "x_3": "立即获得 3 个 X 标记",
    "adaptation_3": "适应 3（弃牌换新牌）",
    "animal_magnet": "动物吸引（拿取展示区全部动物牌）",
    "conservation_1": "立即获得 1 保护点数",
    "determination_1": "立即执行 1 次果断额外行动",
    "free_special_enclosure": "免费建造 1 座爬行馆或鸟禽馆",
    "income_clever_2": "机灵 2（以后每次休息再领）",
    "income_free_person_sponsor": "免费打出 1 张人物赞助商（以后每次休息再领）",
    "income_marketing": "营销打赞助商（以后每次休息再领）",
    "income_pouch_2": "育儿袋 2（以后每次休息再领）",
    "income_sawing_1": "削减空饲养区（以后每次休息再领）",
    "income_take_card_and_unlock_discard_boost": "声望范围取牌并永久解锁弃牌增强（以后每次休息再领）",
    "partner_zoo_1": "立即领取 1 个合作动物园",
    "remove_continent_marker": "移除 1 个合格洲区标记并领奖",
    "reputation_2": "立即获得 2 声望",
    "reputation_3": "立即获得 3 声望",
    "university_1": "立即领取 1 所大学",
    "upgrade_action_1": "立即升级 1 张行动卡",
}


def _project_cube_label_zh(cid_cube: str) -> str:
    base = str(cid_cube).split("#", 1)[0]
    return _PROJECT_CUBE_LABELS_ZH.get(base, str(cid_cube))


@lru_cache(maxsize=1)
def _project_cube_bonuses_by_map() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for cand in (
        ROOT.parent / "go-backend" / "internal" / "game" / "data" / "maps.json",
        ROOT.parents[2] / "internal" / "game" / "data" / "maps.json",
        ROOT.parent / "data" / "maps.json",
    ):
        if cand.is_file():
            try:
                rows = json.loads(cand.read_text(encoding="utf-8"))
                for row in rows:
                    mid = str(row.get("id") or "")
                    cbs = [str(b.get("id") or "") for b in (row.get("projectCubeBonuses") or []) if isinstance(b, dict)]
                    if mid and cbs:
                        out[mid] = cbs
                break
            except Exception:
                pass
    return out


def _project_cube_id(st: S.State, seat: int, token_idx: int) -> str:
    go_map = py_to_go_map(st.map_name_for(seat))
    bonuses = _project_cube_bonuses_by_map().get(go_map) or DEFAULT_CUBE_BONUSES
    if 0 <= token_idx < len(bonuses) and bonuses[token_idx]:
        return bonuses[token_idx]
    if 0 <= token_idx < len(DEFAULT_CUBE_BONUSES):
        return DEFAULT_CUBE_BONUSES[token_idx]
    return f"cube_{token_idx}"


def _describe_base_token_effects(idx_opt: int, effs: Any) -> dict[str, Any]:
    if not effs:
        return {"id": str(idx_opt), "source": "map", "op": "map_income", "amount": 0}
    first = effs[0]
    if isinstance(first, tuple) and len(first) >= 2:
        k, amt = str(first[0]), int(first[1])
        if k == "money":
            return {"id": str(idx_opt), "source": "map", "op": "gain", "resource": "money", "amount": amt}
        if k == "conservation":
            return {"id": str(idx_opt), "source": "map", "op": "gain", "resource": "conservation", "amount": amt}
        if k == "reputation":
            return {"id": str(idx_opt), "source": "map", "op": "gain", "resource": "reputation", "amount": amt}
        if k == "xtoken":
            return {"id": str(idx_opt), "source": "map", "op": "gain", "resource": "x", "amount": amt}
        if k == "card":
            return {"id": str(idx_opt), "source": "map", "op": "take_in_range", "amount": 0}
        if k == "enclosure":
            return {"id": str(idx_opt), "source": "map", "op": f"免费 {amt} 格标准饲养区", "amount": 0}
        if k == "clever":
            return {"id": str(idx_opt), "source": "map", "op": "clever", "amount": amt}
        if k == "sponsor_for_money":
            return {"id": str(idx_opt), "source": "map", "op": "marketing", "amount": 0}
        if k == "special_enclosure":
            return {"id": str(idx_opt), "source": "map", "op": "免费特殊饲养区", "amount": 0}
        if k == "upgrade":
            return {"id": str(idx_opt), "source": "map", "op": "upgrade_action", "amount": 0}
        if k == "partner_zoo":
            return {"id": str(idx_opt), "source": "map", "op": "取得合作动物园", "amount": 0}
        if k == "university":
            return {"id": str(idx_opt), "source": "map", "op": "取得大学", "amount": 0}
        if k == "universe_or_partner":
            return {"id": str(idx_opt), "source": "map", "op": "获得奖励", "amount": 0}
        if k == "worker":
            return {"id": str(idx_opt), "source": "map", "op": "gain", "sponsor": {"op": "hire_association_worker"}, "amount": amt}
        return {"id": str(idx_opt), "source": "map", "op": k, "amount": amt}
    return {"id": str(idx_opt), "source": "map", "op": "map_income", "amount": 0}


def py_to_go_map(name: str) -> str:
    if name == "map0":
        return "0"
    if name.startswith("plan"):
        rest = name[4:]
        if rest == "a":
            return "A"
        if rest == "t1":
            return "T1"
        return rest.lower()
    return name


def go_to_py_map(name: str) -> str:
    raw = str(name or "0").strip()
    low = raw.lower()
    if low in ("0", "map0"):
        return "map0"
    if low.startswith("plan"):
        return low
    if low == "a":
        return "plana"
    if low == "t1":
        return "plant1"
    return f"plan{low}"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, set):
        return sorted(_json_safe(x) for x in obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return obj


def _hex_footprint(cells: Any) -> tuple[tuple[int, int], ...]:
    out = []
    for c in cells or ():
        if isinstance(c, dict):
            out.append((int(c["q"]), int(c["r"])))
        else:
            out.append((int(c[0]), int(c[1])))
    return tuple(sorted(out))


def _norm_go_building_kind(kind: str, name: str | None = None) -> str:
    if kind == "aviary":
        return "large_bird_aviary"
    if kind == "sponsor:279" or (kind == "unique" and name == "279") or kind == "tunnel":
        return "tunnel"
    if kind == "unique" and name:
        return f"sponsor:{name}"
    return kind


def _norm_cmd_building_kind(kind: str) -> str:
    if kind == "large_bird_aviary":
        return "aviary"
    if kind == "tunnel":
        return "sponsor:279"
    return kind


def _effective_seed(seed: int) -> int:
    return 20261007 if int(seed or 0) == 0 else int(seed)


def _resolve_seat_maps(n_players: int, effective_seed: int, options: dict[str, Any]) -> tuple[str, ...]:
    map_mode = str(options.get("mapMode") or "chosen")
    board_catalog = maps.marine_boards()
    if map_mode == "random":
        pool = [go_to_py_map(m) for m in (options.get("mapPool") or ["0", "A"])]
        rng = random.Random(effective_seed + 7919)
        allow_dup = bool(options.get("allowDuplicateMaps"))
        chosen = []
        avail = list(pool)
        for _ in range(n_players):
            if allow_dup:
                chosen.append(rng.choice(pool))
            else:
                pick = rng.randrange(len(avail))
                chosen.append(avail.pop(pick))
    else:
        raw_maps = list(options.get("maps") or ["0"] * n_players)
        if len(raw_maps) != n_players:
            raise ValueError(f"地图数量 {len(raw_maps)} 与席位数 {n_players} 不符")
        chosen = [go_to_py_map(m) for m in raw_maps]
    unknown = sorted(set(chosen) - set(board_catalog.keys()))
    if unknown:
        raise ValueError(f"Python 引擎暂不支持地图: {', '.join(unknown)}")
    return tuple(chosen)


def _new_python_state(seed: int, names: list[str], options: dict[str, Any], *, merge_effect_choices=False) -> S.State:
    n_players = len(names)
    eff_seed = _effective_seed(seed)
    ruleset = str(options.get("ruleset") or "base")
    action_cards = str(options.get("actionCards") or "base")
    peaceful = bool(options.get("peaceful"))
    if ruleset not in ("base", "marine"):
        raise ValueError(f"未知规则集 {ruleset}")
    if ruleset == "base" and action_cards == "draft":
        raise ValueError("行动卡轮抽仅适用于海洋世界")
    if ruleset == "marine" and n_players < 2:
        raise ValueError("Python 海洋世界需要 2-4 人")
    seat_maps = _resolve_seat_maps(n_players, eff_seed, options)
    marine_preview = ruleset == "marine"
    marine_draft = ruleset == "marine" and action_cards == "draft"
    state = engine.new_game(
        n_players=n_players,
        seed=eff_seed,
        map_name=seat_maps[0],
        seat_maps=seat_maps,
        marine_preview=marine_preview,
        marine_draft=marine_draft,
        peaceful=peaceful,
        merge_effect_choices=merge_effect_choices,
        promo_packs=options.get("promoPacks") or (),
    )
    state.log = (["000 · 海洋行动卡轮抽：每人留1张后向左传牌；最终保留两种不同类别。"]
                 if marine_draft else [])
    return state


def _project_dict(st: S.State, pid: str, row: str) -> dict[str, Any]:
    card = cards.all_cards().get(pid) or cards.opening_card(st, pid)
    slots = card.get("slots") or []
    thresholds = [int(sl.get("required") or 0) for sl in slots]
    rewards = [
        sum(int(rw.get("amount") or 0) for rw in (sl.get("rewards") or []) if rw.get("reward") == "conservation")
        for sl in slots
    ]
    occ_map = st.project_tokens.get(pid, {})
    occupied = []
    for sl in slots:
        pos = int(sl["position"])
        val = occ_map.get(pos)
        if val == "blocked":
            occupied.append(-2)
        elif isinstance(val, int):
            occupied.append(val)
        else:
            occupied.append(-1)
    return {
        "row": row,
        "id": pid,
        "name": str(card.get("name") or pid),
        "tag": str(card.get("icon") or ""),
        "thresholds": thresholds,
        "rewards": rewards,
        "occupied": occupied,
    }


_GO_RES_MAP = {
    "xtoken": "x",
    "x_tokens": "x",
    "x": "x",
    "appeal": "appeal",
    "money": "money",
    "reputation": "reputation",
    "conservation": "conservation",
    "conservation_points": "conservation",
}


def _describe_marine_item(st: S.State, idx_opt: int, item: dict[str, Any]) -> dict[str, Any]:
    op = str(item.get("op") or "")
    source = str(item.get("card") or item.get("source") or "")
    if op == "gain":
        kind_s = str(item.get("kind") or "")
        if kind_s == "upgrade":
            return {
                "id": str(idx_opt),
                "source": source or "map",
                "op": "upgrade_action",
                "amount": 0,
            }
        return {
            "id": str(idx_opt),
            "source": source,
            "op": "gain",
            "resource": _GO_RES_MAP.get(kind_s, kind_s),
            "amount": int(item.get("amount") or 0),
        }
    if op == "animal_effect":
        eff = item.get("effect") or {}
        et = str(eff.get("type") or "")
        val = eff.get("value")
        animal_op = {
            "inventive_bear": "inventive",
            "inventive_primary": "inventive",
            "petting_zoo_animal": "萌宠园 · 按萌宠图标 +3 魅力",
            "venom": "毒液",
            "hypnosis": "催眠",
            "flock_animal": "群集动物",
        }.get(et, et)
        return {
            "id": str(idx_opt),
            "source": source,
            "op": animal_op,
            "amount": int(val) if isinstance(val, int) else 0,
        }
    if op in ("sponsor_immediate", "icon_trigger", "break_income"):
        cdef = cards.opening_card(st, source) if source else {}
        seffs = cdef.get("sponsor_effects") or []
        chosen = None
        for se in seffs:
            trig = se.get("trigger")
            if op == "icon_trigger" and isinstance(trig, dict) and trig.get("event") == "icons_added":
                chosen = se
                break
            if op == "break_income" and trig == "break_income":
                chosen = se
                break
            if op == "sponsor_immediate" and trig == "on_play" and se.get("op") != "place_unique_building":
                chosen = se
                break
        if chosen is not None:
            sp_obj: dict[str, Any] = {"op": str(chosen.get("op") or "")}
            if "resource" in chosen:
                sp_obj["resource"] = _GO_RES_MAP.get(str(chosen["resource"]), str(chosen["resource"]))
            if "count" in chosen:
                sp_obj["count"] = chosen["count"]
            return {
                "id": str(idx_opt),
                "source": source,
                "op": str(chosen.get("op") or op),
                "sponsor": sp_obj,
                "amount": int(chosen["count"]) if isinstance(chosen.get("count"), int) else 0,
            }
        if op == "break_income" and source == "281":
            p_idx = int(item.get("player", 0))
            amt_281 = int(st.players[p_idx].appeal // 10) if 0 <= p_idx < len(st.players) else 0
            return {
                "id": str(idx_opt),
                "source": source,
                "op": "gain",
                "sponsor": {"op": "gain", "resource": "money", "count": amt_281},
                "amount": amt_281,
            }
        if cdef.get("type") == "sponsor":
            fallback_sp = {"op": "gain", "resource": "money", "count": {}} if op == "break_income" else {"op": "sponsor"}
            return {"id": str(idx_opt), "source": source, "op": "gain", "sponsor": fallback_sp, "amount": 0}
    if op == "map_reward":
        eff = item.get("effect") or {}
        et = str(eff.get("op") or eff.get("type") or "")
        cnt_raw = eff.get("count") if "count" in eff else eff.get("amount", 1)
        cnt = int(cnt_raw) if isinstance(cnt_raw, int) else 0
        if et == "gain":
            res_s = str(eff.get("resource") or "")
            return {
                "id": str(idx_opt),
                "source": source or "map",
                "op": "gain",
                "resource": _GO_RES_MAP.get(res_s, res_s),
                "amount": cnt or 1,
            }
        if et == "hire_worker":
            return {"id": str(idx_opt), "source": source or "map", "op": "gain", "sponsor": {"op": "hire_association_worker"}, "amount": cnt}
        if et == "optional_play_sponsor" and isinstance(eff.get("filter"), dict) and eff["filter"].get("personSponsor"):
            return {"id": str(idx_opt), "source": source or "map", "op": "gain", "sponsor": {"op": "find_person_sponsor"}, "amount": 0}
        if et in ("optional_build", "optional_choose_and_build"):
            def_id = str(eff.get("definitionId") or "")
            choices = list(eff.get("choices") or ())
            if def_id in ("kiosk", "pavilion") or (choices and set(choices) <= {"kiosk", "pavilion"}):
                return {"id": str(idx_opt), "source": source or "map", "op": "free_build_choice", "amount": 0}
            return {"id": str(idx_opt), "source": source or "map", "op": "gain", "sponsor": {"op": "optional_build"}, "amount": 0}
        map_op = {
            "upgrade_action_card": "upgrade_action",
            "upgrade": "upgrade_action",
            "take_card": "take_in_range",
            "gain_partner_zoo": "取得合作动物园",
            "gain_university": "取得大学",
            "place_multiplier_token": "place_multiplier",
            "multiplier": "place_multiplier",
            "optional_play_sponsor_for_money": "marketing",
            "optional_play_sponsor": "marketing",
            "optional_move_action_card": "clever",
            "clever": "clever",
            "snap": "精选展示区卡牌",
            "store_hand_card": "store_card",
            "return_association_worker": "return_worker",
            "optional_digging": "rescue_digging",
            "remove_continent_area_marker": "continent_marker",
            "shark_attack": "shark_attack",
            "map_wave": "map_wave",
            "adaptation": "adapt",
            "hunter": "hunter",
            "optional_remove_empty_standard_enclosure": "sawing",
            "take_display_cards": "animal_magnet",
            "optional_pouch_hand_cards": "pouch",
            "optional_extra_action": "determination",
            "shuffle_discard_pile_face_down_and_draw": "scavenging",
            "mark_display_animal": "mark",
            "choose_unmarked_display_animal": "mark",
            "unlock_map_ability": "unlock_discard_boost",
            "worker": "hire_association_worker",
            "kiosk": "free_build_choice",
            "pavilion": "free_build_choice",
        }.get(et, et or "地图覆盖奖励")
        show_amt = cnt if et in ("adaptation", "hunter", "shark_attack", "snapping_1", "snapping_2") and cnt > 0 else 0
        return {"id": str(idx_opt), "source": source or "map", "op": map_op, "amount": show_amt}
    op_map = {
        "reveal_sponsor": ("gain", {"op": "find_person_sponsor"}),
        "okapi_stable": ("gain", {"op": "optional_spend_token_and_play_sponsor"}),
    }
    if op in op_map:
        g_op, sp = op_map[op]
        return {"id": str(idx_opt), "source": source, "op": g_op, "sponsor": sp, "amount": 0}
    fallback_op = {
        "archaeologist": "archeologist",
        "clever": "clever",
        "continent_arrival": "continent_marker",
        "university_search": "university_search",
    }.get(op, op)
    return {"id": str(idx_opt), "source": source, "op": fallback_op, "amount": 0}


_EXTRA_OPT_VERBS = frozenset(("use_track_tile", "harbor", "return_stored"))


def _fallback_effect_op_label(st: S.State, top: S.Frame, opt: S.Option) -> str:
    try:
        zh = _hint_option_label(st, top, opt)
        if zh:
            return zh
    except Exception:
        pass
    return opt.label or " ".join(str(x) for x in opt.key)


def _describe_effect_order_buttons(st: S.State, fkind: str, top: S.Frame, opts: list[S.Option]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Exclude auxiliary turn-level options (held bonus tiles like extra_shift_1/marketing,
    # commercial harbor, cave storage) which already have dedicated Chinese UI controls;
    # keep each core option's true index in `opts` so clicking choice=id executes `opts[idx]`.
    core_indexed = [
        (idx_opt, opt)
        for idx_opt, opt in enumerate(opts)
        if not (opt.key and opt.key[0] in _EXTRA_OPT_VERBS)
    ]
    target_opts = core_indexed if core_indexed else list(enumerate(opts))

    if fkind == "marine_reef_order":
        if "items" in top.data:
            items = top.data["items"]
            if len(target_opts) == 1 and target_opts[0][1].key == ("done",):
                idx_opt, opt = target_opts[0]
                srcs = {str(it.get("card") or it.get("source") or "") for it in items} - {""}
                src = next(iter(srcs)) if len(srcs) == 1 else str(top.data.get("source") or "map")
                out.append({
                    "id": str(idx_opt),
                    "source": src,
                    "op": opt.label or "结算全部效果",
                    "amount": 0,
                })
                return out
            matched = True
            for idx_opt, opt in target_opts:
                if opt.key and opt.key[0] == "reef" and isinstance(opt.key[-1], int) and 0 <= opt.key[-1] < len(items):
                    out.append(_describe_marine_item(st, idx_opt, items[opt.key[-1]]))
                else:
                    matched = False
                    break
            if matched and out:
                return out
            out.clear()
        if "reef" in top.data:
            reef_list = top.data["reef"]
            if len(target_opts) == 1 and target_opts[0][1].key == ("done",):
                idx_opt, opt = target_opts[0]
                srcs = {str(cid) for cid, _ in reef_list if cid}
                src = next(iter(srcs)) if len(srcs) == 1 else str(top.data.get("source") or "reef")
                out.append({
                    "id": str(idx_opt),
                    "source": src,
                    "op": opt.label or "结算全部珊瑚效果",
                    "amount": 0,
                })
                return out
            matched = True
            for idx_opt, opt in target_opts:
                if opt.key and opt.key[0] == "reef" and isinstance(opt.key[-1], int) and 0 <= opt.key[-1] < len(reef_list):
                    cid, eff = reef_list[opt.key[-1]]
                    val = eff.get("value")
                    out.append({
                        "id": str(idx_opt),
                        "source": str(cid),
                        "op": str(eff.get("type") or ""),
                        "amount": int(val) if isinstance(val, int) else 0,
                    })
                else:
                    matched = False
                    break
            if matched and out:
                return out
            out.clear()
    elif fkind == "marine_project_reward_order":
        src = str(top.data.get("source") or "")
        program = top.data.get("program") or []
        for idx_opt, opt in target_opts:
            if opt.key == ("done",):
                out.append({"id": str(idx_opt), "source": src, "op": opt.label or "领取项目奖励", "amount": 0})
            elif opt.key == ("project",):
                out.append({"id": str(idx_opt), "source": src, "op": "group", "amount": 0})
            elif opt.key == ("cube",):
                out.append({"id": str(idx_opt), "source": src, "op": "project_cube", "amount": 0})
            elif opt.key[0] == "project" and len(opt.key) > 1 and 0 <= int(opt.key[1]) < len(program):
                eff = program[int(opt.key[1])]
                et = str(eff.get("type") or "")
                if et == "gain":
                    res_s = str(eff.get("resource") or "")
                    amt = eff.get("amount")
                    out.append({"id": str(idx_opt), "source": src, "op": "gain", "resource": _GO_RES_MAP.get(res_s, res_s), "amount": int(amt) if isinstance(amt, int) else 0})
                elif et == "reveal_until_icon":
                    out.append({"id": str(idx_opt), "source": src, "op": "project_search", "tag": str(eff.get("tag") or ""), "amount": 0})
                elif et == "trigger_reef_dwellers":
                    out.append({"id": str(idx_opt), "source": src, "op": "触发珊瑚能力", "amount": 0})
                else:
                    out.append({"id": str(idx_opt), "source": src, "op": et, "amount": 0})
            else:
                out.append({"id": str(idx_opt), "source": src, "op": _fallback_effect_op_label(st, top, opt), "amount": 0})
        return out
    elif fkind == "token":
        token_op_map = {
            "appeal": "appeal_income",
            "kiosk": "kiosk_income",
            "map": "map_income",
            "region": "region_income",
        }
        for idx_opt, opt in target_opts:
            if opt.key[0] == "token" and len(opt.key) >= 3:
                tkind, tkey = str(opt.key[1]), str(opt.key[2])
                if tkind in token_op_map:
                    out.append({"id": str(idx_opt), "source": "map", "op": token_op_map[tkind], "amount": 0})
                elif tkind == "sponsor":
                    out.append(_describe_marine_item(st, idx_opt, {"op": "break_income", "source": tkey, "card": tkey, "player": int(top.player)}))
                elif tkind in ("token", "token_once"):
                    tok_idx = int(tkey) if tkey.lstrip("-").isdigit() else -1
                    board = st.map_for(int(top.player))
                    tok_rows = board.get("tokens") or ()
                    if 0 <= tok_idx < len(tok_rows):
                        tok_entry = tok_rows[tok_idx]
                        if "placement" in board:
                            eff_list = tok_entry[1] if len(tok_entry) >= 2 else ()
                            if eff_list:
                                first_eff = eff_list[0]
                                if isinstance(first_eff, dict):
                                    if tkind == "token_once" or len(eff_list) > 1:
                                        item_desc = _describe_marine_item(st, idx_opt, {"op": "map_reward", "source": "map", "effect": first_eff})
                                        if len(eff_list) > 1 and str(first_eff.get("op") or "") == "gain":
                                            item_desc = {
                                                "id": str(idx_opt),
                                                "source": "map",
                                                "op": "牌库抽1张并永久解锁弃牌增强" if str(eff_list[1].get("op") or "") == "unlock_map_ability" else str(item_desc.get("op") or "map_income"),
                                                "amount": 0,
                                            }
                                        out.append(item_desc)
                                    else:
                                        out.append(_describe_marine_item(st, idx_opt, {"op": "map_reward", "source": "map", "effect": first_eff}))
                                else:
                                    out.append(_describe_base_token_effects(idx_opt, eff_list))
                            else:
                                out.append({"id": str(idx_opt), "source": "map", "op": "map_income", "amount": 0})
                        else:
                            eff_list = tok_entry[0] if len(tok_entry) >= 1 else ()
                            out.append(_describe_base_token_effects(idx_opt, eff_list))
                    else:
                        out.append({"id": str(idx_opt), "source": "map", "op": "map_income", "amount": 0})
                else:
                    out.append({"id": str(idx_opt), "source": "map", "op": tkind or "map_income", "amount": 0})
            else:
                out.append({"id": str(idx_opt), "source": "map", "op": _fallback_effect_op_label(st, top, opt), "amount": 0})
        return out
    for idx_opt, opt in target_opts:
        out.append({
            "id": str(idx_opt),
            "source": str(top.data.get("source") or fkind),
            "op": _fallback_effect_op_label(st, top, opt),
            "amount": 0,
        })
    return out


SIMULTANEOUS_STACK_KINDS = frozenset(("setup_keep", "discard_hand", "discard_final"))


def _simultaneous_frames(st: S.State) -> list[S.Frame]:
    """Return the contiguous block of simultaneous per-seat frames at the top of `st.stack`."""
    if st.over or not st.stack:
        return []
    top_kind = st.stack[-1].kind
    if top_kind == "action_draft" and st.action_draft is not None:
        target_kind = "action_draft"
    elif top_kind in SIMULTANEOUS_STACK_KINDS:
        target_kind = top_kind
    else:
        return []
    seen_players: set[int] = set()
    frames: list[S.Frame] = []
    for frame in reversed(st.stack):
        if frame.kind != target_kind or frame.player in seen_players:
            break
        seen_players.add(frame.player)
        frames.append(frame)
    return frames


def _simultaneous_frame_for_seat(st: S.State, seat: int) -> S.Frame | None:
    return next((f for f in _simultaneous_frames(st) if f.player == seat), None)


def _bring_frame_to_top(st: S.State, frame: S.Frame) -> S.Frame:
    if st.stack and st.stack[-1] is frame:
        return frame
    S.pop(st, frame)
    st.stack.append(frame)
    st.cached_options = None
    st._cached_legal = None
    return frame


def _clone_for_seat(st: S.State, seat: int) -> tuple[S.State, S.Frame | None]:
    """Return `(state, frame)` where `seat` is at top of stack if `seat` can act now."""
    if st.over or not st.stack:
        return st, None
    if st.action_draft is not None and st.stack[-1].kind == "action_draft":
        if st.action_draft["submitted"][seat]:
            return st, None
        if st.stack[-1].player == seat:
            return st, st.stack[-1]
        eval_st = S.clone(st)
        sim = _simultaneous_frame_for_seat(eval_st, seat)
        if sim is not None:
            return eval_st, _bring_frame_to_top(eval_st, sim)
        eval_st.stack[-1] = S.Frame("action_draft", seat, dict(eval_st.stack[-1].data))
        eval_st.cached_options = None
        eval_st._cached_legal = None
        return eval_st, eval_st.stack[-1]
    if engine.to_move(st) == seat:
        return st, st.stack[-1]
    if _simultaneous_frame_for_seat(st, seat) is not None:
        eval_st = S.clone(st)
        sim = _simultaneous_frame_for_seat(eval_st, seat)
        if sim is not None:
            return eval_st, _bring_frame_to_top(eval_st, sim)
    return st, None


def _pending_and_resolution(st: S.State) -> tuple[str, int, list[dict[str, Any]], dict[str, Any] | None]:
    if st.over or not st.stack:
        phase = "ended" if st.over else "playing"
        return phase, st.current, [], None

    top = st.stack[-1]
    actor = int(top.player)
    fkind = top.kind
    phase = "playing"
    pending: list[dict[str, Any]] = []
    resolution: dict[str, Any] | None = None

    if fkind == "action_draft" and st.action_draft is not None:
        phase = "actionDraft"
        rnd = int(st.action_draft["round"])
        kind, count, reason = (
            ("actionDraftFinal", 2, "保留两种不同类别的行动卡；补抽的新卡必须保留") if rnd == 3
            else ("actionDraftPick", 1, "保留1张海洋行动卡；其他玩家提交后向左传剩余牌")
        )
        pending = [{"player": seat, "kind": kind, "count": count, "reason": reason}
                   for seat, submitted in enumerate(st.action_draft["submitted"]) if not submitted]
        return phase, st.current, pending, None

    if fkind == "setup_keep":
        phase = "setup"
        sim = sorted(_simultaneous_frames(st), key=lambda f: f.player) or [top]
        for frame in sim:
            p_idx = int(frame.player)
            want = max(0, len(st.players[p_idx].hand) - 4)
            pending.append({"player": p_idx, "kind": "keep", "count": want,
                            "reason": f"开局从手牌保留 {want} 张"})
        return phase, int(pending[0]["player"]), pending, None

    if fkind == "discard_hand":
        sim = sorted(_simultaneous_frames(st), key=lambda f: f.player) or [top]
        for frame in sim:
            p_idx = int(frame.player)
            if "limit" in frame.data:
                cnt = max(0, len(st.players[p_idx].hand) - int(frame.data["limit"]))
            else:
                cnt = int(frame.data.get("count", frame.data.get("left", 1)))
            pending.append({"player": p_idx, "kind": "discard", "count": cnt, "reason": f"请选择弃掉 {cnt} 张手牌"})
    elif fkind == "discard_final":
        sim = sorted(_simultaneous_frames(st), key=lambda f: f.player) or [top]
        pending = [
            {"player": int(frame.player), "kind": "objective", "count": 1, "reason": "请选择弃掉 1 张终局计分卡"}
            for frame in sim
        ]
    elif fkind == "upgrade":
        pending = [{"player": actor, "kind": "upgrade", "count": 1, "reason": "选择一张行动卡升级为 II 面"}]
    elif fkind == "upgrade_or_worker":
        pending = [{"player": actor, "kind": "milestone", "count": 1, "reason": "选择升级行动卡或解锁协会事务员"}]
    elif fkind == "conservation_tile":
        sp = str(top.data.get("space", 5))
        if sp == "15":
            pending = [{"player": actor, "kind": "reputationBonus", "count": 15, "reason": "选择声望奖励板块或 1 魅力"}]
        else:
            cnt = 5 if sp == "5" else 8
            pending = [{"player": actor, "kind": "conservationBonus", "count": cnt, "reason": "选择保护点数奖励板块或 5 钱币"}]
    elif fkind == "act_build":
        p = st.players[actor]
        upgraded = bool(top.data.get("upgraded", "build" in p.upgraded))
        variant = int(top.data.get("variant", p.action_variants.get("build", 0)))
        budget = max(0, int(top.data.get("budget", 0)))
        strength = max(1, int(top.data.get("strength", budget or 1)))
        built_items = list(top.data.get("built", ()))
        tasks = [f"{_norm_go_building_kind(k)}:{sz}" for k, sz in built_items]
        extra_done = bool(top.data.get("extra_done", False))
        opts = engine.legal_options(st)
        only_engineer = (
            bool(top.data.get("normal_done"))
            and (extra_done or variant not in (1, 2))
            and any(o.key[0] == "engineer" for o in opts)
        )
        if only_engineer:
            eng_targets = []
            seen_t = set()
            for o in opts:
                if o.key[0] == "engineer":
                    tk = f"{_norm_go_building_kind(o.key[1])}:{o.key[2]}"
                    if tk not in seen_t:
                        seen_t.add(tk)
                        eng_targets.append(tk)
            pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "工程师：可付费复制本次建造过的建筑"}]
            resolution = {
                "player": actor,
                "action": "build",
                "power": strength,
                "upgraded": upgraded,
                "variant": variant,
                "remaining": budget,
                "played": len(built_items),
                "tasks": tasks,
                "extraBuildingDone": extra_done,
                "terrainCovered": int(top.data.get("terrain", 0)),
                "phase": "after",
                "groups": [],
                "after": [],
                "input": {"kind": "engineerCopy", "source": "engineer", "cards": eng_targets, "count": 1},
            }
        else:
            pending = [{"player": actor, "kind": "buildNext", "count": 1, "reason": "选择要建造的建筑或结束建造"}]
            resolution = {
                "player": actor,
                "action": "build",
                "power": strength,
                "upgraded": upgraded,
                "variant": variant,
                "remaining": budget,
                "played": len(built_items),
                "tasks": tasks,
                "extraBuildingDone": extra_done,
                "terrainCovered": int(top.data.get("terrain", 0)),
                "phase": "main",
                "groups": [],
                "after": [],
            }
    elif fkind == "free_build":
        left = int(top.data.get("left", 1))
        kinds_list = [f"{_norm_go_building_kind(k)}:{sz}" for k, sz in top.data.get("kinds", ())]
        pending = [{"player": actor, "kind": "effectInput", "count": left, "reason": "选择免费建筑位置"}]
        resolution = {
            "player": actor,
            "action": "effect",
            "power": 1,
            "upgraded": False,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": "freeBuilding", "source": "free_build", "cards": kinds_list, "count": left},
        }
    elif fkind == "act_animals":
        p = st.players[actor]
        upgraded = bool(top.data.get("upgraded", "animals" in p.upgraded))
        variant = int(top.data.get("variant", p.action_variants.get("animals", 0)))
        an_phase = str(top.data.get("phase") or "play")
        if an_phase == "take":
            opts_an = engine.legal_options(st)
            take_cards = [
                str(st.display[o.key[1]])
                for o in opts_an
                if o.key[0] == "take_small" and isinstance(o.key[1], int)
                and 0 <= o.key[1] < len(st.display) and st.display[o.key[1]] is not None
            ]
            pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "小型动物计划：可从展示区领取 1 只小型动物"}]
            resolution = {
                "player": actor,
                "action": "animals",
                "power": int(top.data.get("strength", 1)),
                "upgraded": upgraded,
                "variant": variant,
                "remaining": 0,
                "played": int(top.data.get("played", 0)),
                "phase": "after",
                "groups": [],
                "after": [],
                "input": {"kind": "wazaSmallDisplay", "source": "waza_small", "cards": take_cards, "count": 1},
            }
        elif an_phase == "bonus":
            pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "小型动物计划：可额外打出 1 只小型动物或跳过"}]
            resolution = {
                "player": actor,
                "action": "animals",
                "power": int(top.data.get("strength", 1)),
                "upgraded": upgraded,
                "variant": variant,
                "remaining": 1,
                "played": int(top.data.get("played", 0)),
                "phase": "main",
                "groups": [],
                "after": [],
                "input": {"kind": "wazaSmallAnimal", "source": "waza_small", "count": 1},
            }
        else:
            pending = [{"player": actor, "kind": "animalNext", "count": 1, "reason": "选择要打出的动物或结束出牌"}]
            resolution = {
                "player": actor,
                "action": "animals",
                "power": int(top.data.get("strength", 1)),
                "upgraded": upgraded,
                "variant": variant,
                "remaining": int(top.data.get("remaining", 1)),
                "played": int(top.data.get("played", 0)),
                "phase": "main",
                "groups": [],
                "after": [],
            }
    elif fkind == "act_association":
        p = st.players[actor]
        upgraded = bool(top.data.get("side2", "association" in p.upgraded))
        variant = int(top.data.get("variant", p.action_variants.get("association", 0)))
        used_tasks = ["partner" if str(t) == "partner_zoo" else str(t) for t in top.data.get("used", ())]
        pending = [{"player": actor, "kind": "associationNext", "count": 1, "reason": "选择协会任务或结束协会行动"}]
        resolution = {
            "player": actor,
            "action": "association",
            "power": int(top.data.get("strength", 1)),
            "upgraded": upgraded,
            "variant": variant,
            "remaining": int(top.data.get("remaining", 0)),
            "played": len(used_tasks),
            "tasks": used_tasks,
            "phase": "main",
            "groups": [],
            "after": [],
        }
    elif fkind == "sponsors_mode":
        p = st.players[actor]
        pending = [{"player": actor, "kind": "sponsorNext", "count": 1, "reason": "选择打出赞助商或获取赞助商收入"}]
        resolution = {
            "player": actor,
            "action": "sponsors",
            "power": int(top.data.get("strength", 1)),
            "upgraded": bool(top.data.get("upgraded", "sponsors" in p.upgraded)),
            "variant": int(top.data.get("variant", p.action_variants.get("sponsors", 0))),
            "remaining": int(top.data.get("budget", 0)),
            "played": 0,
            "phase": "main",
            "groups": [],
            "after": [],
        }
    elif fkind == "act_sponsors":
        p = st.players[actor]
        upgraded = bool(top.data.get("upgraded", "sponsors" in p.upgraded))
        variant = int(top.data.get("variant", p.action_variants.get("sponsors", 0)))
        pending = [{"player": actor, "kind": "sponsorNext", "count": 1, "reason": "选择要打出的赞助商或结束赞助商行动"}]
        resolution = {
            "player": actor,
            "action": "sponsors",
            "power": int(top.data.get("strength", 1)),
            "upgraded": upgraded,
            "variant": variant,
            "remaining": int(top.data.get("budget", 0)),
            "played": int(top.data.get("played", 0)),
            "sponsorWindow": "main",
            "sponsorMode": str(top.data.get("mode") or ""),
            "sponsorDiscountAvailable": bool(top.data.get("coupon", False)),
            "sponsorMoneyBonusUsed": st.turn.get("sponsors_income_bonus") is None,
            "phase": "main",
            "groups": [],
            "after": [],
        }
    elif fkind in ("sponsors_extra_before", "sponsors_extra_after"):
        p = st.players[actor]
        variant = int(top.data.get("variant", p.action_variants.get("sponsors", 0)))
        input_kind = (
            "marineSponsorExchange" if variant == 1
            else ("marineSponsorThree" if variant == 3 else "marineSponsorFour")
        )
        window = "before" if fkind == "sponsors_extra_before" else "after"
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": f"赞助商{variant} {'行动前' if window == 'before' else '行动后'}选项"}]
        resolution = {
            "player": actor,
            "action": "sponsors",
            "power": int(top.data.get("strength", 1)),
            "upgraded": bool(top.data.get("upgraded", "sponsors" in p.upgraded)),
            "variant": variant,
            "remaining": int(top.data.get("budget", 0)),
            "played": int(top.data.get("played", 0)),
            "sponsorWindow": window,
            "sponsorMode": str(top.data.get("mode") or ""),
            "phase": "main",
            "groups": [],
            "after": [],
            "input": {"kind": input_kind, "source": f"sponsors_{variant}", "count": 1},
        }
    elif fkind == "paid_sponsor":
        token_card = top.data.get("token_card")
        input_kind = "tokenSponsor" if token_card else "marketing"
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "选择要打出的赞助商"}]
        resolution = {
            "player": actor,
            "action": "effect",
            "power": 1,
            "upgraded": False,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": input_kind, "source": str(token_card or "marketing"), "count": 1},
        }
    elif fkind == "act_cards":
        p = st.players[actor]
        upgraded = bool(top.data.get("upgraded", "cards" in p.upgraded))
        variant = int(p.action_variants.get("cards", 0))
        draw_total = int(top.data.get("draw", 1))
        drawn = int(top.data.get("drawn", 0))
        left = max(1, draw_total - drawn)
        discard_cnt = int(top.data.get("discard", 0))
        strength = max(1, int(st.turn.get("strength", draw_total)))
        input_kind = "cardsDraw" if upgraded else "cardsMode"
        pending = [{"player": actor, "kind": "effectInput", "count": left, "reason": "选择取牌方式"}]
        resolution = {
            "player": actor,
            "action": "cards",
            "power": strength,
            "upgraded": upgraded,
            "variant": variant,
            "played": drawn,
            "remaining": left,
            "cardsDiscard": discard_cnt,
            "phase": "main",
            "groups": [],
            "after": [],
            "input": {"kind": input_kind, "source": "cards", "count": left},
        }
    elif fkind == "cards_variant_clever":
        cost = int(top.data.get("cost", 0))
        paid = bool(top.data.get("paid", False))
        input_kind = "marineCleverMove" if (cost == 0 and paid) else "marineClever"
        pending = [{"player": actor, "kind": "effectInput", "count": cost, "reason": "卡牌4 机灵"}]
        resolution = {
            "player": actor,
            "action": "cards",
            "power": 1,
            "upgraded": "cards" in st.players[actor].upgraded,
            "variant": 4,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": input_kind, "source": "cards_4", "count": cost},
        }
    elif fkind in ("marine_reef_order", "marine_project_reward_order", "token"):
        opts = engine.legal_options(st)
        effect_btns = _describe_effect_order_buttons(st, fkind, top, opts)
        pending = [{"player": actor, "kind": "effect", "count": 1, "reason": "选择效果结算顺序"}]
        resolution = {
            "player": actor,
            "action": "effect",
            "power": 1,
            "upgraded": False,
            "remaining": 1,
            "phase": "after",
            "groups": [effect_btns],
            "after": [],
        }
    elif fkind == "ab_hunter":
        pending = [{"player": actor, "kind": "huntPick", "count": 1, "reason": "从翻出的牌中选择 1 只动物保留"}]
    elif fkind in ("marine_digging", "ab_dig", "map_rescue_digging", "ab_pick", "ab_snap", "ab_pouch", "marine_pouch",
                   "marine_glide", "marine_glide_reward", "sell", "ab_sun", "marine_mark",
                   "marine_hunter_proof", "marine_animals_reputation", "clever", "take_card",
                   "marine_take_in_range", "gain_partner_zoo", "gain_university", "place_multiplier",
                   "extra_action", "marine_return_worker", "marine_sawing", "marine_trade",
                   "marine_scuba", "marine_adapt", "marine_university_search", "marine_symbiosis",
                   "marine_sponsor_pets", "marine_sponsor_waza", "waza_kind", "marine_sponsor_donate",
                   "marine_sponsor_expedition", "marine_sponsor_expand", "archaeologist_bonus",
                   "ab_boost", "ab_pilfer_pick", "ab_pilfer", "ab_hypnosis_pick",
                   "ab_resist", "ab_project", "map_store_card", "marine_shark_attack",
                   "map_continent_reward", "map_rescue_animal"):
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": f"结算效果：{fkind}"}]
        input_obj: dict[str, Any] = {"kind": fkind, "source": fkind, "count": 1}
        if fkind in ("marine_digging", "ab_dig", "map_rescue_digging"):
            input_obj = {"kind": "digging", "source": fkind, "count": int(top.data.get("left", 1))}
        elif fkind == "sell":
            input_obj = {"kind": "harborAfter", "source": "commercialHarbor", "count": 1}
        elif fkind == "ab_sun":
            input_obj = {"kind": "sun_bathing", "source": "ab_sun", "count": int(top.data.get("left", 1))}
        elif fkind in ("ab_pouch", "marine_pouch"):
            pouch_cnt = max(1, int(top.data.get("left", top.data.get("count", 1)) or 1))
            pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": f"育儿袋：可垫入至多 {pouch_cnt} 张手牌"}]
            input_obj = {"kind": "animalPouch", "source": str(top.data.get("card") or top.data.get("source") or fkind), "count": pouch_cnt}
        elif fkind == "marine_glide":
            input_obj = {"kind": "glide", "source": "marine_glide", "count": int(top.data.get("count", 1))}
        elif fkind == "marine_glide_reward":
            input_obj = {"kind": "glideReward", "source": "marine_glide_reward", "count": int(top.data.get("left", 1))}
        elif fkind == "marine_mark":
            input_obj = {"kind": "mark", "source": "marine_mark", "count": 1}
        elif fkind == "marine_hunter_proof":
            input_obj = {"kind": "marineHunter", "source": "animals_2", "count": int(top.data.get("count", 4))}
        elif fkind == "marine_animals_reputation":
            input_obj = {"kind": "animalReputation", "source": "animals", "count": 1}
        elif fkind == "clever":
            input_obj = {"kind": "clever", "source": "clever", "count": 1}
        elif fkind in ("take_card", "marine_take_in_range"):
            input_obj = {"kind": "takeInRange", "source": fkind, "count": 1}
        elif fkind == "gain_partner_zoo":
            opts = engine.legal_options(st)
            input_obj = {"kind": "free_partner", "source": "gain_partner_zoo", "cards": [str(o.key[1]) for o in opts if o.key[0] == "partner_zoo"], "count": 1}
        elif fkind == "gain_university":
            opts = engine.legal_options(st)
            input_obj = {"kind": "free_university", "source": "gain_university", "cards": [PY_TO_GO_UNIVERSITY.get(str(o.key[1]), str(o.key[1])) for o in opts if o.key[0] == "university"], "count": 1}
        elif fkind == "place_multiplier":
            input_obj = {"kind": "attachMultiplier", "source": "place_multiplier", "count": 1}
        elif fkind == "extra_action":
            owner_e = int(top.data.get("owner", actor))
            if owner_e != actor:
                input_obj = {
                    "kind": "hypnosisAction",
                    "source": "hypnosis",
                    "cards": [str(a) for a in top.data.get("actions", ())],
                    "count": owner_e,
                }
            else:
                cards_extra = ["only:" + str(a) for a in top.data.get("actions", ())] if len(top.data.get("actions", ())) < 5 else []
                if top.data.get("optional"):
                    cards_extra.append("skip")
                input_obj = {"kind": "extraAction", "source": "extra_action", "cards": cards_extra, "count": 1}
        elif fkind == "marine_return_worker":
            pending = [{"player": actor, "kind": "returnWorker", "count": 1, "reason": "加班：收回 1 名协会事务员"}]
            input_obj = None
        elif fkind == "marine_sawing":
            input_obj = {"kind": "sawing", "source": "marine_sawing", "count": 1}
        elif fkind == "marine_trade":
            input_obj = {"kind": "trade", "source": "marine_trade", "count": 1}
        elif fkind == "marine_scuba":
            input_obj = {"kind": "scubaDive", "source": "marine_scuba", "cards": list(top.data.get("cards", ())), "count": 1}
        elif fkind == "marine_adapt":
            input_obj = {"kind": "adapt", "source": "marine_adapt", "count": int(top.data.get("count", 1))}
        elif fkind == "marine_university_search":
            input_obj = {"kind": "universitySearch", "source": "marine_university_search", "cards": [str(top.data.get("icon") or "")], "count": 1}
        elif fkind == "marine_symbiosis":
            input_obj = {"kind": "symbiosis", "source": "marine_symbiosis", "cards": [f"{c}:{i}" for c, i in top.data.get("choices", ())], "count": 1}
        elif fkind == "marine_sponsor_pets":
            input_obj = {"kind": "discardPet", "source": "marine_sponsor_pets", "cards": list(top.data.get("cards", ())), "count": 1}
        elif fkind in ("marine_sponsor_waza", "waza_kind"):
            input_obj = {"kind": "wazaSize", "source": fkind, "count": 1}
        elif fkind == "marine_sponsor_donate":
            input_obj = {"kind": "sponsorDonation", "source": "marine_sponsor_donate", "count": 1}
        elif fkind == "marine_sponsor_expedition":
            opts = engine.legal_options(st)
            input_obj = {"kind": "expedition", "source": "marine_sponsor_expedition", "cards": [str(o.key[1]) for o in opts if o.key[0] in ("discard_person", "discard")], "count": 1}
        elif fkind == "marine_sponsor_expand":
            input_obj = {"kind": "expandEnclosure", "source": "marine_sponsor_expand", "count": 1}
        elif fkind == "archaeologist_bonus":
            opts = engine.legal_options(st)
            input_obj = {"kind": "archeologistBonus", "source": "archaeologist_bonus", "cards": [f"{o.key[1][0][0]},{o.key[1][0][1]}" for o in opts if o.key[0] == "copy_uncovered_bonus"], "count": 1}
        elif fkind == "ab_snap":
            if top.data.get("can_replenish") and not top.data.get("_ui_skip_replenish"):
                input_obj = {"kind": "snapRefill", "source": "ab_snap", "count": 1}
            else:
                input_obj = {"kind": "snap", "source": "ab_snap", "count": int(top.data.get("left", 1))}
        elif fkind == "ab_pick":
            cnt_pick = int(top.data.get("count", 1))
            pick_kind = "scavenging" if cnt_pick == 1 else "perception"
            input_obj = {"kind": pick_kind, "source": "ab_pick", "cards": list(top.data.get("cards", ())), "count": cnt_pick}
        elif fkind == "ab_resist":
            pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "抵抗：选择保留 1 张终局计分卡牌"}]
            input_obj = {"kind": "resistance", "source": "ab_resist", "cards": [str(c) for c in top.data.get("cards", ())], "count": 1}
        elif fkind == "ab_project":
            opts = engine.legal_options(st)
            input_obj = {"kind": "unusedProject", "source": "ab_project", "cards": [str(o.key[1]) for o in opts if o.key[0] == "take"], "count": 1}
        elif fkind == "map_store_card":
            input_obj = {"kind": "storeCard", "source": "map_store_card", "cards": list(st.players[actor].hand), "count": 1}
        elif fkind == "marine_shark_attack":
            opts = engine.legal_options(st)
            seen_sh: list[str] = []
            for o in opts:
                if o.key[0] == "shark_attack":
                    for cid_s in o.key[1:]:
                        if str(cid_s) not in seen_sh:
                            seen_sh.append(str(cid_s))
            input_obj = {"kind": "sharkAttack", "source": "marine_shark_attack", "cards": seen_sh, "count": int(top.data.get("count", 1))}
        elif fkind == "map_continent_reward":
            claimed = st.players[actor].claimed_continents
            cands = [str(tag) for tag in top.data.get("continents", ()) if tag not in claimed]
            input_obj = {"kind": "continentReward", "source": "map9", "cards": cands, "count": 1}
        elif fkind == "map_rescue_animal":
            cid_r = str(top.data.get("card") or "")
            input_obj = {"kind": "rescueAnimal", "source": "map10", "cards": [cid_r] if cid_r else [], "count": 1}
        elif fkind == "ab_boost":
            input_obj = {"kind": f"boost_{top.data.get('action', 'animals')}", "source": "ab_boost", "count": 1}
        elif fkind == "ab_pilfer_pick":
            input_obj = {"kind": "pilferTarget", "source": "ab_pilfer_pick", "cards": [str(q) for q in top.data.get("candidates", ())], "count": 1}
        elif fkind == "ab_pilfer":
            opts = engine.legal_options(st)
            input_obj = {"kind": "pilferPayment", "source": "ab_pilfer", "cards": [str(o.key[0]) for o in opts], "count": int(top.data.get("thief", top.data.get("target", 0)))}
        elif fkind == "ab_hypnosis_pick":
            input_obj = {"kind": "hypnosisTarget", "source": "ab_hypnosis_pick", "cards": [str(q) for q in top.data.get("candidates", ())], "count": 1}

        resolution = {
            "player": actor,
            "action": "effect",
            "power": 1,
            "upgraded": False,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": input_obj,
        }
    elif fkind == "py_project_cube":
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "选择要移走的保护项目方块"}]
        resolution = {
            "player": actor,
            "action": "association",
            "power": 1,
            "upgraded": "association" in st.players[actor].upgraded,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {
                "kind": "projectCube",
                "source": str(top.data.get("source") or ""),
                "cards": [str(c) for c in (top.data.get("cubes") or ())],
                "count": 1,
            },
        }
    elif fkind in ("move_aquarium", "move_animals"):
        dest_id = int(top.data.get("building", 0)) + 1
        moved_ids = [str(c) for c in (top.data.get("moved") or ())]
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "选择迁入新特殊馆的动物"}]
        resolution = {
            "player": actor,
            "action": "build",
            "power": 1,
            "upgraded": "build" in st.players[actor].upgraded,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "migrationDestination": dest_id,
            "migrated": moved_ids,
            "input": {"kind": "migration", "source": "migration", "count": dest_id},
        }
    elif fkind in ("marine_reconstruct_lift", "marine_reconstruct_place"):
        pending = [{"player": actor, "kind": "effectInput", "count": 3, "reason": "重建：选择并搬迁至多 3 栋建筑"}]
        resolution = {
            "player": actor,
            "action": "sponsors",
            "power": 1,
            "upgraded": "sponsors" in st.players[actor].upgraded,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": "reconstruction", "source": "280", "count": 3},
        }
    elif fkind == "okapi_stable":
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": "霍加狓厩舍：可花 1 枚标记并按等级付钱打赞助商"}]
        resolution = {
            "player": actor,
            "action": "effect",
            "power": 1,
            "upgraded": False,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": "tokenSponsor", "source": "253", "count": 1},
        }
    elif fkind == "sponsor_building":
        sp_cid = str(top.data.get("card") or "")
        sp_cdef = cards.opening_card(st, sp_cid) if sp_cid else {}
        sp_bld = sp_cdef.get("marine_building") or sp_cdef.get("building") or {}
        sp_sz = max(1, min(5, int(sp_bld.get("size") or 2)))
        sp_target = f"sponsor_{sp_cid}" if sp_cid else f"enclosure:{sp_sz}"
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": f"放置赞助商 {sp_cid} 独有建筑"}]
        resolution = {
            "player": actor,
            "action": "sponsors",
            "power": 1,
            "upgraded": "sponsors" in st.players[actor].upgraded,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": "freeBuilding", "source": sp_cid or "sponsor_building", "cards": [sp_target], "count": 1},
        }
    elif fkind == "multiplier_repeat":
        p = st.players[actor]
        act_r = str(st.turn.get("action") or "")
        rep_x = bool(st.turn.get("xtoken"))
        cnt_r = max(1, int(st.turn.get("multiplier_left", 1)))
        pending = [{"player": actor, "kind": "effectInput", "count": cnt_r, "reason": "双重标记：可再次执行同一行动或跳过"}]
        resolution = {
            "player": actor,
            "action": "effect",
            "repeatAction": act_r,
            "repeatX": rep_x,
            "power": int(st.turn.get("base_strength", st.turn.get("strength", 1))),
            "upgraded": act_r in p.upgraded,
            "variant": int(p.action_variants.get(act_r, 0)) if st.ruleset == "marine" else 0,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": "repeatAction", "source": "multiplier", "count": cnt_r},
        }
    elif fkind != "turn":
        pending = [{"player": actor, "kind": "effectInput", "count": 1, "reason": f"Python 待决窗口：{fkind}"}]
        resolution = {
            "player": actor,
            "action": "effect",
            "power": 1,
            "upgraded": False,
            "remaining": 1,
            "phase": "after",
            "groups": [],
            "after": [],
            "input": {"kind": fkind, "source": fkind, "count": 1},
        }

    return phase, actor, pending, resolution


def _is_clean_turn_start(st: S.State) -> bool:
    return bool(
        not st.over
        and st.action_draft is None
        and st.stack
        and st.stack[-1].kind == "turn"
        and int(st.stack[-1].data.get("phase", 0)) == 0
        and not st.turn_flags
    )


def _advance_turn_num(prev_turn: int, prev_st: S.State, next_st: S.State) -> int:
    if _is_clean_turn_start(next_st):
        if prev_turn == 0:
            return 1
        if not _is_clean_turn_start(prev_st) or next_st.current != prev_st.current:
            return prev_turn + 1
    return prev_turn


def _advance_round_num(prev_round: int, prev_st: S.State, next_st: S.State) -> int:
    if prev_st.break_pos > 0 and next_st.break_pos == 0 and not next_st.over:
        return int(prev_round) + 1
    return int(prev_round)


def _projected_final_left(st: S.State) -> int:
    """Return remaining final turns (including the current active turn), matching Go `State.FinalLeft`."""
    if st.end_by is None or st.final_turns is None:
        return -1
    if st.over or any(fr.kind == "final_scoring" for fr in st.stack):
        return 0
    if any(fr.kind == "next_turn" for fr in st.stack):
        return max(0, int(st.final_turns))
    return max(1, int(st.final_turns) + 1)


def synthesize_go_state(
    st: S.State,
    names: list[str],
    options: dict[str, Any],
    seed: int,
    *,
    redact_for: int | None = None,
    turn_num: int = 0,
    round_num: int = 1,
) -> dict[str, Any]:
    phase, active, pending, resolution = _pending_and_resolution(st)
    if st.stack and st.stack[-1].kind in ("ab_resist", "map_store_card") and resolution and isinstance(resolution.get("input"), dict):
        if redact_for is not None and redact_for != int(st.stack[-1].player):
            resolution["input"]["cards"] = ["" for _ in (resolution["input"].get("cards") or ())]
    players_out = []
    for i, pp in enumerate(st.players):
        hide_private = redact_for is not None and i != redact_for
        actions_out = []
        for ak in pp.slots:
            toks = pp.action_tokens.get(ak, [])
            actions_out.append({
                "kind": ak,
                "upgraded": ak in pp.upgraded,
                "variant": int(pp.action_variants.get(ak, 0)),
                "venom": "venom" in toks,
                "constricted": "constriction" in toks,
            })

        housing_by_bld: dict[int, list[str]] = {}
        housing_spaces: dict[int, dict[str, int]] = {}
        for aid, (bid, sp) in pp.housing.items():
            housing_by_bld.setdefault(int(bid), []).append(aid)
            housing_spaces.setdefault(int(bid), {})[aid] = int(sp)

        enclosures_out = []
        for b in pp.zoo.buildings:
            if b.kind == "removed" or not b.cells:
                continue
            aids = housing_by_bld.get(b.id, [])
            enc_obj: dict[str, Any] = {
                "id": int(b.id) + 1,
                "kind": _norm_go_building_kind(b.kind, b.name),
                "cells": [{"q": int(q), "r": int(r)} for (q, r) in sorted(b.cells)],
            }
            if len(aids) == 1:
                enc_obj["animal"] = aids[0]
            elif b.kind == "enclosure" and getattr(b, "occupied", False):
                enc_obj["animal"] = "_occupied"
            spaces_map = dict(housing_spaces.get(b.id, {}))
            b_used = int(getattr(b, "used", 0) or 0)
            covered_used = sum(spaces_map.values())
            if b_used > covered_used:
                spaces_map["_used"] = b_used - covered_used
            if spaces_map:
                enc_obj["spaces"] = spaces_map
            enclosures_out.append(enc_obj)

        assoc_workers_out: dict[str, int] = {}
        for k, v in pp.workers_out.items():
            if not v:
                continue
            gk = "partner" if str(k) == "partner_zoo" else str(k)
            assoc_workers_out[gk] = assoc_workers_out.get(gk, 0) + int(v)
        used_dict: dict[str, int] = dict(assoc_workers_out)
        if st.animal_university_taken and any(str(u).startswith("animal:") for u in pp.universities):
            used_dict["university:animal"] = 1
        bonus_tiles = [PY_TO_GO_TILE.get(t, t) for t in sorted(pp.claimed_track_tiles)]
        used_bonus_tiles = [PY_TO_GO_TILE.get(t, t) for t in sorted(pp.used_track_tiles)]
        supports_out = []
        for idx_sup, item in enumerate(pp.support_history):
            if isinstance(item, (tuple, list)) and len(item) >= 3:
                supports_out.append({"id": str(item[0]), "row": str(item[1]), "tier": 0, "tag": str(item[2] or "")})
            elif isinstance(item, dict):
                supports_out.append(item)

        if st.over and st.scores is not None:
            p_score = int(st.scores[i] + 100)
        else:
            p_score = int(pp.victory_points + 100)

        tucked_out = None if hide_private else ({str(k): list(v) for k, v in pp.marine_pouches.items()} if pp.marine_pouches else None)
        pouch_out = None if hide_private else (list(pp.tucked) if pp.tucked else None)

        claimed_projects = sorted({
            str(pid)
            for pid, tok_map in st.project_tokens.items()
            if isinstance(tok_map, dict) and i in tok_map.values()
        })
        multipliers_out = {str(k): toks.count("multiplier") for k, toks in pp.action_tokens.items() if "multiplier" in toks}
        players_out.append({
            "id": i,
            "name": names[i] if i < len(names) else f"Player {i + 1}",
            "mapId": py_to_go_map(st.map_name_for(i)),
            "money": int(pp.money),
            "appeal": int(pp.appeal),
            "conservation": int(pp.conservation),
            "reputation": int(pp.reputation),
            "x": int(pp.xtokens),
            "workers": int(pp.workers),
            "available": int(pp.active_workers),
            "used": used_dict,
            "associationWorkers": assoc_workers_out,
            "multipliers": multipliers_out,
            "actions": actions_out,
            "hand": [] if hide_private else list(pp.hand),
            "played": list(pp.zoo_cards),
            "rescued": sorted(pp.rescued_animals),
            "stored": [] if hide_private else list(pp.stored_cards),
            "pouch": pouch_out,
            "tucked": tucked_out,
            "enclosures": enclosures_out,
            "partners": list(pp.partner_zoos),
            "universities": [PY_TO_GO_UNIVERSITY.get(u, u) for u in pp.universities],
            "claimed": claimed_projects,
            "bonuses": [
                _project_cube_id(st, i, tk)
                for tk, on_map in enumerate(getattr(pp, "tokens", ()))
                if not on_map
            ],
            "bonusTiles": bonus_tiles,
            "usedBonusTiles": used_bonus_tiles,
            "conservationClaims": sorted(getattr(pp, "conservation_claims", ())),
            "developmentClaims": sorted(getattr(pp, "development_claims", ())),
            "claimedContinents": sorted(pp.claimed_continents),
            "camouflages": list(pp.camouflages),
            "cardTokens": {
                str(k): int(v)
                for k, v in pp.card_tokens.items()
                if isinstance(v, int) and not isinstance(v, bool)
            },
            "sponsorChoices": {
                str(k): str(v)
                for k, v in pp.card_tokens.items()
                if isinstance(v, str)
            },
            "supports": supports_out,
            "discardBoostUnlocked": bool(pp.discard_boost_unlocked),
            "discardBoostUsed": bool(st.turn_flags.get("discard_boost")) if i == st.current else False,
            "harborUsed": bool(st.turn_flags.get("harbor_used") or st.turn_flags.get("harbor")) if i == st.current else False,
            "income": int(T.appeal_income(pp.appeal)),
            "discount": _player_flat_animal_discount(st, pp),
            "score": p_score,
            "turnsTaken": int(getattr(pp, "turns_taken", 0)),
            "objectives": [] if hide_private else list(pp.final_cards),
        })

    projects_out = [_project_dict(st, pid, "base") for pid in st.base_projects]
    projects_out += [_project_dict(st, pid, "published") for pid in st.projects]

    bonus_tiles_out = {}
    for k, vals in st.bonus_tiles.items():
        gk = "reputation" if k == 15 else str(k)
        bonus_tiles_out[gk] = [PY_TO_GO_TILE.get(v, v) for v in vals]

    draft_out = None
    if st.action_draft is not None:
        ad = st.action_draft
        n = len(st.players)
        packets = [[] if (redact_for is not None and j != redact_for) else list(ad["packets"][j]) for j in range(n)]
        kept = [[] if (redact_for is not None and j != redact_for) else list(ad["kept"][j]) for j in range(n)]
        req = [[] if (redact_for is not None and j != redact_for or not ad["required"][j]) else [str(ad["required"][j])] for j in range(n)]
        final = [[] if (redact_for is not None and j != redact_for or not ad["final"][j]) else list(ad["final"][j]) for j in range(n)]
        draft_out = {
            "round": int(ad["round"]),
            "packets": packets,
            "kept": kept,
            "required": req,
            "submitted": [bool(x) for x in ad["submitted"]],
            "pool": [],
            "final": final,
        }

    # For bridge inference (redact_for is not None), keep placeholder "401" card IDs in deck;
    # for UI state snapshots, empty strings expose exact DeckCount without ever leaking card IDs.
    placeholder = "401" if redact_for is not None else ""
    deck_out = [placeholder] * len(st.deck)
    obj_deck_out = [""] * len(st.final_deck)

    if getattr(st, "donation_seats", None):
        donations_arr = [int(s) for s in st.donation_seats]
    elif st.donations:
        donations_arr = [0] * int(st.donations)
    else:
        donations_arr = []
    break_limit = int(T.BREAK_TRACK.get(st.n, 9))
    final_left = _projected_final_left(st)
    # RT-28: `ab_hunter` flips public cards; `ab_pick` (scavenging/perception) is PRIVATE to the actor
    # and belongs strictly in `resolution.input.cards` (which Go `State.Project` strips for other viewers),
    # NEVER in broadcast `revealed`.
    revealed_out: list[str] = []
    if st.stack and st.stack[-1].kind == "ab_hunter":
        if redact_for is None or st.stack[-1].player == redact_for:
            revealed_out = [str(c) for c in (st.stack[-1].data.get("cards") or ())]

    association_supplies: dict[str, dict[str, Any]] = {}
    for tag in T.CONTINENTS:
        cnt = sum(pl.partner_zoos.count(tag) for pl in st.players)
        board = (tag in st.partner_zoos_available) and (cnt < 4)
        reserve = max(0, 4 - cnt - (1 if board else 0))
        association_supplies[f"partner:{tag}"] = {"board": bool(board), "reserve": int(reserve)}
        if not board and players_out:
            holder = next((idx for idx, pl in enumerate(st.players) if tag in pl.partner_zoos), 0)
            players_out[holder]["used"][f"partner:{tag}"] = 1
    for py_u, go_u in PY_TO_GO_UNIVERSITY.items():
        cnt = sum(pl.universities.count(py_u) for pl in st.players)
        board = (py_u in st.universities_available) and (cnt < 4)
        reserve = max(0, 4 - cnt - (1 if board else 0))
        association_supplies[f"university:{go_u}"] = {"board": bool(board), "reserve": int(reserve)}
        if not board and players_out:
            holder = next((idx for idx, pl in enumerate(st.players) if py_u in pl.universities), 0)
            players_out[holder]["used"][f"university:{go_u}"] = 1
    if st.animal_university_taken and not any("university:animal" in po["used"] for po in players_out) and players_out:
        players_out[0]["used"]["university:animal"] = 1

    actor_p = st.players[active] if 0 <= active < len(st.players) else st.players[0]
    assoc_var = int(actor_p.action_variants.get("association", 0)) if st.ruleset == "marine" else 0
    assoc_up = "association" in actor_p.upgraded
    use_partner_supply = st.ruleset == "marine" and assoc_var == 1
    use_uni_supply = st.ruleset == "marine" and assoc_var == 1 and assoc_up
    partner_options = [
        tag for tag in T.CONTINENTS
        if (
            association_supplies[f"partner:{tag}"]["reserve"] > 0
            if use_partner_supply
            else association_supplies[f"partner:{tag}"]["board"]
        )
    ]
    university_options = [
        go_u for py_u, go_u in PY_TO_GO_UNIVERSITY.items()
        if (
            association_supplies[f"university:{go_u}"]["reserve"] > 0
            if use_uni_supply
            else association_supplies[f"university:{go_u}"]["board"]
        )
    ]
    if st.ruleset == "marine" and (use_uni_supply or not st.animal_university_taken):
        for au in T.ANIMAL_UNIVERSITIES:
            if not any(au in pl.universities for pl in st.players):
                university_options.append(au)

    return {
        "version": 28,
        "seed": int(_effective_seed(seed)),
        "turn": int(turn_num),
        "active": int(active),
        "phase": phase,
        "ruleset": st.ruleset,
        "options": options,
        "players": players_out,
        "scoreDetails": _compute_score_details(st) if st.over else [],
        "deck": deck_out,
        "discard": list(st.discard),
        "display": [c or "" for c in st.display],
        "displayMarks": {str(k): int(v) for k, v in st.display_marks.items()},
        "unusedProjects": list(st.base_project_deck),
        "objectiveDeck": obj_deck_out,
        "objectiveDiscard": list(st.final_discard),
        "actionDraft": draft_out,
        "break": int(st.break_pos),
        "breakLimit": break_limit,
        "round": max(1, int(round_num)),
        "finalLeft": final_left,
        "finalTriggered": st.end_by is not None,
        "inBreak": bool(not st.over and any(f.kind == "break" for f in st.stack)),
        "projects": projects_out,
        "donations": donations_arr,
        "associationSupplies": association_supplies,
        "partnerOptions": partner_options,
        "universityOptions": university_options,
        "bonusTiles": bonus_tiles_out,
        "messages": [str(m) for m in (st.log or [])],
        "pending": pending,
        "revealed": revealed_out,
        "resolution": resolution,
    }


def _compute_score_details(st: S.State) -> list[dict[str, Any]]:
    if not st.over:
        return []
    from arknova import effects as E, marine_scoring, marine_sponsors

    details: list[dict[str, Any]] = []
    appeal_snapshot = [pl.appeal for pl in st.players]
    for p_idx, pl in enumerate(st.players):
        for cid in pl.final_cards:
            cid_s = str(cid)
            d_app, d_cons, metric_val = 0, 0, 0
            if st.ruleset == "marine":
                try:
                    cdef = cards.opening_card(st, cid_s)
                    scoring = cdef.get("scoring") or {}
                    if scoring.get("type") == "sum_satisfied":
                        metric_val = sum(
                            1 for o in (scoring.get("objectives") or ())
                            if marine_scoring._board_condition(pl.zoo, o["type"])
                        )
                    elif "metric" in cdef:
                        metric_val = int(marine_scoring.metric(st, p_idx, cdef["metric"]))
                    d_cons = int(marine_scoring.final_conservation(st, p_idx, cid_s))
                except Exception:
                    d_cons = 0
            elif cid_s in E.ENDGAME:
                scratch = S.clone(st)
                sp = scratch.players[p_idx]
                a0, c0 = sp.appeal, sp.conservation
                try:
                    E.ENDGAME[cid_s](scratch, p_idx)
                    d_app = int(sp.appeal - a0)
                    d_cons = int(sp.conservation - c0)
                except Exception:
                    pass
            details.append({
                "player": p_idx,
                "id": cid_s,
                "key": f"final:{cid_s}",
                "metric": metric_val,
                "conservation": d_cons,
                "appeal": d_app,
            })
        for cid in pl.zoo_cards:
            cid_s = str(cid)
            d_app, d_cons, metric_val = 0, 0, 0
            if cid_s == "274" and st.ruleset == "marine":
                metric_val = sum(1 for other in appeal_snapshot if other > appeal_snapshot[p_idx])
                d_app = 2 * metric_val
            elif cid_s == "281" and st.promo_packs:
                metric_val = sum(1 for other in appeal_snapshot if other < appeal_snapshot[p_idx])
                d_app = min(4, 2 * metric_val)
            elif cid_s == "282" and st.promo_packs:
                from arknova import promo
                metric_val = sum(1 for zcid in pl.zoo_cards if promo.person_sponsor(st, zcid))
                d_cons = metric_val // 5
            elif (st.ruleset == "marine" and cid_s in marine_sponsors.PORT) or (st.ruleset == "marine" and cid_s in E.MARINE_ENDGAME) or (cid_s in E.ENDGAME):
                scratch = S.clone(st)
                sp = scratch.players[p_idx]
                a0, c0 = sp.appeal, sp.conservation
                try:
                    if st.ruleset == "marine" and cid_s in marine_sponsors.PORT:
                        marine_sponsors.endgame(scratch, p_idx, cid_s)
                    elif st.ruleset == "marine" and cid_s in E.MARINE_ENDGAME:
                        E.MARINE_ENDGAME[cid_s](scratch, p_idx)
                    elif cid_s in E.ENDGAME:
                        E.ENDGAME[cid_s](scratch, p_idx)
                    d_app = int(sp.appeal - a0)
                    d_cons = int(sp.conservation - c0)
                except Exception:
                    pass
            else:
                continue
            details.append({
                "player": p_idx,
                "id": cid_s,
                "key": f"sponsor:{cid_s}",
                "metric": metric_val,
                "conservation": d_cons,
                "appeal": d_app,
            })
    return details


def legal_options_view(st: S.State, viewer: int) -> list[dict[str, Any]]:
    if st.over or not 0 <= viewer < st.n or not st.stack:
        return []
    if st.stack[-1].kind == "py_project_cube":
        if st.stack[-1].player != viewer:
            return []
        return [
            {
                "index": i,
                "key": ["project_cube", str(cid)],
                "pyKey": json.dumps(["project_cube", str(cid)], separators=(",", ":"), ensure_ascii=False),
                "label": f"移走左缘项目方块：{cid}",
            }
            for i, cid in enumerate(st.stack[-1].data.get("cubes") or ())
        ]
    if st.action_draft is not None:
        if st.action_draft["submitted"][viewer]:
            return []
        opts = draft.options(st, S.Frame("action_draft", viewer))
    else:
        eval_st, seat_frame = _clone_for_seat(st, viewer)
        if seat_frame is None:
            return []
        opts = engine.legal_options(eval_st)
    out = []
    for i, opt in enumerate(opts):
        k = _json_safe(opt.key)
        out.append({
            "index": i,
            "key": k,
            "pyKey": json.dumps(k, separators=(",", ":"), ensure_ascii=False),
            "label": opt.label or " ".join(str(x) for x in k),
        })
    return out


def _match_pyopt(opts: list[S.Option], choice_str: str, target_str: str) -> S.Option | None:
    if target_str:
        try:
            want_key = json.loads(target_str)
            for opt in opts:
                if _json_safe(opt.key) == want_key:
                    return opt
        except json.JSONDecodeError:
            return None
        return None
    if choice_str.startswith("pyopt:"):
        idx_s = choice_str.split(":", 1)[1]
        if idx_s.isdigit():
            idx = int(idx_s)
            if 0 <= idx < len(opts):
                return opts[idx]
    return None


def _apply_sponsor_building_if_present(st: S.State, seat: int, cmd: dict[str, Any], *, step=engine.step) -> None:
    if not st.over and st.stack and st.stack[-1].kind == "sponsor_building" and st.stack[-1].player == seat:
        cells_arg = _hex_footprint(cmd.get("cells"))
        if cells_arg:
            opts = engine.legal_options(st)
            opt = next((o for o in opts if o.key[0] == "place" and tuple(sorted(o.key[1])) == cells_arg), None)
            if opt is None:
                raise ValueError("独有建筑放置位置不合法")
            step(st, opt)


def _norm_alloc_pairs(raw: Any) -> tuple[tuple[int, int], ...] | None:
    """Normalize frontend `{buildingId: count}` allocation payloads.

    Drops 0-sliders on multi-tank allocations (e.g. `{'1': 2, '2': 0}` -> `((0, 2),)`),
    while preserving `((bid, 0),)` for 0-capacity aquarium cards/actions (`{'1': 0}`).
    """
    if not isinstance(raw, dict) or not raw:
        return None
    pos = tuple(sorted((int(k) - 1, int(v)) for k, v in raw.items() if int(v) > 0))
    if pos:
        return pos
    return tuple(sorted((int(k) - 1, 0) for k in raw.keys()))


def _match_animal_option(opts: list[S.Option], st: S.State, cmd: dict[str, Any], cid: str) -> S.Option | None:
    enclosures_arg = list(cmd.get("enclosures") or [])
    alloc_arg = cmd.get("allocation") or {}
    mode = str(cmd.get("mode") or "")
    extra_pay = bool(cmd.get("animalExtraPayment"))
    waiver_req = str(cmd.get("animalWaiverRequirement") or "") if cmd.get("animalWaiver") else ""
    camo_src = str(cmd.get("camouflage") or "")
    camo_req = str(cmd.get("ignoreRequirement") or "") if camo_src else ""
    use_bonus = str(cmd.get("useBonus") or "")

    disp = st.display
    disp_slot = disp.index(cid) if cid in disp else -1
    target_bid = int(enclosures_arg[0]) - 1 if enclosures_arg else None
    has_alloc = isinstance(alloc_arg, dict) and len(alloc_arg) > 0
    alloc_bids = [int(k) - 1 for k in alloc_arg.keys()] if has_alloc else []
    target_alloc = _norm_alloc_pairs(alloc_arg)

    cands = []
    for o in opts:
        k = o.key
        if k[0] in ("play", "aquarium_play") and str(k[1]) == cid:
            cands.append(o)
        elif k[0] in ("play_display", "aquarium_play_display") and (str(k[1]) == cid or (disp_slot >= 0 and k[1] == disp_slot)):
            cands.append(o)
    if not cands:
        return None

    def _matches(o: S.Option) -> bool:
        k = o.key
        is_aq = k[0].startswith("aquarium_")
        if mode == "flock":
            actor_p = st.players[st.stack[-1].player] if st.stack else st.players[st.current]
            if is_aq or not isinstance(k[2], int) or not (0 <= k[2] < len(actor_p.zoo.buildings)):
                return False
            if not actor_p.zoo.buildings[k[2]].occupied:
                return False
        elif has_alloc:
            if is_aq:
                if tuple(sorted((int(b), int(n)) for b, n in k[2])) != (target_alloc or ()):
                    return False
            else:
                # Non-aquarium special enclosures (petting_zoo, reptile_house, aviary) also submit {allocation: {id: cap}}
                if len(alloc_bids) != 1 or int(k[2]) != alloc_bids[0]:
                    return False
        elif target_bid is not None:
            if is_aq or int(k[2]) != target_bid:
                return False
        mods = k[3:]
        if extra_pay != ("extra_payment" in mods):
            return False
        if waiver_req:
            if ("variant_waiver", waiver_req) not in zip(mods, mods[1:]):
                return False
        elif "variant_waiver" in mods:
            return False
        if camo_src and camo_req:
            if (camo_src, camo_req) not in zip(mods, mods[1:]):
                return False
        if use_bonus:
            if use_bonus not in mods:
                return False
        elif "ignore_animal_requirements_3" in mods:
            return False
        return True

    return next((o for o in cands if _matches(o)), None) or next((o for o in cands if target_bid is None and target_alloc is None), None)


def _apply_subframe_once(st: S.State, seat: int, cmd: dict[str, Any], *, step=engine.step) -> bool:
    """Try applying one sub-frame step from cmd against current st.stack[-1]."""
    if st.over or not st.stack or st.stack[-1].player != seat:
        return False
    top = st.stack[-1]
    opts = engine.legal_options(st)
    kind = top.kind
    choice = str(cmd.get("choice") or "")
    mode = str(cmd.get("mode") or "")
    cards_arg = list(cmd.get("cards") or [])
    discard_arg = list(cmd.get("discard") or [])
    slots_arg = list(cmd.get("slots") or [])
    buildings_arg = list(cmd.get("buildings") or [])
    tasks_arg = list(cmd.get("tasks") or [])
    cells_arg = _hex_footprint(cmd.get("cells"))
    target = str(cmd.get("target") or "")

    # 0. Simultaneous effect order (marine_reef_order, marine_project_reward_order, token)
    if kind in ("marine_reef_order", "marine_project_reward_order", "token"):
        if choice.isdigit():
            idx = int(choice)
            if 0 <= idx < len(opts):
                step(st, opts[idx])
                return True
        if choice in ("finish", "skip"):
            opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
            if opt is not None:
                step(st, opt)
                return True

    # 1. Finish / Skip (when not a specialized frame needing choice="skip" handled below)
    if choice == "finish" or (choice == "skip" and kind not in ("sponsors_extra_before", "sponsors_extra_after", "ab_snap")):
        opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
        if opt is not None:
            step(st, opt)
            return True

    # 2. act_cards / take_card / marine_take_in_range / ab_snap / ab_pick / marine_digging / ab_dig / cards_variant_clever
    if kind == "act_cards":
        if choice == "deckRemaining":
            stepped = False
            for _ in range(8):
                if st.over or not st.stack or st.stack[-1].kind != "act_cards" or st.stack[-1].player != seat:
                    break
                cur_opts = engine.legal_options(st)
                opt = next((o for o in cur_opts if o.key == ("deck",)), None)
                if opt is None:
                    break
                step(st, opt)
                stepped = True
            return stepped
        if mode == "snap" and slots_arg:
            if len(slots_arg) == 2:
                pair = tuple(sorted(int(x) for x in slots_arg))
                opt = next((o for o in opts if o.key == ("snap_two", *pair)), None)
                if opt is not None:
                    step(st, opt)
                    return True
            opt = next((o for o in opts if o.key == ("snap", int(slots_arg[0]))), None)
            if opt is not None:
                step(st, opt)
                return True
        if slots_arg:
            opt = next((o for o in opts if o.key == ("display", int(slots_arg[0]))), None)
            if opt is not None:
                step(st, opt)
                return True
        if choice == "deck" or mode == "draw" or (not slots_arg and not choice):
            opt = next((o for o in opts if o.key == ("deck",)), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "cards_variant_clever":
        if choice == "pay":
            opt = next((o for o in opts if o.key == ("pay",)), None)
        elif choice == "move" or (not choice and target):
            mv = target or choice
            opt = next((o for o in opts if o.key == ("clever", mv)), None)
        elif choice == "skip":
            opt = next((o for o in opts if o.key == ("skip",)), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True
        raise ValueError("当前无法执行卡牌4机灵选项（请检查钱币或目标行动卡）")

    if kind in ("marine_digging", "ab_dig", "map_rescue_digging"):
        if choice == "hand" and cards_arg:
            opt = next((o for o in opts if o.key == ("discard_hand", cards_arg[0])), None)
        elif choice == "display" and slots_arg:
            opt = next((o for o in opts if o.key == ("discard_display", int(slots_arg[0]))), None)
        elif choice == "skip":
            opt = next((o for o in opts if o.key == ("skip",)), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind in ("take_card", "marine_take_in_range"):
        if choice == "deck" or not slots_arg:
            opt = next((o for o in opts if o.key == ("deck",)), None)
            if opt is not None:
                step(st, opt)
                return True
        if slots_arg:
            opt = next((o for o in opts if o.key == ("display", int(slots_arg[0]))), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "ab_snap":
        if choice == "refill":
            opt = next((o for o in opts if o.key == ("replenish",)), None)
        elif choice == "skip" and top.data.get("can_replenish") and not top.data.get("_ui_skip_replenish"):
            # Skip replenishing UI prompt only without mutating engine `can_replenish`
            # (keeps `engine.legal_options` 100% bit-exact with Rust `ParityEnv`).
            top.data["_ui_skip_replenish"] = True
            return True
        elif choice == "skip":
            opt = next((o for o in opts if o.key[0] in ("skip", "done")), None)
        elif slots_arg:
            opt = next((o for o in opts if o.key == ("take", int(slots_arg[0]))), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind == "ab_pick":
        if cards_arg:
            for cid in cards_arg:
                if st.over or not st.stack or st.stack[-1].kind != "ab_pick" or st.stack[-1].player != seat:
                    break
                cur_opts = engine.legal_options(st)
                opt = next((o for o in cur_opts if o.key == ("pick", cid)), None)
                if opt is None:
                    return False
                step(st, opt)
            return True

    if kind == "ab_resist":
        cid = cards_arg[0] if cards_arg else choice
        if cid:
            opt = next((o for o in opts if o.key == ("keep", cid)), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "ab_project":
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
        else:
            want_p = choice or (cards_arg[0] if cards_arg else "")
            opt = next((o for o in opts if o.key == ("take", want_p)), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "map_store_card":
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
        elif cards_arg:
            opt = next((o for o in opts if o.key == ("store_card", cards_arg[0])), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_shark_attack":
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
        elif cards_arg:
            opt = next((o for o in opts if o.key[0] == "shark_attack" and sorted(o.key[1:]) == sorted(cards_arg)), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind == "map_continent_reward":
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
        elif target and choice:
            opt = next((o for o in opts if o.key == ("claim_continent", target, choice)), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind == "map_rescue_animal":
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
        else:
            cid_r = choice or (cards_arg[0] if cards_arg else "")
            opt = next((o for o in opts if o.key == ("rescue", cid_r)), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "ab_hunter":
        if cards_arg:
            opt = next((o for o in opts if o.key == ("take", cards_arg[0])), None)
        else:
            opt = next((o for o in opts if o.key[0] in ("skip", "done")), None)
        if opt is not None:
            step(st, opt)
            return True

    # 3. act_build / free_build / sponsor_building
    if kind in ("act_build", "free_build", "sponsor_building"):
        if choice == "extraBuilding" and buildings_arg:
            b = buildings_arg[0]
            bkind = _norm_cmd_building_kind(str(b.get("kind") or ""))
            bfp = _hex_footprint(b.get("cells"))
            opt = next(
                (
                    o for o in opts
                    if o.key[0] == "build_extra" and len(o.key) >= 4
                    and (bkind == "" or _norm_cmd_building_kind(str(o.key[1])) == bkind)
                    and tuple(sorted(o.key[3])) == bfp
                ),
                None,
            )
            if opt is not None:
                step(st, opt)
                return True
        if kind == "act_build" and target and cells_arg:
            t_kind = _norm_cmd_building_kind(target.split(":", 1)[0])
            opt = next(
                (
                    o for o in opts
                    if o.key[0] == "engineer" and len(o.key) >= 4
                    and _norm_cmd_building_kind(str(o.key[1])) == t_kind
                    and tuple(sorted(o.key[3])) == cells_arg
                ),
                None,
            )
            if opt is not None:
                step(st, opt)
                return True
        if buildings_arg:
            b = buildings_arg[0]
            bkind = _norm_cmd_building_kind(str(b.get("kind") or ""))
            bfp = _hex_footprint(b.get("cells"))
            opt = next(
                (
                    o for o in opts
                    if len(o.key) >= 4
                    and o.key[0] in ("build", "place", "engineer")
                    and (bkind == "" or _norm_cmd_building_kind(str(o.key[1])) == bkind)
                    and tuple(sorted(o.key[3])) == bfp
                ),
                None,
            )
            if opt is not None:
                step(st, opt)
                return True
        if cells_arg:
            bkind = _norm_cmd_building_kind(target.split(":", 1)[0]) if target else ""
            opt = next(
                (
                    o for o in opts
                    if (o.key[0] == "place" and len(o.key) == 2 and tuple(sorted(o.key[1])) == cells_arg)
                    or (o.key[0] == "sponsor_building" and tuple(sorted(o.key[1])) == cells_arg)
                    or (o.key[0] in ("build", "place", "engineer") and len(o.key) >= 4
                        and (not bkind or _norm_cmd_building_kind(str(o.key[1])) == bkind)
                        and tuple(sorted(o.key[3])) == cells_arg)
                ),
                None,
            )
            if opt is not None:
                step(st, opt)
                return True
        if buildings_arg or cells_arg:
            raise ValueError("该建造位置或建筑不合法（请检查边缘/已有建筑连通、地形及费用/建造II限制）")

    # 4. act_animals / marine_animals_reputation / marine_hunter_proof / marine_mark
    if kind == "act_animals":
        if top.data.get("phase") == "take":
            if cards_arg:
                want_cid = cards_arg[0]
                opt = next(
                    (
                        o for o in opts
                        if o.key[0] == "take_small" and isinstance(o.key[1], int)
                        and 0 <= o.key[1] < len(st.display) and str(st.display[o.key[1]]) == want_cid
                    ),
                    None,
                )
                if opt is not None:
                    step(st, opt)
                    return True
            if slots_arg:
                opt = next((o for o in opts if o.key == ("take_small", int(slots_arg[0]))), None)
                if opt is not None:
                    step(st, opt)
                    return True
        if cards_arg:
            opt = _match_animal_option(opts, st, cmd, cards_arg[0])
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError(f"当前无法打出动物 {cards_arg[0]}（请检查前置条件、费用、饲养区尺寸/地形或已选修正项）")
        if not cards_arg:
            opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError("本次动物行动尚未打出动物，无法直接结束出牌")

    if kind == "marine_animals_reputation":
        opt = next((o for o in opts if o.key == (("reputation",) if choice == "gain" else ("skip",))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_hunter_proof":
        opt = next((o for o in opts if o.key == (("reveal",) if choice == "reveal" else ("skip",))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_mark":
        if slots_arg:
            opt = next((o for o in opts if o.key == ("mark", int(slots_arg[0]))), None)
        elif choice == "skip":
            opt = next((o for o in opts if o.key == ("skip",)), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    # 5. sponsors_mode / sponsors_extra_before / sponsors_extra_after / act_sponsors / paid_sponsor
    if kind == "sponsors_mode":
        want = ("sponsor_money_mode",) if mode == "money" else ("sponsor_play_mode",)
        opt = next((o for o in opts if o.key == want), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind in ("sponsors_extra_before", "sponsors_extra_after"):
        auto_money = (kind == "sponsors_extra_before") and bool(top.data.get("_ui_auto_money"))

        def _maybe_auto_break() -> None:
            if auto_money and not st.over and st.stack and st.stack[-1].kind == "act_sponsors" and st.stack[-1].player == seat:
                brk = next((o for o in engine.legal_options(st) if o.key == ("break",)), None)
                if brk is not None:
                    step(st, brk)

        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
            if opt is not None:
                step(st, opt)
                _maybe_auto_break()
                return True
        variant = int(top.data.get("variant", 0))
        if variant == 1:
            ex_map = {
                "xToMoney": ("x_for_money",),
                "moneyToX": ("money_for_x",),
                "xToReputation": ("x_for_reputation",),
                "moneyToReputation": ("money_for_reputation",),
            }
            want = ex_map.get(choice)
            opt = next((o for o in opts if o.key == want), None) if want else None
            if opt is not None:
                step(st, opt)
                _maybe_auto_break()
                return True
        elif variant == 3 and discard_arg:
            disc = discard_arg[0]
            want_verb = "sponsor_discard_coupon" if choice == "discount" else "sponsor_discard_money"
            opt = next((o for o in opts if o.key == (want_verb, disc)), None)
            if opt is not None:
                step(st, opt)
                _maybe_auto_break()
                return True
        elif variant == 4 and discard_arg:
            disc = discard_arg[0]
            if cards_arg:
                opt = next((o for o in opts if o.key == ("sponsor_discard_play", disc, cards_arg[0])), None)
                if opt is not None:
                    step(st, opt)
                    _apply_sponsor_building_if_present(st, seat, cmd, step=step)
                    _maybe_auto_break()
                    return True
            elif slots_arg:
                opt = next((o for o in opts if o.key == ("sponsor_discard_snap", disc, int(slots_arg[0]))), None)
                if opt is not None:
                    step(st, opt)
                    _maybe_auto_break()
                    return True
            else:
                opt = next((o for o in opts if o.key == ("sponsor_discard_snap", disc)), None)
                if opt is not None:
                    step(st, opt)
                    _maybe_auto_break()
                    return True
        raise ValueError("当前不满足该赞助商变体额外效果的执行条件（请检查钱币、X 标记、手牌或展示区目标）")

    if kind == "act_sponsors":
        if mode == "money":
            opt = next((o for o in opts if o.key == ("break",)), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError("当前不可切换到赞助商收入分支")
        if cards_arg:
            cid = cards_arg[0]
            use_disc = bool(cmd.get("sponsorDiscount"))
            def _matches_sp(o: S.Option) -> bool:
                has_disc = len(o.key) > 2 and o.key[2] == "sponsor_discount"
                return has_disc == use_disc
            opt = next((o for o in opts if o.key[0] == "play" and str(o.key[1]) == cid and _matches_sp(o)), None)
            if opt is None and cid in st.display:
                si = st.display.index(cid)
                opt = next((o for o in opts if o.key[0] == "play_display" and o.key[1] == si and _matches_sp(o)), None)
            if opt is not None:
                step(st, opt)
                _apply_sponsor_building_if_present(st, seat, cmd, step=step)
                return True
            raise ValueError(f"当前无法打出赞助商 {cid}（请检查前置条件、剩余等级预算、槽位费或独有建筑位置）")
        if not cards_arg and not mode:
            opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError("本次赞助商行动尚未打出牌，请先打出赞助商或改选赞助商收入")

    if kind == "paid_sponsor":
        if cards_arg:
            opt = next((o for o in opts if o.key == ("play", cards_arg[0])), None)
            if opt is not None:
                step(st, opt)
                _apply_sponsor_building_if_present(st, seat, cmd, step=step)
                return True
            raise ValueError(f"当前无法按等级付钱打出赞助商 {cards_arg[0]}（请检查前置条件、钱币余额或独有建筑位置）")

    # 6. act_association
    if kind == "act_association":
        if choice == "takeCard":
            opt = next((o for o in opts if o.key == ("take_card_instead",)), None)
            if opt is not None:
                step(st, opt)
                return True
        if choice == "determination":
            opt = next((o for o in opts if o.key == ("determination",)), None)
            if opt is not None:
                step(st, opt)
                return True
        if choice == "donate" or cmd.get("donate"):
            opt = next((o for o in opts if o.key == ("donate",)), None)
            if opt is not None:
                step(st, opt)
                return True
        if tasks_arg:
            t = tasks_arg[0]
            tkind = str(t.get("kind") or "")
            ttarget = str(t.get("target") or "")
            extra_w = int(t.get("extraWorkers") or 0)
            use_bonus = str(cmd.get("useBonus") or "")
            spend_tokens = set(str(x) for x in (cmd.get("spendCardTokens") or []))
            def _strip_extra(k: tuple) -> tuple:
                if len(k) >= 3 and k[-2] == "extra_workers":
                    return k[:-2], int(k[-1])
                return k, 0
            opt = None
            if tkind == "reputation":
                opt = next((o for o in opts if _strip_extra(o.key)[0] == ("reputation",) and _strip_extra(o.key)[1] == extra_w), None)
            elif tkind in ("partner", "partner_zoo"):
                opt = next((o for o in opts if _strip_extra(o.key)[0] == ("partner_zoo", ttarget) and _strip_extra(o.key)[1] == extra_w), None)
            elif tkind == "university":
                ut = GO_TO_PY_UNIVERSITY.get(ttarget, ttarget)
                opt = next((o for o in opts if _strip_extra(o.key)[0] == ("university", ut) and _strip_extra(o.key)[1] == extra_w), None)
            elif tkind == "hire":
                opt = next((o for o in opts if _strip_extra(o.key)[0][0] == "hire_worker" and _strip_extra(o.key)[1] == extra_w), None)
            elif tkind == "project":
                tier_pos = int(t.get("tier", 0)) + 1
                animal = str(t.get("animal") or "")
                want_encs = [int(x) - 1 for x in (cmd.get("enclosures") or ())]
                want_alloc = list(_norm_alloc_pairs(cmd.get("sourceAllocation")) or ())
                def _match_proj(o: S.Option) -> bool:
                    base, ew = _strip_extra(o.key)
                    if ew != extra_w:
                        return False
                    if base[0] not in ("support", "release", "play_project", "play_release", "play_project_display", "play_release_display"):
                        return False
                    pid_ok = str(base[1]) == ttarget
                    if not pid_ok and base[0].endswith("_display") and isinstance(base[1], int) and 0 <= base[1] < len(st.display):
                        pid_ok = str(st.display[base[1]]) == ttarget
                    if not pid_ok or int(base[2]) != tier_pos:
                        return False
                    is_rel = base[0] in ("release", "play_release", "play_release_display")
                    if is_rel and animal and (len(base) < 5 or str(base[4]) != animal):
                        return False
                    extra_flags = set(str(x) for x in base[4:])
                    if use_bonus and use_bonus not in extra_flags:
                        return False
                    if spend_tokens and not all(f"token:{tk}" in extra_flags or tk in extra_flags for tk in spend_tokens):
                        return False
                    return True
                cand_opts = [o for o in opts if _match_proj(o)]
                if cand_opts and (want_encs or want_alloc):
                    def _match_rel_src(o: S.Option) -> bool:
                        base, _ = _strip_extra(o.key)
                        if len(base) < 6 or not isinstance(base[5], tuple) or len(base[5]) < 2:
                            return True
                        ord_bid, alloc = base[5][0], base[5][1]
                        if want_encs and (ord_bid is None or int(ord_bid) not in want_encs):
                            return False
                        if want_alloc and sorted((int(k), int(v)) for k, v in alloc) != want_alloc:
                            return False
                        return True
                    filtered = [o for o in cand_opts if _match_rel_src(o)]
                    if filtered:
                        cand_opts = filtered
                if cand_opts:
                    by_tok: dict[int, S.Option] = {}
                    for o in cand_opts:
                        base, _ = _strip_extra(o.key)
                        tok_i = int(base[3])
                        if tok_i not in by_tok:
                            by_tok[tok_i] = o
                    non_neg_toks = [tk for tk in by_tok if tk >= 0]
                    if len(non_neg_toks) >= 2:
                        cubes: list[str] = []
                        opt_map: dict[str, Any] = {}
                        for tk in non_neg_toks:
                            cid_cube = _project_cube_id(st, seat, tk)
                            if cid_cube in opt_map:
                                cid_cube = f"{cid_cube}#{tk}"
                            cubes.append(cid_cube)
                            opt_map[cid_cube] = _json_safe(by_tok[tk].key)
                        S.push(st, "py_project_cube", seat, source=ttarget, cubes=cubes, options_by_cube=opt_map)
                        return True
                    opt = cand_opts[0]
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError("该协会任务当前不可执行（请检查剩余强度、可用事务员数量、重复任务限制或项目条件）")
        if not tasks_arg and not cmd.get("donate"):
            opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError("当前必须先完成至少一项协会任务后才能结束协会行动")

    # 7. upgrade / upgrade_or_worker / conservation_tile / discard_final / discard_hand / sell / misc effects
    if kind in ("upgrade", "upgrade_or_worker"):
        if choice == "worker":
            opt = next((o for o in opts if o.key == ("worker",)), None)
        else:
            want_act = target or choice
            opt = next((o for o in opts if o.key == ("upgrade", want_act)), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "conservation_tile":
        want_tile = GO_TO_PY_TILE.get(choice, choice)
        opt = next((o for o in opts if str(o.key[-1]) == want_tile), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "discard_final":
        want_id = choice or (cards_arg[0] if cards_arg else "")
        opt = next((o for o in opts if str(o.key[-1]) == want_id), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "discard_hand":
        if cards_arg:
            for cid in cards_arg:
                if not st.stack or st.stack[-1].kind != "discard_hand" or st.stack[-1].player != seat:
                    break
                cur_opts = engine.legal_options(st)
                opt = next((o for o in cur_opts if cid in o.key[1:] or o.key == ("discard", cid)), None)
                if opt is None:
                    return False
                step(st, opt)
            return True

    if kind == "sell":
        if cards_arg:
            opt = next((o for o in opts if o.key == ("sell", cards_arg[0])), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind in ("ab_sun", "ab_pouch"):
        if cards_arg:
            want_verb = "sell" if kind == "ab_sun" else "tuck"
            for cid in cards_arg:
                if st.over or not st.stack or st.stack[-1].kind != kind or st.stack[-1].player != seat:
                    break
                cur_opts = engine.legal_options(st)
                opt = next((o for o in cur_opts if o.key == (want_verb, cid)), None)
                if opt is None:
                    raise ValueError(f"当前不可选择手牌 {cid}")
                step(st, opt)
            if not st.over and st.stack and st.stack[-1].kind == kind and st.stack[-1].player == seat:
                done_opt = next((o for o in engine.legal_options(st) if o.key[0] in ("done", "skip")), None)
                if done_opt is not None:
                    step(st, done_opt)
            return True
        if choice in ("finish", "skip") or not cards_arg:
            opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind in ("marine_pouch", "marine_glide", "marine_adapt"):
        if cards_arg:
            opt = next((o for o in opts if len(o.key) >= 2 and sorted(o.key[1:]) == sorted(cards_arg)), None)
            if opt is None:
                opt = next((o for o in opts if len(o.key) >= 2 and cards_arg[0] in o.key[1:]), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError(f"当前不可选择手牌/终局卡 {cards_arg}")
        if choice in ("finish", "skip") or not cards_arg:
            opt = next((o for o in opts if o.key[0] in ("done", "skip") or len(o.key) == 1), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError("当前窗口必须选择规定数量的卡牌，不能跳过")

    if kind == "move_animals":
        if choice in ("finish", "skip"):
            opt = next((o for o in opts if o.key[0] in ("done", "skip")), None)
            if opt is not None:
                step(st, opt)
                return True
        if cards_arg:
            opt = next((o for o in opts if o.key == ("move", cards_arg[0])), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "move_aquarium":
        if choice in ("finish", "skip"):
            opt = next((o for o in opts if o.key[0] in ("skip", "done")), None)
            if opt is not None:
                step(st, opt)
                return True
        if cards_arg:
            cid_m = cards_arg[0]
            want_target = list(_norm_alloc_pairs(cmd.get("allocation")) or ())
            want_encs = [int(x) - 1 for x in (cmd.get("enclosures") or ())]
            want_src_alloc = list(_norm_alloc_pairs(cmd.get("sourceAllocation")) or ())
            cands = [o for o in opts if o.key[0] == "migrate_aquarium" and str(o.key[1]) == cid_m]
            if cands and want_target:
                exact_t = [
                    o for o in cands
                    if len(o.key) >= 4 and sorted((int(b), int(n)) for b, n in o.key[3]) == want_target
                ]
                if exact_t:
                    cands = exact_t
            if cands and want_encs:
                exact_e = [o for o in cands if len(o.key) >= 5 and int(o.key[4]) in want_encs]
                if exact_e:
                    cands = exact_e
            if cands and want_src_alloc:
                exact_sa = [
                    o for o in cands
                    if len(o.key) >= 3 and sorted((int(b), int(n)) for b, n in o.key[2]) == want_src_alloc
                ]
                if exact_sa:
                    cands = exact_sa
            if cands:
                step(st, cands[0])
                return True

    if kind == "marine_reconstruct_lift":
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
            if opt is not None:
                step(st, opt)
                return True
        if choice == "relocate" and cmd.get("relocations"):
            rels = list(cmd.get("relocations") or ())
            zoo = st.players[seat].zoo
            for rel in rels:
                bid = int(rel.get("building") or 0) - 1
                cur_opts = engine.legal_options(st)
                lopt = next(
                    (o for o in cur_opts if o.key[0] == "lift" and zoo.cell_owner.get(o.key[1][0]) == bid),
                    None,
                )
                if lopt is None:
                    raise ValueError(f"建筑 #{bid + 1} 当前无法选中搬迁")
                step(st, lopt)
            r_opt = next((o for o in engine.legal_options(st) if o.key == ("relocate_selected",)), None)
            if r_opt is None:
                raise ValueError("请至少选择一栋建筑再开始搬迁")
            step(st, r_opt)
            pending_moves = [(int(rel.get("building") or 0) - 1, _hex_footprint(rel.get("cells"))) for rel in rels]
            while pending_moves:
                cur_opts = engine.legal_options(st)
                placed_idx = -1
                for idx_m, (bid, fp) in enumerate(pending_moves):
                    p_opt = next(
                        (o for o in cur_opts if o.key[0] == "relocate_building" and int(o.key[1]) == bid and tuple(sorted(o.key[2])) == fp),
                        None,
                    )
                    if p_opt is not None:
                        step(st, p_opt)
                        placed_idx = idx_m
                        break
                if placed_idx < 0:
                    raise ValueError("重建位置不合法（请检查地形、道路连通、建造II及形状旋转规则）")
                pending_moves.pop(placed_idx)
            return True

    if kind == "marine_reconstruct_place":
        if choice == "skip":
            opt = next((o for o in opts if o.key == ("cancel_relocation",)), None)
            if opt is not None:
                step(st, opt)
                return True
        if cmd.get("relocations"):
            pending_moves = [
                (int(rel.get("building") or 0) - 1, _hex_footprint(rel.get("cells")))
                for rel in (cmd.get("relocations") or ())
            ]
            placed_any = False
            while pending_moves:
                cur_opts = engine.legal_options(st)
                placed_idx = -1
                for idx_m, (bid, fp) in enumerate(pending_moves):
                    p_opt = next(
                        (o for o in cur_opts if o.key[0] == "relocate_building" and int(o.key[1]) == bid and tuple(sorted(o.key[2])) == fp),
                        None,
                    )
                    if p_opt is not None:
                        step(st, p_opt)
                        placed_idx = idx_m
                        placed_any = True
                        break
                if placed_idx < 0:
                    break
                pending_moves.pop(placed_idx)
            if placed_any and not pending_moves:
                return True
            raise ValueError("重建位置不合法（请检查地形、道路连通、建造II及形状旋转规则）")

    if kind == "okapi_stable":
        if choice == "skip":
            opt = next((o for o in opts if o.key == ("no",)), None)
            if opt is not None:
                step(st, opt)
                return True
        if cards_arg:
            yes_opt = next((o for o in opts if o.key == ("yes",)), None)
            if yes_opt is None:
                raise ValueError("当前不可触发霍加狓厩舍赞助商效果")
            step(st, yes_opt)
            if not _apply_subframe_once(st, seat, cmd, step=step):
                raise ValueError(f"当前无法支付等级钱币打出赞助商 {cards_arg[0]}")
            return True

    if kind == "clever":
        cl_act = target or choice
        if cl_act:
            opt = next((o for o in opts if o.key == ("clever", cl_act)), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError(f"当前无法将 {_ACTION_NAMES.get(cl_act, cl_act)} 移动到强度 1（可能已在第 1 位）")

    if kind == "place_multiplier":
        pm_act = target or choice
        if pm_act:
            opt = next((o for o in opts if o.key == ("multiplier", pm_act)), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError(f"当前无法将双重标记放到 {_ACTION_NAMES.get(pm_act, pm_act)} 行动卡")

    if kind == "gain_partner_zoo":
        pz_val = choice or target
        if pz_val:
            opt = next((o for o in opts if o.key == ("partner_zoo", pz_val)), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError(f"当前不可领取合作动物园 {pz_val}")

    if kind == "gain_university":
        uv_val = choice or target
        if uv_val:
            ut = GO_TO_PY_UNIVERSITY.get(uv_val, uv_val)
            opt = next((o for o in opts if o.key == ("university", ut)), None)
            if opt is not None:
                step(st, opt)
                return True
            raise ValueError(f"当前不可领取大学 {uv_val}")

    if kind == "extra_action":
        if cmd.get("action"):
            act = str(cmd["action"])
            if mode == "x":
                opt = next((o for o in opts if o.key == ("xtoken", act)), None)
            else:
                boost = int(cmd.get("boost") or 0)
                dboost = str(cmd.get("discardBoost") or "")
                if dboost:
                    opt = next((o for o in opts if o.key in (("act", act, boost, dboost), ("act", act, boost, "discard", dboost))), None)
                else:
                    opt = next((o for o in opts if o.key == ("act", act, boost)), None)
            if opt is not None:
                step(st, opt)
                if act == "sponsors" and not st.over and st.stack and st.stack[-1].player == seat:
                    if st.stack[-1].kind == "sponsors_mode":
                        sm_opts = engine.legal_options(st)
                        want_sm = ("sponsor_money_mode",) if mode == "money" else ("sponsor_play_mode",)
                        sm_opt = next((o for o in sm_opts if o.key == want_sm), None)
                        if sm_opt is None:
                            raise ValueError("当前没有可打出的赞助商牌，请选择获取钱币或跳过")
                        step(st, sm_opt)
                    if mode == "money" and not st.over and st.stack and st.stack[-1].kind == "sponsors_extra_before" and st.stack[-1].player == seat:
                        st.stack[-1].data["_ui_auto_money"] = True
                    if mode == "money" and not st.over and st.stack and st.stack[-1].kind == "act_sponsors" and st.stack[-1].player == seat:
                        _apply_subframe_once(st, seat, cmd, step=step)
                if mode == "snap" and slots_arg and not st.over and st.stack and st.stack[-1].kind == "act_cards" and st.stack[-1].player == seat:
                    _apply_subframe_once(st, seat, cmd, step=step)
                return True
            act_zh = _ACTION_NAMES.get(act, act)
            if mode == "x":
                raise ValueError(f"当前无法对 {act_zh} 执行追加取 X（可能已持有 5 枚 X）")
            raise ValueError(f"当前无法追加执行 {act_zh} 行动（请检查强度、X 增强或该行动执行条件）")

    if kind == "marine_return_worker":
        rt_raw = target or choice
        rt_task = "partner_zoo" if rt_raw == "partner" else rt_raw
        if rt_task:
            opt = next((o for o in opts if o.key == ("return_worker", rt_task)), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "marine_trade":
        tmap = {"xForMoney": ("x_for_money",), "moneyForX": ("money_for_x",)}
        want = tmap.get(choice)
        if want:
            opt = next((o for o in opts if o.key == want), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "marine_sawing" and cmd.get("enclosures"):
        bid = int(cmd["enclosures"][0]) - 1
        b = st.players[seat].zoo.buildings[bid] if 0 <= bid < len(st.players[seat].zoo.buildings) else None
        if b is not None:
            fp = tuple(sorted(b.cells))
            opt = next((o for o in opts if o.key[0] == "sawing" and tuple(sorted(o.key[1])) == fp), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind in ("marine_scuba", "marine_sponsor_pets") and cards_arg:
        opt = next((o for o in opts if o.key == ("take", cards_arg[0])), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind in ("marine_sponsor_waza", "waza_kind") and choice:
        opt = next((o for o in opts if o.key == ("kind", choice)), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_university_search" and choice:
        opt = next((o for o in opts if (o.key[0] == "search" if choice == "search" else o.key[0] == "skip")), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_symbiosis" and choice and ":" in choice:
        cid, idx_s = choice.split(":", 1)
        if idx_s.isdigit():
            opt = next((o for o in opts if o.key == ("copy", cid, int(idx_s))), None)
            if opt is not None:
                step(st, opt)
                return True

    if kind == "marine_sponsor_donate" and choice:
        opt = next((o for o in opts if o.key == (("donate",) if choice == "donate" else ("skip",))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_sponsor_expedition":
        if choice == "discard" and cards_arg:
            opt = next((o for o in opts if o.key in (("discard_person", cards_arg[0]), ("discard", cards_arg[0]))), None)
        elif choice in ("diving", "dive"):
            opt = next((o for o in opts if o.key in (("dive",), ("diving",))), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_glide_reward" and choice in ("reputation", "appeal", "kiosk"):
        opt = next((o for o in opts if o.key == (choice,)), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "ab_pilfer" and choice in ("money", "card"):
        opt = next((o for o in opts if o.key == (choice,)), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "marine_sponsor_expand" and cmd.get("enclosures") and cells_arg:
        bid = int(cmd["enclosures"][0]) - 1
        cell = cells_arg[0]
        opt = next((o for o in opts if o.key == ("expand_enclosure", bid, (cell,))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "archaeologist_bonus" and choice and "," in choice:
        q_s, r_s = choice.split(",", 1)
        opt = next((o for o in opts if o.key == ("copy_uncovered_bonus", ((int(q_s), int(r_s)),))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "ab_boost" and choice in ("1", "5"):
        opt = next((o for o in opts if o.key == ("boost", int(choice))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "ab_pilfer_pick" and choice.isdigit():
        opt = next((o for o in opts if o.key == ("target", int(choice))), None)
        if opt is not None:
            step(st, opt)
            return True

    if kind == "ab_hypnosis_pick" and choice:
        if choice == "skip":
            opt = next((o for o in opts if o.key[0] == "skip"), None)
        elif choice.isdigit():
            opt = next((o for o in opts if o.key == ("target", int(choice))), None)
        else:
            opt = None
        if opt is not None:
            step(st, opt)
            return True

    if kind == "multiplier_repeat":
        if choice in ("finish", "skip"):
            opt = next((o for o in opts if o.key == ("skip",)), None)
            if opt is not None:
                step(st, opt)
                return True
        act_r = str(st.turn.get("action") or "")
        if st.ruleset == "marine" and not st.turn.get("xtoken"):
            boost = int(cmd.get("boost") or 0)
            dboost = str(cmd.get("discardBoost") or "")
            if dboost:
                opt = next((o for o in opts if o.key in (("act", act_r, boost, dboost), ("act", act_r, boost, "discard", dboost))), None)
            else:
                opt = next((o for o in opts if o.key == ("act", act_r, boost)), None)
        else:
            opt = next((o for o in opts if o.key == ("repeat",)), None)
        if opt is not None:
            step(st, opt)
            if act_r == "sponsors" and not st.over and st.stack and st.stack[-1].player == seat:
                if st.stack[-1].kind == "sponsors_mode":
                    sm_opts = engine.legal_options(st)
                    want_sm = ("sponsor_money_mode",) if mode == "money" else ("sponsor_play_mode",)
                    sm_opt = next((o for o in sm_opts if o.key == want_sm), None)
                    if sm_opt is None:
                        raise ValueError("当前没有可打出的赞助商牌，请选择获取钱币或放弃剩余次数")
                    step(st, sm_opt)
                if mode == "money" and not st.over and st.stack and st.stack[-1].kind == "sponsors_extra_before" and st.stack[-1].player == seat:
                    st.stack[-1].data["_ui_auto_money"] = True
                if not st.over and st.stack and st.stack[-1].kind == "act_sponsors" and st.stack[-1].player == seat and mode == "money":
                    _apply_subframe_once(st, seat, cmd, step=step)
            if mode == "snap" and slots_arg and not st.over and st.stack and st.stack[-1].kind == "act_cards" and st.stack[-1].player == seat:
                _apply_subframe_once(st, seat, cmd, step=step)
            return True
        act_zh = _ACTION_NAMES.get(act_r, act_r or "行动")
        if st.turn.get("xtoken"):
            raise ValueError("已持有 5 枚 X 标记，无法继续双重取 X，请点击「放弃剩余次数，完成行动」")
        act_opts = [o for o in opts if o.key and o.key[0] == "act" and len(o.key) >= 3]
        if not act_opts:
            if act_r == "association" and st.players[seat].active_workers <= 0:
                raise ValueError("当前没有可用的协会事务员，无法再次执行协会行动（可先使用「加班」收回事务员，或点击「放弃剩余次数，完成行动」）")
            raise ValueError(f"当前场况不满足再次执行{act_zh}行动的条件（如可用事务员、钱币、饲养区或手牌不足），请点击「放弃剩余次数，完成行动」")
        min_x = min(int(o.key[2]) for o in act_opts)
        req_boost = int(cmd.get("boost") or 0)
        if req_boost < min_x:
            raise ValueError(f"当前强度不足以再次执行{act_zh}行动（至少需要投入 {min_x} 枚 X 增强），请调整 X 增强或点击「放弃剩余次数，完成行动」")
        raise ValueError(f"当前无法以所选增强参数再次执行{act_zh}行动（请检查 X 标记数量或弃牌增强，或点击「放弃剩余次数，完成行动」）")

    # Fallback direct key match if choice equals an option's sole string key
    if choice:
        opt = next((o for o in opts if len(o.key) == 1 and str(o.key[0]) == choice), None)
        if opt is not None:
            step(st, opt)
            return True

    return False


def translate_and_step(st: S.State, seat: int, cmd: dict[str, Any], *, step=engine.step) -> None:
    if st.over:
        raise ValueError("对局已结束，无法继续提交指令")
    if not st.stack:
        raise ValueError("Python 状态栈为空")

    ckind = str(cmd.get("kind") or "")
    top = st.stack[-1]

    if ckind == "returnStored" and top.player != seat:
        raise ValueError(f"当前为席位 {top.player} 回合，Python 单行动者契约不支持跨回合取回储藏卡（{top.kind}）")

    if ckind == "undo":
        raise ValueError("Python 引擎房间不支持该撤回指令")

    if ckind == "confirmTurn":
        raise ValueError("Python 引擎无需额外 confirmTurn 确认步骤")

    if top.player != seat:
        sim_frame = _simultaneous_frame_for_seat(st, seat)
        if sim_frame is not None:
            top = _bring_frame_to_top(st, sim_frame)

    if top.player != seat:
        raise ValueError(f"当前应由席位 {top.player} 操作（{top.kind}），而非席位 {seat}")

    choice_str = str(cmd.get("choice") or "")
    target_str = str(cmd.get("target") or "")
    if top.kind == "py_project_cube":
        cubes_list = list(top.data.get("cubes") or ())
        opt_map = dict(top.data.get("options_by_cube") or {})
        picked_cube = choice_str
        if picked_cube.startswith("pyopt:"):
            idx_s = picked_cube.split(":", 1)[1]
            picked_cube = cubes_list[int(idx_s)] if idx_s.isdigit() and 0 <= int(idx_s) < len(cubes_list) else ""
        if picked_cube not in opt_map:
            raise ValueError(f"请选择有效的保护项目方块，当前可选：{cubes_list}")
        want_json_key = opt_map[picked_cube]
        S.pop(st, top)
        st.cached_options = None
        real_opts = engine.legal_options(st)
        real_opt = next((o for o in real_opts if _json_safe(o.key) == want_json_key), None)
        if real_opt is None:
            raise ValueError("所选保护项目方块对应的操作已失效")
        step(st, real_opt)
        return

    opts = engine.legal_options(st)

    # Direct pyopt selection (used by Python PPO bot & Python option selector in staging controls)
    if ckind == "pyOption" or choice_str.startswith("pyopt:"):
        opt = _match_pyopt(opts, choice_str, target_str)
        if opt is None:
            raise ValueError(f"无效的 Python 选项 choice={choice_str!r} target={target_str!r}（当前窗口 {top.kind}）")
        step(st, opt)
        return

    # Action draft
    if top.kind == "action_draft":
        if ckind != "actionDraft":
            raise ValueError("当前处于海洋行动卡轮抽阶段，请提交 actionDraft 指令")
        want_cards = list(cmd.get("cards") or [])
        if st.action_draft["round"] < 3:
            if len(want_cards) != 1:
                raise ValueError("第 1/2 轮轮抽须选择 1 张行动卡")
            opt = next((o for o in opts if o.key == ("draft", want_cards[0])), None)
        else:
            if len(want_cards) != 2:
                raise ValueError("第 3 轮轮抽须保留 2 张不同类别行动卡")
            opt = next((o for o in opts if o.key[0] == "draft" and sorted(o.key[1:]) == sorted(want_cards)), None)
        if opt is None:
            raise ValueError(f"非法的轮抽选择 {want_cards}")
        step(st, opt)
        return

    # Setup keep
    if top.kind == "setup_keep":
        want_keep = sorted(str(c) for c in (cmd.get("cards") or []))
        opt = next((o for o in opts if o.key[0] == "keep" and list(o.key[1:]) == want_keep), None)
        if opt is None:
            raise ValueError(f"非法的开局留牌选择 {want_keep}")
        step(st, opt)
        return

    # UseBonus / Harbor / ReturnStored at current turn
    if ckind == "harbor":
        cards_arg = list(cmd.get("cards") or [])
        if len(cards_arg) != 1:
            raise ValueError("商业港口须指定 1 张手牌")
        opt = next((o for o in opts if o.key in (("harbor", cards_arg[0]), ("sell", cards_arg[0]))), None)
        if opt is None:
            raise ValueError(f"当前不可通过商业港口卖出 {cards_arg[0]}")
        step(st, opt)
        return

    if ckind == "returnStored":
        cards_arg = list(cmd.get("cards") or [])
        opt = next((o for o in opts if o.key[0] == "return_stored" and (not cards_arg or o.key[1] == cards_arg[0])), None)
        if opt is None:
            raise ValueError(f"当前不可取回储藏卡 {cards_arg}")
        step(st, opt)
        return

    if ckind == "useBonus":
        want = GO_TO_PY_TILE.get(choice_str, choice_str)
        if want == "extra_shift_1" and not any(st.players[seat].workers_out.values()):
            raise ValueError("当前协会板图上没有可收回的协会事务员")
        opt = next((o for o in opts if o.key == ("use_track_tile", want)), None)
        if opt is None:
            raise ValueError(f"当前不可使用奖励板块 {choice_str}")
        step(st, opt)
        return

    # Root turn action command (UI submits kind="action", Go H may submit kind="action" or kind="choice" with action!="")
    if top.kind == "turn" and (ckind == "action" or (ckind == "choice" and cmd.get("action"))):
        act = str(cmd.get("action") or "")
        mode = str(cmd.get("mode") or "")
        boost = int(cmd.get("boost") or 0)
        dboost = str(cmd.get("discardBoost") or "")
        if mode == "x":
            if dboost:
                raise ValueError("拿取 X 标记时不可同时弃牌增强")
            opt = next((o for o in opts if o.key == ("xtoken", act)), None)
            if opt is None:
                raise ValueError(f"当前无法对 {act} 执行拿取 X 标记")
            step(st, opt)
            return
        if dboost:
            opt = next((o for o in opts if o.key in (("act", act, boost, dboost), ("act", act, boost, "discard", dboost))), None)
        else:
            opt = next((o for o in opts if o.key == ("act", act, boost)), None)
        if opt is None:
            raise ValueError(f"当前无法执行行动 {act}（boost={boost}, discardBoost={dboost!r}）")
        step(st, opt)

        if act == "sponsors" and mode == "money" and st.stack and st.stack[-1].kind == "sponsors_extra_before" and st.stack[-1].player == seat:
            st.stack[-1].data["_ui_auto_money"] = True

        if act == "sponsors" and not mode and st.stack and st.stack[-1].kind == "sponsors_mode" and st.stack[-1].player == seat:
            sm_opts = engine.legal_options(st)
            play_opt = next((o for o in sm_opts if o.key == ("sponsor_play_mode",)), None)
            if play_opt is None:
                raise ValueError("当前没有可打出的赞助商牌，请选择赞助商收入分支")
            step(st, play_opt)

        # If caller supplied compound sub-action fields (e.g. build buildings, cards mode/slots,
        # sponsors mode/cards, animals cards, association tasks), apply them deterministically.
        has_payload = any([
            cmd.get("cards"),
            cmd.get("buildings"),
            cmd.get("tasks"),
            cmd.get("slots"),
            cmd.get("donate"),
            mode in ("money", "draw", "snap"),
        ])
        if act == "sponsors" and not mode and not has_payload and st.stack and st.stack[-1].kind == "act_sponsors" and st.stack[-1].player == seat:
            sp_opts = engine.legal_options(st)
            if not any(o.key[0] in ("play", "play_display") for o in sp_opts):
                raise ValueError("当前没有可打出的赞助商牌，请选择推进休息拿钱或换其他行动")
        if has_payload:
            for _ in range(8):
                if st.over or not st.stack or st.stack[-1].player != seat:
                    break
                cur_kind = st.stack[-1].kind
                if cur_kind in ("turn", "discard_hand", "discard_final", "upgrade", "upgrade_or_worker", "conservation_tile"):
                    break
                if cur_kind == "sponsors_mode":
                    if not _apply_subframe_once(st, seat, cmd, step=step):
                        break
                    continue
                if cur_kind in ("sponsors_extra_before", "sponsors_extra_after"):
                    if (cmd.get("cards") or cmd.get("discard")) and mode != "money":
                        if not _apply_subframe_once(st, seat, {"choice": "skip"}, step=step):
                            break
                        continue
                    break
                if cur_kind == "act_cards":
                    if not _apply_subframe_once(st, seat, cmd, step=step):
                        break
                    # Only take once if slots supplied, then loop only until act_cards ends or asks discard
                    continue
                if cur_kind in ("act_build", "free_build"):
                    b_list = list(cmd.get("buildings") or [])
                    if b_list:
                        sub = {**cmd, "buildings": [b_list.pop(0)]}
                        cmd = {**cmd, "buildings": b_list}
                        if not _apply_subframe_once(st, seat, sub, step=step):
                            raise ValueError(f"建造位置不合法: {sub['buildings']}")
                        continue
                    # Done placing requested buildings -> finish build frame cleanly
                    _apply_subframe_once(st, seat, {"choice": "finish"}, step=step)
                    break
                if cur_kind in ("act_animals", "act_sponsors"):
                    c_list = list(cmd.get("cards") or [])
                    if c_list:
                        sub = {**cmd, "cards": [c_list.pop(0)]}
                        cmd = {**cmd, "cards": c_list}
                        if not _apply_subframe_once(st, seat, sub, step=step):
                            raise ValueError(f"打出卡牌不合法: {sub['cards']}")
                        continue
                    if mode == "money" and cur_kind == "act_sponsors":
                        _apply_subframe_once(st, seat, cmd, step=step)
                    else:
                        _apply_subframe_once(st, seat, {"choice": "finish"}, step=step)
                    break
                if cur_kind == "act_association":
                    t_list = list(cmd.get("tasks") or [])
                    if t_list:
                        sub = {**cmd, "tasks": [t_list.pop(0)], "donate": False}
                        cmd = {**cmd, "tasks": t_list}
                        if not _apply_subframe_once(st, seat, sub, step=step):
                            raise ValueError(f"协会任务不合法: {sub['tasks']}")
                        continue
                    if cmd.get("donate"):
                        cmd = {**cmd, "donate": False}
                        if not _apply_subframe_once(st, seat, {"choice": "donate", "donate": True}, step=step):
                            break
                        continue
                    _apply_subframe_once(st, seat, {"choice": "finish"}, step=step)
                    break
                break
        return

    # Single-step choice in any non-turn pending/sub-window
    if _apply_subframe_once(st, seat, cmd, step=step):
        return

    raise ValueError(f"命令 {ckind!r} 无法在当前 Python 窗口 {top.kind!r} 执行")


def _player_flat_animal_discount(st: S.State, pp: S.Player) -> int:
    """RT-84: Compute Go `Player.Discount` (unconditional flat discount subtracted from ALL animals in
    `internal/game/card_values.go`). Standard Ark Nova discounts — Partner Zoos (-3 by continent),
    Sponsors 229 (-3 small) / 230 (-4 large), Animals 3 I (-2), and Hollywood Hills (-1) — are already
    dynamically projected by Go `projectCardValues()` from `partners`, `played`, `resolution`, and
    `enclosures` (matching `runtime/arknova/actions/animals.py:_cost`). Putting conditional discounts
    here would double-subtract them and corrupt wrong-size animal costs."""
    _ = st
    total = 0
    for cid in getattr(pp, "zoo_cards", ()) or ():
        card = cards.player_card(pp, cid)
        if not card:
            continue
        flat = card.get("flat_animal_discount")
        if isinstance(flat, int) and not isinstance(flat, bool) and flat > 0:
            total += flat
    return total


def _win_to_wsl_path(p: Path) -> str:
    resolved = p.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if drive:
        tail = resolved.as_posix().split(":", 1)[1].lstrip("/")
        return f"/mnt/{drive}/{tail}"
    return resolved.as_posix()


def _use_native_worker() -> bool:
    if os.environ.get("ARKNOVA_USE_WSL") == "1" and sys.platform == "win32":
        return False
    if os.environ.get("ARKNOVA_NATIVE_WORKER") == "1":
        return True
    if sys.platform != "win32":
        return True
    return not ROCM_ENV_SH.is_file()


def _path_for_worker(p: Path) -> str:
    return str(p.resolve()) if _use_native_worker() else _win_to_wsl_path(p)


def _resolve_worker_device(requested: str) -> str:
    forced = os.environ.get("ARKNOVA_FORCE_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda", "auto"):
        return forced
    return "cpu" if str(requested).lower() == "cpu" else "cuda"


_GPU_LOCK_PROBE_PY = """
import fcntl, json, os, sys
d = sys.argv[1]
lf = os.path.join(d, "gpu_heavy.lock")
sf = os.path.join(d, "status.json")
flock_exists = os.path.isfile(lf)
flock_held = False
if flock_exists:
    fd = os.open(lf, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    except BlockingIOError:
        flock_held = True
    finally:
        os.close(fd)
st = None
pid_alive = False
if os.path.isfile(sf):
    try:
        with open(sf, "r", encoding="utf-8") as fh:
            st = json.load(fh)
        pid = int(st.get("pid") or 0)
        if pid > 0 and os.path.isfile(f"/proc/{pid}/cmdline"):
            with open(f"/proc/{pid}/cmdline", "rb") as ch:
                pid_alive = bool(ch.read().strip())
    except Exception:
        st = None
locked = flock_held if flock_exists else pid_alive
print(json.dumps({"locked": bool(locked), "flockHeld": bool(flock_held), "pidAlive": bool(pid_alive), "status": st if locked else None}))
""".strip()

_GPU_LOCK_CACHE_LOCK = threading.Lock()
_GPU_LOCK_CACHE_AT: float = 0.0
_GPU_LOCK_CACHE_VAL: tuple[bool, dict[str, Any] | None] = (False, None)
_GPU_LOCK_TTL_SECONDS: float = 2.0


def _coop_locks_dir() -> Path:
    override = os.environ.get("ARKNOVA_COOP_LOCK_DIR", "").strip()
    if override:
        return Path(override)
    return ROOT.parents[2] / ".coop_locks"


def _evict_gpu_wsl_clients() -> int:
    """RT-75: Immediately unload all resident GPU WSL worker processes when training holds GPU lock,
    releasing 1-2 GB VRAM instead of waiting for the 30-minute idle timer."""
    evicted = 0
    gpu_clients = (
        _ARKOS20_GPU_CLIENT,
        _U22_GPU_CLIENT,
        _U19_GPU_CLIENT,
        _GEN4_GPU_CLIENT,
        _U289M_CLIENT,
        _U286M_CLIENT if (_U286M_CLIENT is not None and _U286M_CLIENT.device == "cuda") else None,
    )
    for client in gpu_clients:
        if client is not None and client.is_running():
            try:
                client.close()
                evicted += 1
            except Exception:
                pass
    return evicted


def _check_gpu_lock(*, force: bool = False) -> tuple[bool, dict[str, Any] | None]:
    """RT-24 / RT-75: Probe real WSL2 `.coop_locks/gpu_heavy.lock` kernel flock + WSL `/proc/<pid>` liveness.
    Fail-CLOSED (`gpuLocked=True`) on any probe timeout/error/non-zero exit when lock files exist, and
    immediately evict resident GPU WSL workers whenever `gpuLocked=True`."""
    global _GPU_LOCK_CACHE_AT, _GPU_LOCK_CACHE_VAL
    now = time.monotonic()
    with _GPU_LOCK_CACHE_LOCK:
        if not force and (now - _GPU_LOCK_CACHE_AT) < _GPU_LOCK_TTL_SECONDS:
            cached = _GPU_LOCK_CACHE_VAL
            if cached[0]:
                # Drop lock before evicting to avoid lock-ordering issues.
                pass
            else:
                return cached
        else:
            cached = None

    if cached is not None:
        if cached[0]:
            _evict_gpu_wsl_clients()
        return cached

    lock_dir = _coop_locks_dir()
    lock_file = lock_dir / "gpu_heavy.lock"
    status_file = lock_dir / "status.json"
    if not lock_file.is_file() and not status_file.is_file():
        res: tuple[bool, dict[str, Any] | None] = (False, None)
    else:
        fail_closed_info = {
            "owner": "unknown",
            "pid": 0,
            "desc": "gpu_lock probe failed (fail-closed)",
            "vramEstGb": 0.0,
            "startedAt": "",
            "failClosed": True,
        }
        res = (True, fail_closed_info)
        try:
            wsl_dir = _win_to_wsl_path(lock_dir)
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["wsl", "--", "/usr/bin/python3", "-c", _GPU_LOCK_PROBE_PY, wsl_dir],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4.0,
                creationflags=creationflags,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed_ok = False
                for line in reversed(proc.stdout.splitlines()):
                    s = line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        data = json.loads(s)
                        if "locked" in data:
                            parsed_ok = True
                            if bool(data.get("locked")):
                                raw_st = data.get("status") if isinstance(data.get("status"), dict) else {}
                                info = {
                                    "owner": str(raw_st.get("owner") or "unknown"),
                                    "pid": int(raw_st.get("pid") or 0),
                                    "desc": str(raw_st.get("desc") or "gpu_heavy.lock held"),
                                    "vramEstGb": float(raw_st.get("vram_est_gb") or 0.0),
                                    "startedAt": str(raw_st.get("started_at") or ""),
                                }
                                res = (True, info)
                            else:
                                res = (False, None)
                            break
                if not parsed_ok:
                    res = (True, {**fail_closed_info, "desc": "gpu_lock probe emitted no valid JSON (fail-closed)"})
            else:
                res = (True, {**fail_closed_info, "desc": f"gpu_lock probe rc={proc.returncode} (fail-closed)"})
        except Exception as exc:
            res = (True, {**fail_closed_info, "desc": f"gpu_lock probe error: {type(exc).__name__} (fail-closed)"})

    with _GPU_LOCK_CACHE_LOCK:
        _GPU_LOCK_CACHE_AT = time.monotonic()
        _GPU_LOCK_CACHE_VAL = res
    if res[0]:
        _evict_gpu_wsl_clients()
    return res


def _resolve_effective_compute(requested: Any) -> tuple[str, str, bool, dict[str, Any] | None, str | None]:
    req_norm = "cpu" if str(requested or "gpu").strip().lower() == "cpu" else "gpu"
    gpu_locked, lock_info = _check_gpu_lock()
    if req_norm == "gpu" and gpu_locked:
        return req_norm, "cpu", True, lock_info, "gpu_locked_by_training"
    return req_norm, req_norm, gpu_locked, lock_info, None


def _live_hip_graph_status(gpu_locked: bool) -> bool:
    if gpu_locked:
        return False
    if _ARKOS20_GPU_CLIENT is not None and _ARKOS20_GPU_CLIENT.is_running() and _ARKOS20_GPU_CLIENT.live_hip_graph():
        return True
    if _U22_GPU_CLIENT is not None and _U22_GPU_CLIENT.is_running() and _U22_GPU_CLIENT.live_hip_graph():
        return True
    return False


class _U286MWSLClient:
    """Lazy persistent WSL2 inference client (ROCm GPU or CPU) with idle auto-unload."""

    def __init__(
        self,
        ckpt: Path | str,
        idle_timeout: float | None = None,
        *,
        script: Path | None = None,
        device: str = "cuda",
        extra_cli_args: tuple[str, ...] = (),
        label: str = "WSL 引擎",
        wsl_ckpt: str | None = None,
        custom_pythonpath: str | None = None,
    ):
        self.wsl_ckpt = str(wsl_ckpt) if wsl_ckpt else (str(ckpt) if isinstance(ckpt, str) and ckpt.startswith("/") else None)
        self.ckpt = ckpt.resolve() if (not self.wsl_ckpt and isinstance(ckpt, Path)) else (Path(ckpt).resolve() if not self.wsl_ckpt else None)
        if idle_timeout is None:
            idle_timeout = float(os.environ.get("ARKNOVA_U286M_IDLE_SECONDS", U286M_IDLE_TIMEOUT_SECONDS))
        self.idle_timeout = max(0.0, float(idle_timeout))
        self.script = (script or WSL_U286M_SCRIPT).resolve()
        self.device = "cpu" if str(device).lower() == "cpu" else "cuda"
        self.extra_cli_args = tuple(extra_cli_args)
        self.label = label
        self.custom_pythonpath = custom_pythonpath
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._idle_timer: threading.Timer | None = None
        self._timer_gen: int = 0
        self.ready_info: dict[str, Any] = {}
        self._last_hip_graph: bool = False

    def live_hip_graph(self) -> bool:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return False
            return bool(self._last_hip_graph)

    def _cancel_idle_timer_locked(self) -> None:
        self._timer_gen += 1
        timer = self._idle_timer
        self._idle_timer = None
        if timer is not None:
            timer.cancel()

    def _schedule_idle_timer_locked(self) -> None:
        self._cancel_idle_timer_locked()
        if self.idle_timeout <= 0.0 or self._proc is None or self._proc.poll() is not None:
            return
        gen = self._timer_gen
        timer = threading.Timer(self.idle_timeout, self._on_idle_timeout, args=(gen,))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self, gen: int) -> None:
        try:
            with self._lock:
                if gen != self._timer_gen or self._proc is None:
                    return
                self._idle_timer = None
                self._close_locked()
        except Exception:
            pass

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _start_locked(self) -> None:
        self._cancel_idle_timer_locked()
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.wsl_ckpt and (self.ckpt is None or not self.ckpt.is_file()):
            raise FileNotFoundError(f"缺少模型权重: {self.ckpt}")
        if not self.script.is_file():
            raise FileNotFoundError(f"缺少搜索端脚本: {self.script}")
        from collections import deque

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        eff_device = _resolve_worker_device(self.device)
        omp_threads = "6" if eff_device == "cpu" else "1"
        if _use_native_worker():
            ckpt_str = self.wsl_ckpt if self.wsl_ckpt else str(self.ckpt)
            if not Path(ckpt_str).is_file():
                raise FileNotFoundError(f"缺少模型权重: {ckpt_str}")
            cmd_list = [
                sys.executable,
                "-u",
                str(self.script),
                "--checkpoint",
                ckpt_str,
                "--device",
                eff_device,
            ]
            if self.extra_cli_args:
                cmd_list.extend(self.extra_cli_args)
            else:
                cmd_list.extend(["--repo", str(ROOT), "--workers", "8"])
            child_env = dict(os.environ)
            child_env["ARKNOVA_FASTFORWARD"] = "0"
            child_env["OMP_NUM_THREADS"] = omp_threads
            child_env["MKL_NUM_THREADS"] = omp_threads
            child_env["OPENBLAS_NUM_THREADS"] = omp_threads
            if eff_device == "cpu":
                child_env["HIP_VISIBLE_DEVICES"] = "-1"
                child_env["CUDA_VISIBLE_DEVICES"] = ""
            if self.custom_pythonpath:
                cur_pp = child_env.get("PYTHONPATH", "")
                child_env["PYTHONPATH"] = self.custom_pythonpath + (os.pathsep + cur_pp if cur_pp else "")
            else:
                extra_pp = [str(ROOT), str(RESEARCH_ROOT), str(RS_V19_REPO_ROOT), str(RS_V19_PKG_ROOT)]
                cur_pp = child_env.get("PYTHONPATH", "")
                child_env["PYTHONPATH"] = os.pathsep.join(extra_pp + ([cur_pp] if cur_pp else []))
            proc = subprocess.Popen(
                cmd_list,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=child_env,
                creationflags=creationflags,
            )
        else:
            wsl_repo = _win_to_wsl_path(ROOT)
            wsl_script = _win_to_wsl_path(self.script)
            wsl_ckpt = self.wsl_ckpt if self.wsl_ckpt else _win_to_wsl_path(self.ckpt)  # type: ignore[arg-type]
            wsl_rocm = _win_to_wsl_path(ROCM_ENV_SH)
            prefix = f"source {shlex.quote(wsl_rocm)} && " if ROCM_ENV_SH.is_file() else ""
            if eff_device == "cpu":
                prefix += 'export HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES="" && '
            if self.extra_cli_args:
                cli_tail = " ".join(shlex.quote(a) for a in self.extra_cli_args)
            else:
                cli_tail = f"--repo {shlex.quote(wsl_repo)} --workers 8"
            py_path = self.custom_pythonpath if self.custom_pythonpath else wsl_repo
            cmd_str = (
                f"{prefix}"
                f"export ARKNOVA_FASTFORWARD=0 OMP_NUM_THREADS={omp_threads} MKL_NUM_THREADS={omp_threads} OPENBLAS_NUM_THREADS={omp_threads} && "
                f"export PYTHONPATH={shlex.quote(py_path)} && "
                f"exec {shlex.quote(WSL_PY_BIN)} -u {shlex.quote(wsl_script)} "
                f"--checkpoint {shlex.quote(wsl_ckpt)} --device {shlex.quote(eff_device)} {cli_tail}"
            )
            proc = subprocess.Popen(
                ["wsl", "--", "/bin/bash", "-c", cmd_str],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        stderr_tail: deque[str] = deque(maxlen=25)

        def _drain_stderr(stream: Any) -> None:
            try:
                for err_line in stream:
                    cleaned = err_line.replace("\x00", "").strip()
                    if cleaned:
                        stderr_tail.append(cleaned)
            except Exception:
                pass

        err_stream = getattr(proc, "stderr", None)
        err_thread: threading.Thread | None = None
        if err_stream is not None:
            err_thread = threading.Thread(target=_drain_stderr, args=(err_stream,), daemon=True)
            err_thread.start()
        assert proc.stdout is not None
        ready = False
        ready_msg: dict[str, Any] = {}
        for line in proc.stdout:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
                if msg.get("ready"):
                    ready = True
                    ready_msg = msg
                    break
            except json.JSONDecodeError:
                continue
        if not ready or proc.poll() is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            if err_thread is not None:
                err_thread.join(timeout=1.5)
            detail = next((s for s in reversed(stderr_tail) if not s.lower().startswith("wsl:")), "")
            if detail:
                raise RuntimeError(f"{self.label} 启动失败（{detail}）")
            raise RuntimeError(f"{self.label} 启动失败（未能就绪）")
        self._proc = proc
        self.ready_info = ready_msg
        self._last_hip_graph = bool(ready_msg.get("hipGraph", False))

    def ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        req_line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            self._cancel_idle_timer_locked()
            try:
                last_err: Exception | None = None
                for attempt in range(2):
                    try:
                        self._start_locked()
                        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                        self._proc.stdin.write(req_line)
                        self._proc.stdin.flush()
                        resp_line = self._proc.stdout.readline()
                        if not resp_line:
                            raise RuntimeError(f"{self.label} 进程意外退出")
                        resp = json.loads(resp_line)
                        if not resp.get("ok"):
                            raise RuntimeError(resp.get("error") or f"{self.label} 推理失败")
                        if "hipGraph" in resp and (payload.get("op") in ("ping", "macro_choose") and (payload.get("op") == "ping" or resp.get("searched"))):
                            self._last_hip_graph = bool(resp.get("hipGraph"))
                        return resp
                    except Exception as exc:
                        last_err = exc
                        self._close_locked()
                        if attempt == 1:
                            raise
                assert last_err is not None
                raise last_err
            finally:
                self._schedule_idle_timer_locked()

    def _close_locked(self) -> None:
        self._cancel_idle_timer_locked()
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()


class _U286MWSLBotAdapter:
    """Adapter presenting SearchPolicyBot-compatible interface backed by WSL U286MSearchBot."""

    def __init__(self, client: _U286MWSLClient):
        self.client = client
        self.soft_budget = 5.0

    def _query(self, state: S.State, options: list[S.Option], *, need_search: bool, preset: str) -> dict[str, Any]:
        # Strip non-essential logs/caches before cross-process pickling.
        st_wire = S.clone(state)
        st_wire.log = None
        st_wire.ledger = None
        st_wire.cached_options = None
        st_wire._cached_legal = None
        caller_keys = [o.key for o in options]
        return self.client.ask({
            "op": "choose",
            "state_b64": base64.b64encode(pickle.dumps(st_wire)).decode("ascii"),
            "caller_keys_b64": base64.b64encode(pickle.dumps(caller_keys)).decode("ascii"),
            "need_search": bool(need_search),
            "preset": preset,
        })

    def probabilities(self, state: S.State, options: list[S.Option]):
        import torch

        resp = self._query(state, options, need_search=False, preset="fast")
        probs = resp["probs"]
        val = float(resp.get("val", 0.0))
        return torch.tensor(probs, dtype=torch.float32), val

    def probabilities_batch(self, items: list[tuple[S.State, list[S.Option]]]) -> list[tuple[list[float], float]]:
        if not items:
            return []
        wire_items: list[dict[str, str]] = []
        for state, options in items:
            st_wire = S.clone(state)
            st_wire.log = None
            st_wire.ledger = None
            st_wire.cached_options = None
            st_wire._cached_legal = None
            caller_keys = [o.key for o in options]
            wire_items.append({
                "state_b64": base64.b64encode(pickle.dumps(st_wire)).decode("ascii"),
                "caller_keys_b64": base64.b64encode(pickle.dumps(caller_keys)).decode("ascii"),
            })
        try:
            resp = self.client.ask({"op": "batch_choose", "items": wire_items})
            res_list = resp.get("results")
            if isinstance(res_list, list) and len(res_list) == len(items):
                return [
                    ([float(x) for x in r.get("probs") or []], float(r.get("val", 0.0)))
                    for r in res_list
                ]
        except Exception:
            pass
        out: list[tuple[list[float], float]] = []
        for state, options in items:
            probs, val = self.probabilities(state, options)
            out.append(([float(x) for x in probs.tolist()], float(val)))
        return out

    def search_probabilities(self, state: S.State, options: list[S.Option]):
        import torch

        preset = "fast" if float(getattr(self, "soft_budget", 5.0)) <= 2.0 else "strong_30s"
        resp = self._query(state, options, need_search=True, preset=preset)
        if "probs" in resp:
            probs = [float(x) for x in resp["probs"]]
        else:
            probs = [1.0 / max(1, len(options))] * len(options)
        chosen_key = pickle.loads(base64.b64decode(resp["chosen_key_b64"]))
        best_idx = next((i for i, o in enumerate(options) if o.key == chosen_key), 0)
        probs[best_idx] = max(probs) + 1.0
        z = sum(probs) or 1.0
        return torch.tensor([x / z for x in probs], dtype=torch.float32), float(resp.get("val", 0.0))


def _canonical_rust_history(
    raw_steps: list[tuple[str, int, str]],
    *,
    query_seat: int | None = None,
    n_players: int = 2,
) -> list[str]:
    """Order simultaneous draft/setup/discard steps into canonical (0 -> 1 -> ... -> n-1) Rust order."""
    sim_tags = ("action_draft:", "setup_keep", "discard_hand", "discard_final")
    ordered: list[str] = []
    i = 0
    n = len(raw_steps)
    while i < n:
        ftag, fseat, fkey = raw_steps[i]
        if ftag.startswith(sim_tags):
            group: list[tuple[int, str]] = [(fseat, fkey)]
            j = i + 1
            while j < n and raw_steps[j][0] == ftag:
                group.append((raw_steps[j][1], raw_steps[j][2]))
                j += 1
            group.sort(key=lambda x: x[0])
            if j == n and query_seat is not None and len(group) < int(n_players):
                # Trailing incomplete simultaneous round: emit only contiguous prefix 0..query_seat-1
                # so ParityEnv stays at `to_move == query_seat` with zero leakage of higher seats.
                by_seat = {s: k for s, k in group}
                s = 0
                while s < query_seat and s in by_seat:
                    ordered.append(by_seat[s])
                    s += 1
            else:
                ordered.extend(k for _, k in group)
            i = j
        else:
            ordered.append(fkey)
            i += 1
    return ordered


_GEN4_PRESET_MAP = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "medium": "medium",
    "macrofast": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "max": "max",
    "studentt_v64": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
    "v43": "ultra",
}


class _Gen4TitanWSLBotAdapter:
    """Adapter for Arkos 1.8 (Omni 3B / Map*-Pro 1B) + Gen4_Titan (MacroSearch v4.1) on WSL2 GPU/CPU with ParityEnv sync."""

    def __init__(
        self,
        ckpt: Path,
        gpu_client: _U286MWSLClient,
        cpu_client: _U286MWSLClient,
    ):
        self.ckpt = ckpt.resolve()
        self.gpu_client = gpu_client
        self.cpu_client = cpu_client
        self.soft_budget = 5.0
        self._cpu_direct: Any = None
        self._cpu_direct_lock = threading.Lock()

    def _get_cpu_direct(self):
        if self._cpu_direct is None:
            with self._cpu_direct_lock:
                if self._cpu_direct is None:
                    tools_dir = str(Path(__file__).resolve().parent)
                    if tools_dir not in sys.path:
                        sys.path.insert(0, tools_dir)
                    from py_u1400m_adapter import _U1400MBotAdapter

                    self._cpu_direct = _U1400MBotAdapter(self.ckpt, device="cpu", use_ema=True)
        return self._cpu_direct

    def probabilities(self, state: S.State, options: list[S.Option]):
        return self._get_cpu_direct().probabilities(state, options)

    def search_probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ):
        import torch

        raw_preset = str(preset or ("low" if float(getattr(self, "soft_budget", 5.0)) <= 2.0 else "high")).strip().lower()
        norm_preset = _GEN4_PRESET_MAP.get(raw_preset, "high")
        comp_mode = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"

        if (norm_preset == "low" and comp_mode == "cpu") or room is None or "rust_steps" not in room:
            return self.probabilities(state, options)

        actor = int(state.stack[-1].player) if state.stack else 0
        history_keys = _canonical_rust_history(room["rust_steps"][-1], query_seat=actor)
        caller_keys = [json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False) for o in options]
        client = self.cpu_client if comp_mode == "cpu" else self.gpu_client
        raw_seed = int(room.get("seed") or 0)
        det_seed = (20261209 ^ ((raw_seed * 131 + len(history_keys)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        seat_maps = [
            state.map_name_for(0) if hasattr(state, "map_name_for") else "map0",
            state.map_name_for(1) if hasattr(state, "map_name_for") else "map0",
        ]
        resp = client.ask({
            "op": "choose",
            "code": str(room_code or ""),
            "seed": raw_seed,
            "checkpoint": _win_to_wsl_path(self.ckpt),
            "map_name": seat_maps[0],
            "seat_maps": seat_maps,
            "promo_packs": list(room.get("options", {}).get("promoPacks") or ()),
            "history_keys": history_keys,
            "caller_keys": caller_keys,
            "actor": actor,
            "preset": norm_preset,
            "det_seed": det_seed,
        })
        if resp.get("fallback"):
            return self.probabilities(state, options)
        probs = [float(x) for x in (resp.get("probs") or [])]
        if len(probs) != len(options):
            probs = [1.0 / max(1, len(options))] * len(options)
        chosen_idx = int(resp.get("chosen_idx", 0))
        if 0 <= chosen_idx < len(probs) and norm_preset != "low":
            probs[chosen_idx] = max(probs) + 1.0
            z = sum(probs) or 1.0
            probs = [x / z for x in probs]
        return torch.tensor(probs, dtype=torch.float32), float(resp.get("val", 0.0))


_ARKOS20_PRESET_MAP = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "greedy": "low",
    "medium": "medium",
    "light": "medium",
    "macrofast": "medium",
    "v10_light": "medium",
    "v10_light_mp": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "v43_fast": "high",
    "v10_fast": "high",
    "v10_fast_mp": "high",
    "max": "max",
    "studentt_v64": "max",
    "v43_pro": "max",
    "v10_pro": "max",
    "v10_pro_mp": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
    "v43_titan": "ultra",
    "titan": "ultra",
    "v43": "ultra",
    "v10_apex": "ultra",
    "v10_apex_mp": "ultra",
    "v10": "ultra",
}


class _Arkos20WSLBotAdapter:
    """Adapter for Arkos 2.2 (1.80B FastArkNovaV21FPNet, enc_v21) + MacroSearch v10 + V_obs v2 + ROCm HIP Graph."""

    def __init__(self, gpu_client: _U286MWSLClient, cpu_client: _U286MWSLClient):
        self.gpu_client = gpu_client
        self.cpu_client = cpu_client
        self.soft_budget = 5.0
        self.last_fallback_reason: str = ""
        self.last_fallback_model: str = ""
        self.last_eval_fallback_steps: int = 0
        self.last_eval_fallback_model: str = ""

    def _client_for(self, compute: str) -> _U286MWSLClient:
        return self.cpu_client if str(compute or "gpu").strip().lower() == "cpu" else self.gpu_client

    def _fallback_probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        compute: str = "cpu",
        reason: str = "",
        room_code: str = "",
    ):
        import torch

        if reason:
            sys.stderr.write(
                f"[Arkos20 fallback] room={room_code or '-'} actor={state.stack[-1].player if state.stack else -1} "
                f"reason={reason} -> delegating to Arkos 1.9 Universal direct Python encoder\n"
            )
            sys.stderr.flush()
        # Tier-1 safety net: Arkos 1.9 Universal 600M encodes Python `S.State` directly (ZERO ParityEnv dependency).
        try:
            u19_bot = _load_ppo_bot_from_path(ARKOS_19_UNIVERSAL_600M, compute=compute)
            probs, val = u19_bot.probabilities(state, options)
            if len(probs) == len(options):
                self.last_fallback_model = "arkos-1.9-universal-600m"
                return probs, float(val)
        except Exception as fb_exc:
            sys.stderr.write(f"[Arkos20 fallback] Arkos 1.9 fallback failed: {fb_exc} -> delegating to GreedyBot\n")
            sys.stderr.flush()
        # Tier-2 safety net: deterministic GreedyBot heuristic (NEVER blind uniform / pyopt:0).
        n = len(options)
        if n <= 1:
            self.last_fallback_model = "forced-single"
            return torch.ones((n,), dtype=torch.float32), 0.0
        try:
            from arknova.bot import GreedyBot

            rng = random.Random(f"arkos20-fb:{room_code}:{len(state.deck)}:{state.stack[-1].player if state.stack else 0}")
            choice = GreedyBot().choose(state, rng)
            best_idx = next((i for i, o in enumerate(options) if o.key == choice.key), 0)
            arr = [0.05 / max(1, n - 1)] * n
            arr[best_idx] = 0.95
            self.last_fallback_model = "python-heuristic-greedy"
            return torch.tensor(arr, dtype=torch.float32), 0.0
        except Exception:
            self.last_fallback_model = "uniform-emergency"
            return torch.full((n,), 1.0 / max(1, n), dtype=torch.float32), 0.0

    def search_detailed(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        at_seq: int | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ) -> dict[str, Any] | None:
        self.last_fallback_reason = ""
        self.last_fallback_model = ""
        if room is None or "rust_steps" not in room:
            self.last_fallback_reason = "missing room/rust_steps history"
            return None
        rust_steps_list = room["rust_steps"]
        seq_idx = (len(rust_steps_list) - 1) if at_seq is None else int(at_seq)
        if seq_idx < 0 or seq_idx >= len(rust_steps_list):
            self.last_fallback_reason = f"atSeq {seq_idx} out of range"
            return None
        raw_preset = str(preset or "high").strip().lower()
        norm_preset = _ARKOS20_PRESET_MAP.get(raw_preset, "high")
        comp_mode = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"
        actor = int(state.stack[-1].player) if state.stack else 0
        # RT-88 (EXTRA-8): Short-circuit single-remaining Oracle auto-resolved UI confirmation frames
        # (where Rust ParityEnv has already auto-advanced to the next frame) with deterministic 1.0
        # confirmation prob and real V_obs evaluation, avoiding spurious caller_keys mismatch fallback.
        if state.stack and _is_oracle_auto_resolved_frame(state, state.stack[-1]):
            probs_auto, chosen_auto = _auto_resolved_confirm_probs(options)
            ev_auto = self.eval_vobs_perspective(
                state, actor, room_code=room_code, room=room, at_seq=seq_idx, compute=comp_mode, k_worlds=2
            )
            return {
                "ok": True,
                "fallback": False,
                "preset": norm_preset,
                "probs": probs_auto,
                "chosen_idx": chosen_auto,
                "val": float(ev_auto.get("val", 0.0)) if ev_auto else 0.0,
                "v_obs": ev_auto.get("v_obs") if ev_auto else None,
                "searched": False,
                "verified": False,
                "cands": [chosen_auto],
                "cand_scores": [],
                "belief_queried": False,
                "belief_applied": False,
                "belief_final_weighted_worlds": 0,
                "belief_hand_weighted_worlds": 0,
                "hipGraph": False,
                "compute": comp_mode,
                "model": "arkos-2.2-1.80b-v21fp",
                "autoResolvedFrame": str(state.stack[-1].kind),
            }
        raw_steps = rust_steps_list[seq_idx]
        history_steps = [
            [int(s), str(k), str(tag)]
            for (tag, s, k) in raw_steps
            if not str(tag).startswith("skip:")
        ]
        caller_keys = [json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False) for o in options]
        raw_seed = int(room.get("seed") or 0)
        det_seed = (20261300 ^ ((raw_seed * 131 + len(history_steps)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        seat_maps = [
            state.map_name_for(0) if hasattr(state, "map_name_for") else "map0",
            state.map_name_for(1) if hasattr(state, "map_name_for") else "map0",
        ]
        promo_packs = list(room.get("options", {}).get("promoPacks") or ())
        merge_eff = bool(getattr(state, "merge_effect_choices", False))
        client = self._client_for(comp_mode)
        resp = client.ask({
            "op": "macro_choose",
            "code": str(room_code or ""),
            "seed": raw_seed,
            "map_name": seat_maps[0],
            "seat_maps": seat_maps,
            "promo_packs": promo_packs,
            "merge_effect_choices": merge_eff,
            "history_steps": history_steps,
            "caller_keys": caller_keys,
            "actor": actor,
            "preset": norm_preset,
            "det_seed": det_seed,
        })
        if resp.get("fallback"):
            self.last_fallback_reason = str(resp.get("reason") or "ParityEnv fallback")
            return None
        resp["compute"] = comp_mode
        resp.setdefault("model", "arkos-2.2-1.80b-v21fp")
        return resp

    def eval_vobs_perspective(
        self,
        state: S.State,
        seat: int,
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        at_seq: int | None = None,
        compute: str = "gpu",
        k_worlds: int | None = None,
    ) -> dict[str, Any] | None:
        self.last_fallback_reason = ""
        self.last_fallback_model = ""
        if room is None or "rust_steps" not in room:
            self.last_fallback_reason = "missing room/rust_steps history"
            return None
        rust_steps_list = room["rust_steps"]
        idx = (len(rust_steps_list) - 1) if at_seq is None else int(at_seq)
        if idx < 0 or idx >= len(rust_steps_list):
            self.last_fallback_reason = f"atSeq {idx} out of range"
            return None
        comp_mode = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"
        raw_steps = rust_steps_list[idx]
        history_steps = [
            [int(s), str(k), str(tag)]
            for (tag, s, k) in raw_steps
            if not str(tag).startswith("skip:")
        ]
        raw_seed = int(room.get("seed") or 0)
        det_seed = (20261400 ^ ((raw_seed * 131 + len(history_steps) * 17 + int(seat)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        seat_maps = [
            state.map_name_for(0) if hasattr(state, "map_name_for") else "map0",
            state.map_name_for(1) if hasattr(state, "map_name_for") else "map0",
        ]
        promo_packs = list(room.get("options", {}).get("promoPacks") or ())
        merge_eff = bool(getattr(state, "merge_effect_choices", False))
        client = self._client_for(comp_mode)
        payload: dict[str, Any] = {
            "op": "eval_vobs_perspective",
            "code": str(room_code or ""),
            "seed": raw_seed,
            "map_name": seat_maps[0],
            "seat_maps": seat_maps,
            "promo_packs": promo_packs,
            "merge_effect_choices": merge_eff,
            "history_steps": history_steps,
            "seat": int(seat),
            "det_seed": det_seed,
        }
        if k_worlds is not None:
            payload["k_worlds"] = int(k_worlds)
        resp = client.ask(payload)
        if resp.get("fallback"):
            self.last_fallback_reason = str(resp.get("reason") or "ParityEnv eval fallback")
            return None
        resp["compute"] = comp_mode
        resp.setdefault("model", "arkos-2.2-1.80b-v21fp")
        return resp

    def probabilities(self, state: S.State, options: list[S.Option], *, room_code: str = "", room: dict[str, Any] | None = None, compute: str = "cpu"):
        import torch

        det = self.search_detailed(state, options, room_code=room_code, room=room, preset="low", compute=compute)
        if det is not None:
            probs = [float(x) for x in (det.get("probs") or [])]
            if len(probs) == len(options):
                return torch.tensor(probs, dtype=torch.float32), float(det.get("val", 0.0))
        return self._fallback_probabilities(
            state,
            options,
            compute=compute,
            reason=self.last_fallback_reason or "low-preset ParityEnv fallback",
            room_code=room_code,
        )

    def search_probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ):
        import torch

        det = self.search_detailed(state, options, room_code=room_code, room=room, preset=preset, compute=compute)
        if det is None:
            return self._fallback_probabilities(
                state,
                options,
                compute=compute,
                reason=self.last_fallback_reason or "search ParityEnv fallback",
                room_code=room_code,
            )
        probs = [float(x) for x in (det.get("probs") or [])]
        if len(probs) != len(options):
            probs = [1.0 / max(1, len(options))] * len(options)
        chosen_idx = int(det.get("chosen_idx", 0))
        norm_preset = str(det.get("preset") or "low")
        if 0 <= chosen_idx < len(probs) and norm_preset != "low":
            probs[chosen_idx] = max(probs) + 1.0
            z = sum(probs) or 1.0
            probs = [x / z for x in probs]
        return torch.tensor(probs, dtype=torch.float32), float(det.get("val", 0.0))

    def eval_room_history(
        self,
        room: dict[str, Any],
        pending_evals: list[dict[str, Any]],
        *,
        compute: str = "cpu",
    ) -> list[tuple[list[float], float]]:
        if not pending_evals:
            return []
        rust_steps = room.get("rust_steps") or []
        raw_seed = int(room.get("seed") or 0)
        st0 = room["states"][0]
        seat_maps = [
            st0.map_name_for(0) if hasattr(st0, "map_name_for") else "map0",
            st0.map_name_for(1) if hasattr(st0, "map_name_for") else "map0",
        ]
        wire_items = []
        wire_orig_indices: list[int] = []
        auto_results: dict[int, tuple[list[float], float]] = {}
        for orig_i, x in enumerate(pending_evals):
            s_idx = int(x["state_idx"])
            eval_st = x["eval_st"]
            opts = x["opts"]
            actor = int(eval_st.stack[-1].player) if eval_st.stack else 0
            if eval_st.stack and _is_oracle_auto_resolved_frame(eval_st, eval_st.stack[-1]):
                probs_auto, _ = _auto_resolved_confirm_probs(opts)
                ev_auto = self.eval_vobs_perspective(
                    eval_st, actor, room=room, at_seq=s_idx, compute=compute, k_worlds=2
                )
                auto_results[orig_i] = (probs_auto, float(ev_auto.get("val", 0.0)) if ev_auto else 0.0)
                continue
            steps_at = rust_steps[s_idx] if s_idx < len(rust_steps) else []
            hsteps = [
                [int(s), str(k), str(tag)]
                for (tag, s, k) in steps_at
                if not str(tag).startswith("skip:")
            ]
            ckeys = [json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False) for o in opts]
            wire_items.append({"history_steps": hsteps, "actor": actor, "caller_keys": ckeys})
            wire_orig_indices.append(orig_i)
        promo_packs = list(room.get("options", {}).get("promoPacks") or ())
        merge_eff = bool(getattr(st0, "merge_effect_choices", False))
        batched_by_orig: dict[int, dict[str, Any]] = {}
        if wire_items:
            client = self._client_for(compute)
            resp = client.ask({
                "op": "batch_eval_history",
                "seed": raw_seed,
                "map_name": seat_maps[0],
                "seat_maps": seat_maps,
                "promo_packs": promo_packs,
                "merge_effect_choices": merge_eff,
                "items": wire_items,
            })
            for orig_i, item in zip(wire_orig_indices, resp.get("results") or []):
                batched_by_orig[orig_i] = item
        out: list[tuple[list[float], float]] = []
        fallback_u19 = None
        self.last_eval_fallback_steps = 0
        self.last_eval_fallback_model = ""
        for orig_i, x in enumerate(pending_evals):
            if orig_i in auto_results:
                out.append(auto_results[orig_i])
                continue
            item = batched_by_orig.get(orig_i) or {}
            probs = [float(p) for p in (item.get("probs") or [])]
            if len(probs) == len(x["opts"]):
                out.append((probs, float(item.get("val", 0.0))))
            else:
                if fallback_u19 is None:
                    fallback_u19 = _load_ppo_bot_from_path(ARKOS_19_UNIVERSAL_600M, compute=compute)
                fp, fv = fallback_u19.probabilities(x["eval_st"], x["opts"])
                out.append(([float(p) for p in fp.tolist()], float(fv)))
                self.last_eval_fallback_steps += 1
                self.last_eval_fallback_model = "arkos-1.9-universal-600m"
        return out


_U19_PRESET_MAP = {
    "low": "low",
    "fast": "low",
    "none": "low",
    "greedy": "low",
    "medium": "medium",
    "light": "medium",
    "macrofast": "medium",
    "v10_light": "medium",
    "v10_light_mp": "medium",
    "high": "high",
    "standard": "high",
    "macropro": "high",
    "v43_fast": "high",
    "v10_fast": "high",
    "v10_fast_mp": "high",
    "max": "max",
    "studentt_v64": "max",
    "v43_pro": "max",
    "v10_pro": "max",
    "v10_pro_mp": "max",
    "ultra": "ultra",
    "gen4_titan": "ultra",
    "deep": "ultra",
    "v43_titan": "ultra",
    "titan": "ultra",
    "v43": "ultra",
    "v10_apex": "ultra",
    "v10_apex_mp": "ultra",
    "v10": "ultra",
}


class _U22WSLBotAdapter:
    """Adapter for Arkos 2.2 Universal 600M (`FastArkNovaV21UFPNet`, `enc_v21u`, `max_seats=4`)
    + MacroSearch `v10` (2P) / `v10-MP` (3P/4P 1-ply) + calibrated zero-leak `V_obs v2` + ROCm HIP Graph."""

    def __init__(self, gpu_client: _U286MWSLClient, cpu_client: _U286MWSLClient):
        self.gpu_client = gpu_client
        self.cpu_client = cpu_client
        self.soft_budget = 5.0
        self.last_fallback_reason: str = ""
        self.last_fallback_model: str = ""
        self.last_eval_fallback_steps: int = 0
        self.last_eval_fallback_model: str = ""

    def _client_for(self, compute: str) -> _U286MWSLClient:
        return self.cpu_client if str(compute or "gpu").strip().lower() == "cpu" else self.gpu_client

    def _fallback_probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        compute: str = "cpu",
        reason: str = "",
        room_code: str = "",
    ):
        import torch

        if reason:
            sys.stderr.write(
                f"[Arkos22-Universal fallback] room={room_code or '-'} actor={state.stack[-1].player if state.stack else -1} "
                f"reason={reason} -> delegating to Arkos 1.9 Universal direct Python encoder\n"
            )
            sys.stderr.flush()
        try:
            u19_bot = _load_ppo_bot_from_path(ARKOS_19_UNIVERSAL_600M, compute=compute)
            probs, val = u19_bot.probabilities(state, options)
            if len(probs) == len(options):
                self.last_fallback_model = "arkos-1.9-universal-600m"
                return probs, float(val)
        except Exception as fb_exc:
            sys.stderr.write(f"[Arkos22-Universal fallback] Arkos 1.9 fallback failed: {fb_exc} -> delegating to GreedyBot\n")
            sys.stderr.flush()
        n = len(options)
        if n <= 1:
            self.last_fallback_model = "forced-single"
            return torch.ones((n,), dtype=torch.float32), 0.0
        try:
            from arknova.bot import GreedyBot

            rng = random.Random(f"u22-fb:{room_code}:{len(state.deck)}:{state.stack[-1].player if state.stack else 0}")
            choice = GreedyBot().choose(state, rng)
            best_idx = next((i for i, o in enumerate(options) if o.key == choice.key), 0)
            arr = [0.05 / max(1, n - 1)] * n
            arr[best_idx] = 0.95
            self.last_fallback_model = "python-heuristic-greedy"
            return torch.tensor(arr, dtype=torch.float32), 0.0
        except Exception:
            self.last_fallback_model = "uniform-emergency"
            return torch.full((n,), 1.0 / max(1, n), dtype=torch.float32), 0.0

    def search_detailed(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        at_seq: int | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ) -> dict[str, Any] | None:
        self.last_fallback_reason = ""
        self.last_fallback_model = ""
        if room is None or "rust_steps" not in room:
            self.last_fallback_reason = "missing room/rust_steps history"
            return None
        rust_steps_list = room["rust_steps"]
        seq_idx = (len(rust_steps_list) - 1) if at_seq is None else int(at_seq)
        if seq_idx < 0 or seq_idx >= len(rust_steps_list):
            self.last_fallback_reason = f"atSeq {seq_idx} out of range"
            return None
        raw_preset = str(preset or "high").strip().lower()
        norm_preset = _ARKOS20_PRESET_MAP.get(raw_preset, "high")
        comp_mode = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"
        actor = int(state.stack[-1].player) if state.stack else 0
        n_players = int(state.n)
        if state.stack and _is_oracle_auto_resolved_frame(state, state.stack[-1]):
            probs_auto, chosen_auto = _auto_resolved_confirm_probs(options)
            ev_auto = self.eval_vobs_perspective(
                state, actor, room_code=room_code, room=room, at_seq=seq_idx, compute=comp_mode, k_worlds=2
            )
            return {
                "ok": True,
                "fallback": False,
                "preset": norm_preset,
                "probs": probs_auto,
                "chosen_idx": chosen_auto,
                "val": float(ev_auto.get("val", 0.0)) if ev_auto else 0.0,
                "v_obs": ev_auto.get("v_obs") if ev_auto else None,
                "searched": False,
                "verified": False,
                "cands": [chosen_auto],
                "cand_scores": [],
                "hipGraph": False,
                "compute": comp_mode,
                "model": "arkos-2.2-universal-600m",
                "autoResolvedFrame": str(state.stack[-1].kind),
            }
        raw_steps = rust_steps_list[seq_idx]
        filtered_raw_steps = [item for item in raw_steps if not str(item[0]).startswith("skip:")]
        history_steps = [[int(s), str(k), str(tag)] for (tag, s, k) in filtered_raw_steps]
        caller_keys = [json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False) for o in options]
        raw_seed = int(room.get("seed") or 0)
        det_seed = (20261300 ^ ((raw_seed * 131 + len(history_steps)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        seat_maps = [
            state.map_name_for(i) if hasattr(state, "map_name_for") else "map0"
            for i in range(n_players)
        ]
        marine_draft = bool(getattr(state, "draft_enabled", False) or state.action_draft is not None)
        promo_packs = list(room.get("options", {}).get("promoPacks") or ())
        merge_eff = bool(getattr(state, "merge_effect_choices", False))
        client = self._client_for(comp_mode)
        resp = client.ask({
            "op": "macro_choose",
            "code": str(room_code or ""),
            "seed": raw_seed,
            "n_players": n_players,
            "ruleset": str(getattr(state, "ruleset", "marine") or "marine"),
            "marine_draft": marine_draft,
            "peaceful": bool(getattr(state, "peaceful", False)),
            "map_name": seat_maps[0],
            "seat_maps": seat_maps,
            "promo_packs": promo_packs,
            "merge_effect_choices": merge_eff,
            "history_steps": history_steps,
            "caller_keys": caller_keys,
            "actor": actor,
            "preset": norm_preset,
            "det_seed": det_seed,
        })
        if resp.get("fallback"):
            self.last_fallback_reason = str(resp.get("reason") or "u22 ParityEnv fallback")
            return None
        resp["compute"] = comp_mode
        resp.setdefault("model", "arkos-2.2-universal-600m")
        return resp

    def eval_vobs_perspective(
        self,
        state: S.State,
        seat: int,
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        at_seq: int | None = None,
        compute: str = "gpu",
        k_worlds: int | None = None,
    ) -> dict[str, Any] | None:
        self.last_fallback_reason = ""
        self.last_fallback_model = ""
        if room is None or "rust_steps" not in room:
            self.last_fallback_reason = "missing room/rust_steps history"
            return None
        rust_steps_list = room["rust_steps"]
        idx = (len(rust_steps_list) - 1) if at_seq is None else int(at_seq)
        if idx < 0 or idx >= len(rust_steps_list):
            self.last_fallback_reason = f"atSeq {idx} out of range"
            return None
        comp_mode = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"
        n_players = int(state.n)
        raw_steps = rust_steps_list[idx]
        history_steps = [
            [int(s), str(k), str(tag)]
            for (tag, s, k) in raw_steps
            if not str(tag).startswith("skip:")
        ]
        raw_seed = int(room.get("seed") or 0)
        det_seed = (20261400 ^ ((raw_seed * 131 + len(history_steps) * 17 + int(seat)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        seat_maps = [
            state.map_name_for(i) if hasattr(state, "map_name_for") else "map0"
            for i in range(n_players)
        ]
        marine_draft = bool(getattr(state, "draft_enabled", False) or state.action_draft is not None)
        promo_packs = list(room.get("options", {}).get("promoPacks") or ())
        merge_eff = bool(getattr(state, "merge_effect_choices", False))
        client = self._client_for(comp_mode)
        payload: dict[str, Any] = {
            "op": "eval_vobs_perspective",
            "code": str(room_code or ""),
            "seed": raw_seed,
            "n_players": n_players,
            "ruleset": str(getattr(state, "ruleset", "marine") or "marine"),
            "marine_draft": marine_draft,
            "peaceful": bool(getattr(state, "peaceful", False)),
            "map_name": seat_maps[0],
            "seat_maps": seat_maps,
            "promo_packs": promo_packs,
            "merge_effect_choices": merge_eff,
            "history_steps": history_steps,
            "seat": int(seat),
            "det_seed": det_seed,
        }
        if k_worlds is not None:
            payload["k_worlds"] = int(k_worlds)
        resp = client.ask(payload)
        if resp.get("fallback"):
            self.last_fallback_reason = str(resp.get("reason") or "u22 ParityEnv eval fallback")
            return None
        resp["compute"] = comp_mode
        resp.setdefault("model", "arkos-2.2-universal-600m")
        return resp

    def probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        compute: str = "cpu",
    ):
        import torch

        det = self.search_detailed(state, options, room_code=room_code, room=room, preset="low", compute=compute)
        if det is not None:
            probs = [float(x) for x in (det.get("probs") or [])]
            if len(probs) == len(options):
                return torch.tensor(probs, dtype=torch.float32), float(det.get("val", 0.0))
        return self._fallback_probabilities(
            state,
            options,
            compute=compute,
            reason=self.last_fallback_reason or "u22 low-preset ParityEnv fallback",
            room_code=room_code,
        )

    def search_probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ):
        import torch

        det = self.search_detailed(state, options, room_code=room_code, room=room, preset=preset, compute=compute)
        if det is None:
            return self._fallback_probabilities(
                state,
                options,
                compute=compute,
                reason=self.last_fallback_reason or "u22 search ParityEnv fallback",
                room_code=room_code,
            )
        probs = [float(x) for x in (det.get("probs") or [])]
        if len(probs) != len(options):
            probs = [1.0 / max(1, len(options))] * len(options)
        chosen_idx = int(det.get("chosen_idx", 0))
        norm_preset = str(det.get("preset") or "low")
        if 0 <= chosen_idx < len(probs) and norm_preset != "low":
            probs[chosen_idx] = max(probs) + 1.0
            z = sum(probs) or 1.0
            probs = [x / z for x in probs]
        return torch.tensor(probs, dtype=torch.float32), float(det.get("val", 0.0))

    def eval_room_history(
        self,
        room: dict[str, Any],
        pending_evals: list[dict[str, Any]],
        *,
        compute: str = "cpu",
    ) -> list[tuple[list[float], float]]:
        if not pending_evals:
            return []
        rust_steps = room.get("rust_steps") or []
        raw_seed = int(room.get("seed") or 0)
        st0 = room["states"][0]
        n_players = int(st0.n)
        seat_maps = [
            st0.map_name_for(i) if hasattr(st0, "map_name_for") else "map0"
            for i in range(n_players)
        ]
        marine_draft = bool(getattr(st0, "draft_enabled", False) or st0.action_draft is not None)
        wire_items = []
        wire_orig_indices: list[int] = []
        auto_results: dict[int, tuple[list[float], float]] = {}
        for orig_i, x in enumerate(pending_evals):
            s_idx = int(x["state_idx"])
            eval_st = x["eval_st"]
            opts = x["opts"]
            actor = int(eval_st.stack[-1].player) if eval_st.stack else 0
            if eval_st.stack and _is_oracle_auto_resolved_frame(eval_st, eval_st.stack[-1]):
                probs_auto, _ = _auto_resolved_confirm_probs(opts)
                ev_auto = self.eval_vobs_perspective(
                    eval_st, actor, room=room, at_seq=s_idx, compute=compute, k_worlds=2
                )
                auto_results[orig_i] = (probs_auto, float(ev_auto.get("val", 0.0)) if ev_auto else 0.0)
                continue
            steps_at = rust_steps[s_idx] if s_idx < len(rust_steps) else []
            hsteps = [
                [int(s), str(k), str(tag)]
                for (tag, s, k) in steps_at
                if not str(tag).startswith("skip:")
            ]
            ckeys = [json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False) for o in opts]
            wire_items.append({"history_steps": hsteps, "actor": actor, "caller_keys": ckeys})
            wire_orig_indices.append(orig_i)
        promo_packs = list(room.get("options", {}).get("promoPacks") or ())
        merge_eff = bool(getattr(st0, "merge_effect_choices", False))
        batched_by_orig: dict[int, dict[str, Any]] = {}
        if wire_items:
            client = self._client_for(compute)
            resp = client.ask({
                "op": "batch_eval_history",
                "seed": raw_seed,
                "n_players": n_players,
                "ruleset": str(getattr(st0, "ruleset", "marine") or "marine"),
                "marine_draft": marine_draft,
                "peaceful": bool(getattr(st0, "peaceful", False)),
                "map_name": seat_maps[0],
                "seat_maps": seat_maps,
                "promo_packs": promo_packs,
                "merge_effect_choices": merge_eff,
                "items": wire_items,
            })
            for orig_i, item in zip(wire_orig_indices, resp.get("results") or []):
                batched_by_orig[orig_i] = item
        out: list[tuple[list[float], float]] = []
        fallback_u19 = None
        self.last_eval_fallback_steps = 0
        self.last_eval_fallback_model = ""
        for orig_i, x in enumerate(pending_evals):
            if orig_i in auto_results:
                out.append(auto_results[orig_i])
                continue
            item = batched_by_orig.get(orig_i) or {}
            probs = [float(p) for p in (item.get("probs") or [])]
            if len(probs) == len(x["opts"]):
                out.append((probs, float(item.get("val", 0.0))))
            else:
                if fallback_u19 is None:
                    fallback_u19 = _load_ppo_bot_from_path(ARKOS_19_UNIVERSAL_600M, compute=compute)
                fp, fv = fallback_u19.probabilities(x["eval_st"], x["opts"])
                out.append(([float(p) for p in fp.tolist()], float(fv)))
                self.last_eval_fallback_steps += 1
                self.last_eval_fallback_model = "arkos-1.9-universal-600m"
        return out


class _U19WSLBotAdapter(_U286MWSLBotAdapter):
    """Adapter for Arkos 1.9 Universal 600M + MacroSearch v4.3 / v4.3-MP on WSL2 GPU/CPU with ParityEnv sync."""

    def __init__(self, client: _U286MWSLClient):
        super().__init__(client)
        self.last_fallback_reason: str = ""
        self.last_fallback_model: str = ""

    def search_detailed(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        at_seq: int | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ) -> dict[str, Any] | None:
        self.last_fallback_reason = ""
        self.last_fallback_model = ""
        raw_preset = str(preset or ("low" if float(getattr(self, "soft_budget", 5.0)) <= 2.0 else "high")).strip().lower()
        norm_preset = _U19_PRESET_MAP.get(raw_preset, "high")

        if norm_preset == "low":
            return None
        if room is None or "rust_steps" not in room:
            self.last_fallback_reason = "missing room/rust_steps history"
            self.last_fallback_model = "arkos-1.9-universal-600m-0sim"
            return None
        rust_steps_list = room["rust_steps"]
        seq_idx = (len(rust_steps_list) - 1) if at_seq is None else int(at_seq)
        if seq_idx < 0 or seq_idx >= len(rust_steps_list):
            self.last_fallback_reason = f"atSeq {seq_idx} out of range"
            self.last_fallback_model = "arkos-1.9-universal-600m-0sim"
            return None

        actor = int(state.stack[-1].player) if state.stack else 0
        n_players = int(state.n)
        # RT-88 (EXTRA-8): Short-circuit single-remaining Oracle auto-resolved UI confirmation frames
        # with deterministic 1.0 confirmation probability and real zero-leak V_obs evaluation.
        if state.stack and _is_oracle_auto_resolved_frame(state, state.stack[-1]):
            probs_auto, chosen_auto = _auto_resolved_confirm_probs(options)
            ev_auto: dict[str, Any] | None = None
            try:
                ev_auto = self.eval_vobs_perspective(state, actor, k_worlds=2)
            except Exception:
                ev_auto = None
            val_auto = float(ev_auto.get("val", 0.0)) if ev_auto else 0.0
            return {
                "ok": True,
                "fallback": False,
                "preset": norm_preset,
                "probs": probs_auto,
                "chosen_idx": chosen_auto,
                "val": val_auto,
                "v_obs_val": val_auto,
                "v_obs": ev_auto.get("v_obs") if ev_auto else None,
                "raw_bias": 0.0,
                "searched": False,
                "verified": False,
                "cands": [chosen_auto],
                "cand_scores": [],
                "compute": "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu",
                "model": "arkos-1.9-universal-600m",
                "autoResolvedFrame": str(state.stack[-1].kind),
            }
        raw_steps = rust_steps_list[seq_idx]
        filtered_raw_steps = [item for item in raw_steps if not str(item[0]).startswith("skip:")]
        history_steps = [[int(s), str(k), str(tag)] for (tag, s, k) in filtered_raw_steps]
        history_keys = _canonical_rust_history(filtered_raw_steps, query_seat=actor, n_players=n_players)
        caller_keys = [json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False) for o in options]
        raw_seed = int(room.get("seed") or 0)
        det_seed = (20261216 ^ ((raw_seed * 131 + len(history_steps)) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        seat_maps = [
            state.map_name_for(i) if hasattr(state, "map_name_for") else "map0"
            for i in range(n_players)
        ]
        marine_draft = bool(getattr(state, "draft_enabled", False) or state.action_draft is not None)
        merge_eff = bool(getattr(state, "merge_effect_choices", False))
        st_wire = S.clone(state)
        st_wire.log = None
        st_wire.ledger = None
        st_wire.cached_options = None
        st_wire._cached_legal = None
        resp = self.client.ask({
            "op": "macro_choose",
            "code": str(room_code or ""),
            "seed": raw_seed,
            "n_players": n_players,
            "ruleset": str(getattr(state, "ruleset", "marine") or "marine"),
            "marine_draft": marine_draft,
            "peaceful": bool(getattr(state, "peaceful", False)),
            "map_name": seat_maps[0],
            "seat_maps": seat_maps,
            "promo_packs": list(room.get("options", {}).get("promoPacks") or ()),
            "merge_effect_choices": merge_eff,
            "history_steps": history_steps,
            "history_keys": history_keys,
            "caller_keys": caller_keys,
            "state_b64": base64.b64encode(pickle.dumps(st_wire)).decode("ascii"),
            "actor": actor,
            "preset": norm_preset,
            "det_seed": det_seed,
        })
        if resp.get("fallback"):
            self.last_fallback_reason = str(resp.get("reason") or "u19 ParityEnv fallback")
            self.last_fallback_model = "arkos-1.9-universal-600m-0sim"
            return None
        resp["compute"] = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"
        resp["model"] = "arkos-1.9-universal-600m"
        return resp

    def probabilities_detailed(self, state: S.State, options: list[S.Option]) -> dict[str, Any]:
        return self._query(state, options, need_search=False, preset="fast")

    def eval_vobs_perspective(
        self,
        state: S.State,
        seat: int,
        *,
        det_seed: int | None = None,
        k_worlds: int | None = None,
    ) -> dict[str, Any]:
        st_wire = S.clone(state)
        st_wire.log = None
        st_wire.ledger = None
        st_wire.cached_options = None
        st_wire._cached_legal = None
        payload: dict[str, Any] = {
            "op": "eval_vobs_perspective",
            "state_b64": base64.b64encode(pickle.dumps(st_wire)).decode("ascii"),
            "seat": int(seat),
        }
        if det_seed is not None:
            payload["det_seed"] = int(det_seed) & 0xFFFFFFFFFFFFFFFF
        if k_worlds is not None:
            payload["k_worlds"] = int(k_worlds)
        return self.client.ask(payload)

    def search_probabilities(
        self,
        state: S.State,
        options: list[S.Option],
        *,
        room_code: str = "",
        room: dict[str, Any] | None = None,
        preset: str | None = None,
        compute: str = "gpu",
    ):
        import torch

        det = self.search_detailed(state, options, room_code=room_code, room=room, preset=preset, compute=compute)
        if det is None:
            return self.probabilities(state, options)
        probs = [float(x) for x in (det.get("probs") or [])]
        if len(probs) != len(options):
            probs = [1.0 / max(1, len(options))] * len(options)
        chosen_idx = int(det.get("chosen_idx", 0))
        if 0 <= chosen_idx < len(probs):
            probs[chosen_idx] = max(probs) + 1.0
            z = sum(probs) or 1.0
            probs = [x / z for x in probs]
        return torch.tensor(probs, dtype=torch.float32), float(det.get("val", 0.0))


_U286M_CLIENT: _U286MWSLClient | None = None
_U289M_CLIENT: _U286MWSLClient | None = None
_U289M_CPU_CLIENT: _U286MWSLClient | None = None
_U19_GPU_CLIENT: _U286MWSLClient | None = None
_U19_CPU_CLIENT: _U286MWSLClient | None = None
_U22_GPU_CLIENT: _U286MWSLClient | None = None
_U22_CPU_CLIENT: _U286MWSLClient | None = None
_GEN4_GPU_CLIENT: _U286MWSLClient | None = None
_GEN4_CPU_CLIENT: _U286MWSLClient | None = None
_ARKOS20_GPU_CLIENT: _U286MWSLClient | None = None
_ARKOS20_CPU_CLIENT: _U286MWSLClient | None = None


def _shutdown_client(client_ref: _U286MWSLClient | None) -> None:
    if client_ref is not None:
        try:
            client_ref.close()
        except Exception:
            pass


def _shutdown_u286m_client() -> None:
    global _U286M_CLIENT
    _shutdown_client(_U286M_CLIENT)
    _U286M_CLIENT = None


def _shutdown_u289m_client() -> None:
    global _U289M_CLIENT, _U289M_CPU_CLIENT
    _shutdown_client(_U289M_CLIENT)
    _shutdown_client(_U289M_CPU_CLIENT)
    _U289M_CLIENT = None
    _U289M_CPU_CLIENT = None


def _shutdown_u19_clients() -> None:
    global _U19_GPU_CLIENT, _U19_CPU_CLIENT
    _shutdown_client(_U19_GPU_CLIENT)
    _shutdown_client(_U19_CPU_CLIENT)
    _U19_GPU_CLIENT = None
    _U19_CPU_CLIENT = None


def _shutdown_gen4_clients() -> None:
    global _GEN4_GPU_CLIENT, _GEN4_CPU_CLIENT
    _shutdown_client(_GEN4_GPU_CLIENT)
    _shutdown_client(_GEN4_CPU_CLIENT)
    _GEN4_GPU_CLIENT = None
    _GEN4_CPU_CLIENT = None


def _shutdown_u22_clients() -> None:
    global _U22_GPU_CLIENT, _U22_CPU_CLIENT
    _shutdown_client(_U22_GPU_CLIENT)
    _shutdown_client(_U22_CPU_CLIENT)
    _U22_GPU_CLIENT = None
    _U22_CPU_CLIENT = None


def _shutdown_arkos20_clients() -> None:
    global _ARKOS20_GPU_CLIENT, _ARKOS20_CPU_CLIENT
    _shutdown_client(_ARKOS20_GPU_CLIENT)
    _shutdown_client(_ARKOS20_CPU_CLIENT)
    _ARKOS20_GPU_CLIENT = None
    _ARKOS20_CPU_CLIENT = None


def _shutdown_all_wsl_clients() -> None:
    _shutdown_u286m_client()
    _shutdown_u289m_client()
    _shutdown_u19_clients()
    _shutdown_u22_clients()
    _shutdown_gen4_clients()
    _shutdown_arkos20_clients()


atexit.register(_shutdown_all_wsl_clients)


def _is_arkos20_eligible_state(st: S.State) -> bool:
    return (
        st.n == 2
        and st.ruleset == "marine"
        and bool(getattr(st, "draft_enabled", False) or st.action_draft is not None)
        and not bool(st.peaceful)
        and all(str(st.map_name_for(i)).lower() in ARKOS_20_MAPS for i in range(st.n))
    )


def _is_arkos18_eligible_state(st: S.State) -> bool:
    return (
        st.n == 2
        and st.ruleset == "marine"
        and bool(getattr(st, "draft_enabled", False) or st.action_draft is not None)
        and not bool(st.peaceful)
        and all(str(st.map_name_for(i)).lower() in ARKOS_18_MAPS for i in range(st.n))
    )


_is_u1400m_eligible_state = _is_arkos18_eligible_state
_is_u286m_eligible_state = _is_arkos18_eligible_state
_is_gen4titan_eligible_state = _is_arkos18_eligible_state


def _is_arkos18_checkpoint(resolved: Path) -> bool:
    try:
        if resolved.parent == ARKOS_18_DIR.resolve():
            return True
    except Exception:
        pass
    return resolved == PPO_3000M_CHECKPOINT.resolve()


def _make_arkos20_wsl_client(device: str) -> _U286MWSLClient:
    native = _use_native_worker()
    dev = "cpu" if str(device).lower() == "cpu" else "cuda"
    mode = "Native" if native else "WSL"
    data_dir = _path_for_worker(ROOT / "data")
    if native:
        ckpt_path = str(ARKOS_20_CHECKPOINT.resolve())
        v20_repo = str(RS_V20_REPO_ROOT.resolve())
        v20_pkg = str(RS_V20_PKG_ROOT.resolve())
        py_path = f"{v20_pkg}{os.pathsep}{v20_repo}"
    else:
        ckpt_path = ARKOS_20_WSL_CHECKPOINT
        v20_repo = os.environ.get("ARKNOVA_RS_V20_ROOT", _win_to_wsl_path(RS_V20_REPO_ROOT))
        v20_pkg = os.environ.get("ARKNOVA_RS_V20_PKG", f"{v20_repo}/py_ext")
        py_path = f"{v20_pkg}:{v20_repo}"
    return _U286MWSLClient(
        ckpt_path,
        script=WSL_ARKOS20_SCRIPT,
        device=dev,
        extra_cli_args=(
            "--v5-repo",
            v20_repo,
            "--arknova-rs-pkg",
            v20_pkg,
            "--data-dir",
            data_dir,
            "--threads",
            "6" if dev == "cpu" else "4",
        ),
        label=f"{mode} Arkos 2.2 1.80B (v21_fp) MacroSearch v10 ({'CPU' if dev == 'cpu' else 'GPU'})",
        wsl_ckpt=ckpt_path,
        custom_pythonpath=py_path,
    )


def _make_gen4_wsl_client(ckpt: Path, device: str) -> _U286MWSLClient:
    return _make_arkos20_wsl_client(device)


def _make_u19_wsl_client(ckpt: Path, device: str) -> _U286MWSLClient:
    native = _use_native_worker()
    w_repo = _path_for_worker(ROOT)
    if native:
        w_rs_repo = str(RS_V19_REPO_ROOT.resolve())
        w_rs_pkg = str(RS_V19_PKG_ROOT.resolve())
        py_path = os.pathsep.join([w_repo, w_rs_repo, w_rs_pkg])
    else:
        w_rs_repo = os.environ.get("ARKNOVA_RS_U19_V43_ROOT", _win_to_wsl_path(RS_V19_REPO_ROOT))
        w_rs_pkg = os.environ.get("ARKNOVA_RS_U19_V43_PKG", f"{w_rs_repo}/pylibs")
        py_path = f"{w_repo}:{w_rs_repo}:{w_rs_pkg}"
    dev = "cpu" if str(device).lower() == "cpu" else "cuda"
    mode = "Native" if native else "WSL"
    extra_args = (
        "--repo",
        w_repo,
        "--rs-repo",
        w_rs_repo,
        "--arknova-rs-pkg",
        w_rs_pkg,
        "--threads",
        "6" if dev == "cpu" else "4",
    )
    return _U286MWSLClient(
        ckpt,
        script=WSL_U19_SCRIPT,
        device=dev,
        extra_cli_args=extra_args,
        label=f"{mode} Arkos 1.9 Universal 600M MacroSearch v4.3 ({'CPU' if dev == 'cpu' else 'GPU'})",
        custom_pythonpath=py_path,
    )


def _make_u22_wsl_client(device: str) -> _U286MWSLClient:
    native = _use_native_worker()
    dev = "cpu" if str(device).lower() == "cpu" else "cuda"
    mode = "Native" if native else "WSL"
    data_dir = _path_for_worker(ROOT / "data")
    if native:
        ckpt_path = str(ARKOS_22_UNIVERSAL_CHECKPOINT.resolve())
        u22_repo = str(RS_U22_REPO_ROOT.resolve())
        u22_pkg = str(RS_U22_PKG_ROOT.resolve())
        py_path = f"{u22_pkg}{os.pathsep}{u22_repo}"
    else:
        ckpt_path = ARKOS_22_UNIVERSAL_WSL_CHECKPOINT
        u22_repo = os.environ.get("ARKNOVA_RS_U22_ROOT", _win_to_wsl_path(RS_U22_REPO_ROOT))
        u22_pkg = os.environ.get("ARKNOVA_RS_U22_PKG", f"{u22_repo}/py_ext")
        py_path = f"{u22_pkg}:{u22_repo}"
    return _U286MWSLClient(
        ckpt_path,
        script=WSL_U22_SCRIPT,
        device=dev,
        extra_cli_args=(
            "--u22-repo",
            u22_repo,
            "--arknova-rs-pkg",
            u22_pkg,
            "--data-dir",
            data_dir,
            "--threads",
            "6" if dev == "cpu" else "4",
        ),
        label=f"{mode} Arkos 2.2 Universal 600M (v21u_fp) MacroSearch v10/v10-MP ({'CPU' if dev == 'cpu' else 'GPU'})",
        wsl_ckpt=ckpt_path,
        custom_pythonpath=py_path,
    )


def _load_ppo_bot_from_path(ckpt: Path, *, compute: str = "gpu"):
    global _U286M_CLIENT, _U289M_CLIENT, _U289M_CPU_CLIENT, _U19_GPU_CLIENT, _U19_CPU_CLIENT, _U22_GPU_CLIENT, _U22_CPU_CLIENT, _GEN4_GPU_CLIENT, _GEN4_CPU_CLIENT, _ARKOS20_GPU_CLIENT, _ARKOS20_CPU_CLIENT
    comp = "cpu" if str(compute or "gpu").strip().lower() == "cpu" else "gpu"
    if ckpt == ARKOS_20_SENTINEL_PATH:
        cache_key: Any = ("arkos-2.2-1.80b-v21fp", "shared")
        if cache_key in _PPO_BOTS:
            _PPO_BOTS.move_to_end(cache_key)
            return _PPO_BOTS[cache_key]
        if _ARKOS20_GPU_CLIENT is None:
            _ARKOS20_GPU_CLIENT = _make_arkos20_wsl_client("cuda")
        if _ARKOS20_CPU_CLIENT is None:
            _ARKOS20_CPU_CLIENT = _make_arkos20_wsl_client("cpu")
        bot = _Arkos20WSLBotAdapter(_ARKOS20_GPU_CLIENT, _ARKOS20_CPU_CLIENT)
        _PPO_BOTS[cache_key] = bot
        _PPO_BOTS.move_to_end(cache_key)
        return bot
    if ckpt == ARKOS_22_UNIVERSAL_SENTINEL_PATH:
        cache_key = ("arkos-2.2-universal-600m-v21u", "shared")
        if cache_key in _PPO_BOTS:
            _PPO_BOTS.move_to_end(cache_key)
            return _PPO_BOTS[cache_key]
        if _U22_GPU_CLIENT is None:
            _U22_GPU_CLIENT = _make_u22_wsl_client("cuda")
        if _U22_CPU_CLIENT is None:
            _U22_CPU_CLIENT = _make_u22_wsl_client("cpu")
        bot = _U22WSLBotAdapter(_U22_GPU_CLIENT, _U22_CPU_CLIENT)
        _PPO_BOTS[cache_key] = bot
        _PPO_BOTS.move_to_end(cache_key)
        return bot
    resolved = ckpt.resolve()
    cache_key = (
        (resolved, comp)
        if resolved in (ARKOS_19_UNIVERSAL_600M.resolve(), PPO_289M_CHECKPOINT.resolve())
        else resolved
    )
    if cache_key in _PPO_BOTS:
        _PPO_BOTS.move_to_end(cache_key)
        return _PPO_BOTS[cache_key]
    if not resolved.exists():
        raise FileNotFoundError(f"缺少冻结模型权重: {resolved}")
    if _is_arkos18_checkpoint(resolved):
        default_boot_ckpt = ARKOS_18_OMNI_3B if ARKOS_18_OMNI_3B.is_file() else resolved
        if _GEN4_GPU_CLIENT is None:
            _GEN4_GPU_CLIENT = _make_gen4_wsl_client(default_boot_ckpt, "cuda")
        if _GEN4_CPU_CLIENT is None:
            _GEN4_CPU_CLIENT = _make_gen4_wsl_client(default_boot_ckpt, "cpu")
        bot = _Gen4TitanWSLBotAdapter(resolved, _GEN4_GPU_CLIENT, _GEN4_CPU_CLIENT)
        _PPO_BOTS[cache_key] = bot
        _PPO_BOTS.move_to_end(cache_key)
        return bot
    if resolved == ARKOS_19_UNIVERSAL_600M.resolve():
        if comp == "cpu":
            if _U19_CPU_CLIENT is None:
                _U19_CPU_CLIENT = _make_u19_wsl_client(resolved, "cpu")
            bot = _U19WSLBotAdapter(_U19_CPU_CLIENT)
        else:
            if _U19_GPU_CLIENT is None:
                _U19_GPU_CLIENT = _make_u19_wsl_client(resolved, "cuda")
            bot = _U19WSLBotAdapter(_U19_GPU_CLIENT)
        _PPO_BOTS[cache_key] = bot
        _PPO_BOTS.move_to_end(cache_key)
        return bot
    if resolved == PPO_286M_CHECKPOINT.resolve():
        if _U286M_CLIENT is None:
            _U286M_CLIENT = _U286MWSLClient(
                resolved,
                device=("cpu" if comp == "cpu" else "cuda"),
                label=f"WSL Arkos 1.7 Map0 286M ({'CPU' if comp == 'cpu' else 'GPU'})",
            )
        bot = _U286MWSLBotAdapter(_U286M_CLIENT)
        _PPO_BOTS[cache_key] = bot
        _PPO_BOTS.move_to_end(cache_key)
        return bot
    if resolved == PPO_289M_CHECKPOINT.resolve():
        if comp == "cpu":
            if _U289M_CPU_CLIENT is None:
                _U289M_CPU_CLIENT = _U286MWSLClient(resolved, device="cpu", label="WSL Arkos 1.6 Universal 289M (CPU)")
            bot = _U286MWSLBotAdapter(_U289M_CPU_CLIENT)
        else:
            if _U289M_CLIENT is None:
                _U289M_CLIENT = _U286MWSLClient(resolved, device="cuda", label="WSL Arkos 1.6 Universal 289M (GPU)")
            bot = _U286MWSLBotAdapter(_U289M_CLIENT)
        _PPO_BOTS[cache_key] = bot
        _PPO_BOTS.move_to_end(cache_key)
        return bot
    import torch
    from arknova.rl.play import SearchPolicyBot

    if torch.get_num_threads() > 8:
        torch.set_num_threads(8)
    bot = SearchPolicyBot(str(resolved), device="cpu", soft_budget=5.0, seed=20261127)
    _PPO_BOTS[cache_key] = bot
    _PPO_BOTS.move_to_end(cache_key)
    pinned = {
        ("arkos-2.2-1.80b-v21fp", "shared"),
        ("arkos-2.2-universal-600m-v21u", "shared"),
        (ARKOS_19_UNIVERSAL_600M.resolve(), "gpu"),
        (ARKOS_19_UNIVERSAL_600M.resolve(), "cpu"),
        (PPO_289M_CHECKPOINT.resolve(), "gpu"),
        (PPO_289M_CHECKPOINT.resolve(), "cpu"),
        ARKOS_18_OMNI_3B.resolve(),
        PPO_3000M_CHECKPOINT.resolve(),
    }
    while len(_PPO_BOTS) > _PPO_CACHE_MAX:
        evict_key = next((k for k in _PPO_BOTS if k not in pinned), None)
        if evict_key is None:
            break
        _PPO_BOTS.pop(evict_key, None)
    return bot


def _resolve_ppo_checkpoint(st: S.State, seat: int) -> tuple[Path, str, str]:
    if st.n not in PPO_CHECKPOINTS:
        raise ValueError(f"python-ppo 仅支持 2/3/4 人模型，不支持 {st.n} 人局（禁止回退）")
    if _is_arkos20_eligible_state(st):
        return (
            ARKOS_20_SENTINEL_PATH,
            "arkos-2.2-1.80b",
            "Arkos 2.2 (1.80B v21_fp) + MacroSearch v10",
        )
    if _use_native_worker() and not ARKOS_22_UNIVERSAL_CHECKPOINT.is_file() and ARKOS_19_UNIVERSAL_600M.is_file():
        return (
            ARKOS_19_UNIVERSAL_600M,
            "arkos-1.9-universal-600m",
            "Arkos 1.9 Universal 600M (Pure-MC V_obs) + MacroSearch v4.3 / v4.3-MP",
        )
    search_tag = "MacroSearch v10-MP (1-ply)" if int(st.n) >= 3 else "MacroSearch v10"
    return (
        ARKOS_22_UNIVERSAL_SENTINEL_PATH,
        "arkos-2.2-universal-600m",
        f"Arkos 2.2 Universal 600M (v21u_fp + V_obs v2) + {search_tag}",
    )


def _get_ppo_bot(n_players: int, *, compute: str = "gpu"):
    if n_players not in PPO_CHECKPOINTS:
        raise ValueError(f"python-ppo 仅支持 2/3/4 人模型，不支持 {n_players} 人局（禁止回退）")
    return _load_ppo_bot_from_path(PPO_CHECKPOINTS[n_players], compute=compute)


def _get_ppo_bot_for_state(st: S.State, seat: int, *, compute: str = "gpu"):
    ckpt, tag, label = _resolve_ppo_checkpoint(st, seat)
    return _load_ppo_bot_from_path(ckpt, compute=compute), ckpt, tag, label


# Exact Zero-Sum Hybrid Rank Score slots trained in Arkos 1.9 (`ppo_env.rs` / `macro_search.rs`):
# 0.6 * first_place_zero_mean + 0.4 * linear_rank (sum == 0.0 across all seats).
_HYBRID_RANK_SLOTS: dict[int, tuple[float, ...]] = {
    2: (1.0, -1.0),
    3: (1.0, -0.3, -0.7),
    4: (1.0, -1.0 / 15.0, -5.0 / 15.0, -9.0 / 15.0),
}


def _ppo_rank_summary(val: float, n_players: int = 2) -> tuple[float, float, float]:
    """Map scalar Hybrid Rank Value to `(first_place_prob, expected_rank, slot_min)`.

    Uses exact k-way elimination piecewise-linear anchors on the Zero-Sum Hybrid Rank simplex:
    - 2P `[+1.0, -1.0]`: exact linear `(val + 1) / 2`.
    - 3P `[+1.0, -0.3, -0.7]`: `-0.70 -> 0%`, `0.00 -> 33.3%`, `+0.35 -> 50.0%` (exact 2-horse tie!), `+1.00 -> 100%`.
    - 4P `[+1.0, -1/15, -5/15, -9/15]`: `-0.60 -> 0%`, `0.00 -> 25.0%`, `+0.20 -> 33.3%` (exact 3-horse tie!),
      `+7/15 -> 50.0%` (exact 2-horse tie!), `+1.00 -> 100%`.
    Eliminates single-seat Max-Entropy overestimation of 1st-place probability in 2-horse / 3-horse races.
    """
    n = int(n_players) if int(n_players) in _HYBRID_RANK_SLOTS else 2
    slots = _HYBRID_RANK_SLOTS[n]
    s_max, s_min = slots[0], slots[-1]
    if not math.isfinite(val):
        return (1.0 / n, 0.5 * (n + 1.0), s_min)
    if val >= s_max:
        return (1.0, 1.0, s_min)
    if val <= s_min:
        return (0.0, float(n), s_min)
    if n == 2:
        p1 = max(0.0, min(1.0, (val + 1.0) / 2.0))
        return (p1, 2.0 - p1, s_min)
    if n == 3:
        if val <= 0.35:
            p1 = (val + 0.7) / 2.1
        else:
            p1 = (val + 0.3) / 1.3
        if val <= 0.0:
            exp_rank = 2.0 - (val / 0.7)
        elif val <= 0.35:
            exp_rank = 2.0 - 0.5 * (val / 0.35)
        else:
            exp_rank = 1.5 - 0.5 * ((val - 0.35) / 0.65)
        return (max(0.0, min(1.0, p1)), max(1.0, min(3.0, exp_rank)), s_min)
    # n == 4
    t2 = 7.0 / 15.0
    if val <= 0.2:
        p1 = (val + 0.6) / 2.4
    elif val <= t2:
        p1 = (1.0 / 3.0) + (val - 0.2) * (5.0 / 8.0)
    else:
        p1 = (val + 1.0 / 15.0) / (16.0 / 15.0)
    if val <= 0.0:
        exp_rank = 2.5 - 1.5 * (val / 0.6)
    elif val <= 0.2:
        exp_rank = 2.5 - 0.5 * (val / 0.2)
    elif val <= t2:
        exp_rank = 2.0 - 0.5 * ((val - 0.2) / (t2 - 0.2))
    else:
        exp_rank = 1.5 - 0.5 * ((val - t2) / (1.0 - t2))
    return (max(0.0, min(1.0, p1)), max(1.0, min(4.0, exp_rank)), s_min)


def _ppo_win_chance(val: float, n_players: int = 2) -> float:
    return _ppo_rank_summary(val, n_players)[0]


def _handle_init_room(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seed = int(req.get("seed") or 0)
    names = list(req["names"])
    options = dict(req.get("options") or {})
    st0 = _new_python_state(seed, names, options, merge_effect_choices=bool(req.get("merge_effect_choices")))
    t0 = 1 if _is_clean_turn_start(st0) else 0
    _ROOMS[code] = {
        "seed": _effective_seed(seed),
        "names": names,
        "options": options,
        "states": [st0],
        "turns": [t0],
        "rounds": [1],
        "events": [],
        "rust_steps": [[]],
    }
    return {
        "ok": True,
        "state": synthesize_go_state(st0, names, options, _effective_seed(seed), turn_num=t0, round_num=1),
    }


_ACTION_NAMES = {"animals": "动物", "build": "建造", "cards": "卡牌", "association": "协会", "sponsors": "赞助商"}
_EQUIVALENT_WINDOWS = {"marine_reef_order", "marine_project_reward_order", "token"}


def _promotion_team_reveals(st: S.State):
    return [(p, detail) for kind, p, note, detail, _ in st.ledger or ()
            if kind == "note" and note == "promotion_team_reveal"]


def _combined_option(st: S.State) -> S.Option | None:
    if not st.merge_effect_choices or not st.stack or st.stack[-1].kind not in _EQUIVALENT_WINDOWS:
        return None
    opts = engine.legal_options(st)
    return opts[0] if len(opts) == 1 and opts[0].key == ("done",) else None


_BUILDING_NAMES = {
    "enclosure": "标准饲养区", "kiosk": "贩售亭", "pavilion": "休憩亭",
    "small_aquarium": "小水族馆", "large_aquarium": "大水族馆",
    "petting_zoo": "萌宠园", "aviary": "鸟禽馆", "reptile_house": "爬行馆",
}
_CONTINENT_NAMES = dict(zip(("africa", "asia", "europe", "australia", "americas"),
                            ("非洲", "亚洲", "欧洲", "澳洲", "美洲")))
_UNIVERSITY_NAMES = {"science2": "双科研大学", "science_rep": "声望大学",
                     "hand": "手牌上限大学", "animal": "动物大学"}
_RESOURCE_FIELDS = {"money": "钱币", "appeal": "魅力", "conservation": "保护点数",
                    "reputation": "声望", "xtokens": "X", "workers": "事务员"}


@lru_cache(maxsize=1)
def _journal_card_names():
    path = ROOT / "data" / "journal-card-names.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _public_card(st, cid):
    s = str(cid)
    if s in ("281", "282", "561"):
        return {"281": "游戏厅", "282": "宣传团队", "561": "水豚"}[s]
    hit = _journal_card_names().get(st.ruleset, {}).get(s)
    if hit:
        return hit
    try:
        return cards.name(st, s)
    except Exception:
        return _TILE_NAMES_ZH.get(s, s)


def _card_brief_suffix(st, cid: str) -> str:
    try:
        c = cards.opening_card(st, str(cid))
    except Exception:
        return ""
    if not isinstance(c, dict):
        return ""
    ctype = c.get("type")
    parts: list[str] = []
    if ctype == "animal":
        parts.append(f"动物 {int(c.get('cost', 0))}费/{int(c.get('size', 0))}格")
    elif ctype == "sponsor":
        parts.append(f"赞助商 等级{int(c.get('level', 0))}")
    elif ctype == "endgame":
        parts.append("终局计分卡")
    elif ctype == "project":
        parts.append("保护项目")
    pts: list[str] = []
    if int(c.get("appeal") or 0):
        pts.append(f"+{int(c['appeal'])}魅")
    if int(c.get("conservation") or 0):
        pts.append(f"+{int(c['conservation'])}保")
    if int(c.get("reputation") or 0):
        pts.append(f"+{int(c['reputation'])}声")
    if pts:
        parts.append(" ".join(pts))
    return f" · {' / '.join(parts)}" if parts else ""


def _public_card_ref(st, cid: str, *, with_brief: bool = False) -> str:
    cid_s = str(cid)
    brief = _card_brief_suffix(st, cid_s) if with_brief else ""
    return f"「{_public_card(st, cid_s)}」[#{cid_s}{brief}]"


def _public_choice(st, frame, key):
    tag = key[0]
    if tag == "act":
        action = key[1]
        strength = engine._card_strength(st, frame.data.get("owner", frame.player), action, frame.player)
        strength += key[2] + (1 if len(key) > 3 else 0)
        return f"执行{_ACTION_NAMES[action]}（强度 {strength}）"
    if tag == "xtoken":
        return f"通过{_ACTION_NAMES[key[1]]}获得 1 个 X 标记"
    if frame.kind == "setup_keep":
        return "确认起手牌"
    if frame.kind == "discard_final":
        return "确认终局计分卡"
    if frame.kind == "discard_hand":
        if tag == "discard" and len(key) > 1:
            names_txt = "、".join(_public_card_ref(st, str(cid), with_brief=True) for cid in key[1:])
            return f"弃置手牌 {names_txt}"
        return "结算手牌弃置"
    if frame.kind == "act_sponsors" and tag == "break":
        return f"用赞助商推进休息 {frame.data['strength']} 格并取钱"
    if frame.kind == "act_association" and tag == "donate":
        return "协会捐款"
    if frame.kind == "act_cards" and tag == "deck":
        return "从牌库抽牌"
    if frame.kind == "act_cards" and tag in ("display", "snap", "snap_two"):
        taken = "、".join(
            f"第 {i + 1} 格{_public_card_ref(st, st.display[i])}" for i in key[1:]
        )
        return f"{'精选' if tag != 'display' else '从展示区拿取'}{taken}"
    if tag == "clever" and len(key) > 1 and key[1] in _ACTION_NAMES:
        return f"机灵：将{_ACTION_NAMES[key[1]]}移到第 1 槽"
    if tag in ("done", "skip") and frame.kind.startswith("act_"):
        action = _ACTION_NAMES.get(frame.kind.removeprefix("act_"))
        return f"结束{action}行动" if action else ""
    return ""


def _is_oracle_auto_resolved_frame(st: S.State, frame: S.Frame, opt_key: tuple | None = None) -> bool:
    """RT-88 (EXTRA-8): Identify single-remaining UI confirmation frames emitted by `runtime/arknova`
    that frozen-Oracle-aligned Rust `ParityEnv` (`arknova-rs` & `arknova-rs-u22`) auto-resolves without a step.
    - Never skips `use_track_tile` played while sitting on a single-item `marine_reef_order` (70BD0A68@169).
    - Filters `marine_project_reward_order` with <= 1 remaining item at source before `["done"]` can
      collide with `act_association` (8E0E531B@169, 49A6045A@244, 70BD0A68@298, 2C81DCB7@449).
    """
    if opt_key is not None and len(opt_key) > 0 and opt_key[0] == "use_track_tile":
        return False
    kind = str(frame.kind)
    data = frame.data or {}
    if kind == "marine_reef_order":
        # Only collector `items` frames (not Reef Dweller `"reef"` frames!) auto-resolve at <=1 item
        # under `merge_effect_choices=True` (matches Rust `effects.rs:340` `is_collector_items`).
        return (
            "items" in data
            and bool(getattr(st, "merge_effect_choices", False))
            and len(data.get("items") or ()) <= 1
        )
    if kind == "marine_project_reward_order":
        has_tok = 1 if data.get("token") is not None else 0
        prog_len = len(data.get("program") or ())
        return (has_tok + prog_len) <= 1
    return False


def _auto_resolved_confirm_probs(options: list[S.Option]) -> tuple[list[float], int]:
    """Deterministic probability vector placing 1.0 mass on the unique non-`use_track_tile`
    confirmation option (and 0.0 on optional `use_track_tile` side-options)."""
    n = len(options)
    if n <= 0:
        return [], 0
    confirm_idxs = [
        i for i, o in enumerate(options)
        if not (o.key and len(o.key) > 0 and o.key[0] == "use_track_tile")
    ]
    chosen = confirm_idxs[0] if confirm_idxs else 0
    probs = [0.0] * n
    if confirm_idxs:
        w = 1.0 / len(confirm_idxs)
        for ci in confirm_idxs:
            probs[ci] = w
    else:
        probs[chosen] = 1.0
    return probs, chosen


def _public_step(st, opt, entries, step_sink=None):
    frame = st.stack[-1]
    if step_sink is not None:
        ftag = f"{frame.kind}:{st.action_draft['round']}" if frame.kind == "action_draft" and st.action_draft else str(frame.kind)
        if _is_oracle_auto_resolved_frame(st, frame, opt.key):
            ftag = f"skip:{ftag}"
        step_sink.append((ftag, int(frame.player), json.dumps(_json_safe(opt.key), separators=(",", ":"), ensure_ascii=False)))
    if frame.kind == "action_draft":
        engine.step(st, opt)
        return
    player = st.players[frame.player]
    detail = _public_choice(st, frame, opt.key)
    public_zoo = set(player.zoo_cards)
    buildings = {b.id: b.cells for b in player.zoo.buildings if b.kind != "removed"}
    projects = {(pid, tier) for pid, tokens in st.project_tokens.items()
                for tier, owner in tokens.items() if owner == frame.player}
    universities = set(player.universities)
    partners = set(player.partner_zoos)
    upgraded = set(player.upgraded)
    resources = {name: getattr(player, name) for name in _RESOURCE_FIELDS}
    hand_count = len(player.hand)
    discard_before = list(st.discard)
    display_before = list(st.display)
    engine.step(st, opt)

    released_ids = public_zoo - set(player.zoo_cards)
    if len(st.discard) >= len(discard_before) and st.discard[:len(discard_before)] == discard_before:
        added_discards = list(st.discard[len(discard_before):])
    else:
        added_discards = []
        k0 = opt.key[0] if opt.key else ""
        if k0 in ("harbor", "sell", "discard", "discard_hand", "discard_person",
                  "sponsor_discard_money", "sponsor_discard_coupon",
                  "sponsor_discard_play", "sponsor_discard_snap") and len(opt.key) >= 2 and isinstance(opt.key[1], str):
            added_discards.append(opt.key[1])
        elif k0 == "discard_display" and len(opt.key) >= 2 and isinstance(opt.key[1], int):
            idx_d = opt.key[1]
            if 0 <= idx_d < len(display_before) and display_before[idx_d]:
                added_discards.append(str(display_before[idx_d]))
        elif k0 == "act" and len(opt.key) == 4 and isinstance(opt.key[3], str):
            added_discards.append(opt.key[3])

    events = [detail] if detail else []
    for cid in player.zoo_cards:
        if cid not in public_zoo:
            events.append(f"打出{_public_card_ref(st, cid)}")
    for cid in sorted(released_ids):
        events.append(f"{_public_card_ref(st, cid)}离园")
    already_named_discards = (
        set(str(c) for c in opt.key[1:])
        if frame.kind == "discard_hand" and opt.key and opt.key[0] == "discard"
        else set()
    ) | set(released_ids)
    extra_discards = (
        []
        if frame.kind == "setup_keep"
        else [str(cid) for cid in added_discards if str(cid) not in already_named_discards]
    )
    if extra_discards:
        events.append("弃置" + "、".join(_public_card_ref(st, cid, with_brief=True) for cid in extra_discards))
    for b in player.zoo.buildings:
        if b.kind == "removed" or not b.cells or buildings.get(b.id) == b.cells:
            continue
        title = _BUILDING_NAMES.get(b.kind) or "特殊建筑"
        if b.kind == "enclosure":
            title = f"{len(b.cells)} 格{title}"
        verb = "调整" if b.id in buildings else "建造"
        events.append(f"{verb}{title}（#{b.id + 1}）")
    for pid, tokens in st.project_tokens.items():
        for tier, owner in tokens.items():
            if owner == frame.player and (pid, tier) not in projects:
                slots = cards.opening_card(st, pid).get("slots") or ()
                slot = next((s for s in slots if int(s["position"]) == tier), {})
                points = sum(r.get("amount", 0) for r in slot.get("rewards", ())
                             if r.get("reward") == "conservation")
                tier_text = f"（{points} 保护点数档）" if points else ""
                events.append(f"支持「{_public_card(st, pid)}」{tier_text}")
    events.extend(f"领取{_UNIVERSITY_NAMES.get(u, '大学')}" for u in sorted(set(player.universities) - universities))
    events.extend(f"领取{_CONTINENT_NAMES.get(z, '')}合作动物园" for z in sorted(set(player.partner_zoos) - partners))
    events.extend(f"升级{_ACTION_NAMES[a]}到 II 级" for a in sorted(set(player.upgraded) - upgraded))
    if not events:
        if opt.key[0] == "skip":
            events.append("跳过可选效果")
        elif frame.kind.startswith("act_"):
            events.append(f"结算{_ACTION_NAMES.get(frame.kind.removeprefix('act_'), '行动')}选项")
        else:
            events.append("结算效果")
    changes = [f"{label} {getattr(player, name) - resources[name]:+d}"
               for name, label in _RESOURCE_FIELDS.items() if getattr(player, name) != resources[name]]
    if len(player.hand) != hand_count and frame.kind != "setup_keep":
        changes.append(f"手牌 {len(player.hand) - hand_count:+d}")
    entries.append("，".join(events) + (f"（{'、'.join(changes)}）" if changes else ""))


def _step_and_log(st: S.State, seat: int, cmd: dict[str, Any], names: list[str], turn: int, *, step_sink: list[tuple[str, int, str]] | None = None) -> int:
    if st.over or not st.stack:
        raise ValueError("当前没有可提交的操作")
    messages, st.log = st.log, None
    original_ledger = st.ledger
    if "dice-tower-2024" in st.promo_packs:
        st.ledger = []
    entries = []
    frame_kind = st.stack[-1].kind
    end_by_before = st.end_by
    try:
        combined = _combined_option(st)
        translate_and_step(st, seat, cmd, step=lambda state, opt: _public_step(state, opt, entries, step_sink))
        public_reveals = _promotion_team_reveals(st)
    finally:
        st.log = messages
        st.ledger = original_ledger
    previous = len(messages)
    if frame_kind == "action_draft":
        if st.action_draft is None:
            messages.append(f"{turn:03d} · 所有玩家完成行动卡轮抽；两张变体替换对应基础卡，动物卡第1槽，其余随机排列，全部I面。")
        return previous
    if combined:
        entries = [combined.label + (entries[0][len("结算效果"):] if entries and entries[0].startswith("结算效果（") else "")]
    prefix = "[AI辅助] " if cmd.get("mode") == "ai-assist" else ""
    for detail in entries:
        messages.append(f"{turn:03d} · {prefix}{names[seat]} {detail}")
    for owner, (revealed, found) in public_reveals:
        shown = "、".join(_public_card_ref(st, cid) for cid in revealed) if revealed else "无"
        result = f"人物赞助商{_public_card_ref(st, found)}入手" if found else "未找到人物赞助商"
        messages.append(f"{turn:03d} · {names[owner]} 的宣传团队公开翻牌 {shown}，{result}")
    if end_by_before is None and st.end_by is not None:
        who_idx = int(st.end_by)
        who_name = names[who_idx] if 0 <= who_idx < len(names) else f"第{who_idx + 1}席"
        rem = _projected_final_left(st)
        if rem >= st.n:
            messages.append(
                f"{turn:03d} · 休息阶段触发终局（{who_name} 过线 ≥100 分）：所有玩家各有最后 1 回合（剩余 {rem} 个最后回合）。"
            )
        else:
            messages.append(
                f"{turn:03d} · 回合结束触发终局（{who_name} 过线 ≥100 分）：其余玩家各有最后 1 回合（剩余 {max(1, rem)} 个最后回合）。"
            )
    if st.over:
        raw_scores = st.scores if st.scores is not None else [pl.victory_points for pl in st.players]
        summary_parts = [f"{names[i]} {int(raw_scores[i]) + 100} 分" for i in range(st.n)]
        messages.append(f"{turn:03d} · 终局计分完成（100分制）：{'，'.join(summary_parts)}。")
    return previous


def _effective_head(events: list[dict[str, Any]], at: int) -> int:
    while at > 0:
        ev = events[at - 1]
        undo_to = ev.get("undoTo")
        if undo_to is None or ev.get("objectiveOnly"):
            break
        at = int(undo_to)
    return at


def _information_boundary(before: S.State, after: S.State, cmd: dict[str, Any] | None = None) -> str:
    if before.rng.getstate() != after.rng.getstate():
        return "已经触发随机洗牌或抽牌，不能撤回到此之前"
    if before.deck != after.deck:
        return "已经抽牌、翻牌或补充展示区"
    for a, b in zip(after.display, before.display):
        if a is not None and a != b:
            return "已经抽牌、翻牌或补充展示区"
    if before.final_deck != after.final_deck or before.final_discard != after.final_discard:
        return "终局计分卡牌信息或选择已更新"
    if before.base_project_deck != after.base_project_deck or before.base_projects != after.base_projects:
        return "已经揭示原先未知的牌或项目信息"
    if after.stack and after.stack[-1].kind == "scavenging" and (not before.stack or before.stack[-1].kind != "scavenging"):
        return "已经查看食腐搜牌候选"
    if before.stack and before.stack[-1].kind == "marine_hunter_proof" and cmd and cmd.get("choice") == "reveal":
        return "已经公开原先私密的手牌证明"
    if any(cards for _, (cards, _) in _promotion_team_reveals(after)):
        return "已经公开翻牌揭示卡牌"
    return ""


def _rollback_boundary(before: S.State, after: S.State, cmd: dict[str, Any], who: int) -> str:
    if before.over or after.over:
        return "对局已结束"
    if before.action_draft is not None or after.action_draft is not None:
        return "开局、休息或终局流程不能按普通行动撤回"
    if not before.stack or not after.stack:
        return "当前阶段不能撤回普通行动"
    if before.stack[-1].kind in ("setup_keep", "final_scoring") or after.stack[-1].kind in ("setup_keep", "final_scoring"):
        return "开局、休息或终局流程不能按普通行动撤回"
    if any(f.kind == "break" for f in before.stack) or any(f.kind == "break" for f in after.stack):
        return "开局、休息或终局流程不能按普通行动撤回"
    if before.current != after.current:
        return "回合已经结束或交给下一位玩家"
    if engine.to_move(before) != who:
        return "已经进入其他玩家的操作阶段"
    if engine.to_move(after) != who:
        return "已将操作交给其他玩家"
    info = _information_boundary(before, after, cmd)
    if info:
        return info
    for j in range(before.n):
        if j != who and (after.players[j].hand != before.players[j].hand or after.players[j].final_cards != before.players[j].final_cards):
            return "涉及其他玩家的隐藏信息，不能撤回"
    return ""


def _undo_targets(states: list[S.State], events: list[dict[str, Any]], who: int) -> tuple[int, int, bool, str]:
    step_target, restart_target = -1, -1
    if not states or len(states) != len(events) + 1 or who < 0 or who >= states[-1].n:
        return step_target, restart_target, False, "当前没有可撤回的操作"
    st = states[-1]
    if st.over:
        return step_target, restart_target, False, "对局已结束，不能撤回"
    if st.action_draft is not None:
        return step_target, restart_target, False, "行动卡轮抽提交后不可撤回"
    if not st.stack:
        return step_target, restart_target, False, "当前没有可撤回的操作"
    if st.stack[-1].kind == "setup_keep":
        return step_target, restart_target, False, "开局保留手牌阶段不能撤回"
    if st.stack[-1].kind == "final_scoring" or any(f.kind == "break" for f in st.stack):
        return step_target, restart_target, False, "休息或终局阶段不能撤回普通行动"
    if engine.to_move(st) != who:
        return step_target, restart_target, False, "现在不是你的行动阶段"

    reason = ""
    h = _effective_head(events, len(events))
    while h > 0:
        ev = events[h - 1]
        ev_cmd = ev.get("command") or {}
        if ev.get("objectiveOnly") or int(ev_cmd.get("player", -1)) != who:
            reason = "已经进入其他玩家的操作阶段"
            break
        stop = _rollback_boundary(states[h - 1], states[h], ev_cmd, who)
        if stop:
            reason = stop
            break
        if step_target < 0:
            step_target = h - 1
        restart_target = h - 1
        h = _effective_head(events, h - 1)
    if not reason:
        reason = "没有更早的可撤回步骤"
    return step_target, restart_target, False, reason


def _valid_force_undo_targets(events: list[dict[str, Any]]) -> set[int]:
    targets: set[int] = set()
    h = _effective_head(events, len(events))
    while h > 0:
        prev = _effective_head(events, h - 1)
        targets.add(h - 1)
        targets.add(prev)
        h = prev
    return targets


def _apply_undo_to_room(
    states: list[S.State],
    turns: list[int],
    events: list[dict[str, Any]],
    seat: int,
    cmd: dict[str, Any],
    *,
    allow_force: bool = False,
) -> tuple[S.State, int, int, bool]:
    mode = str(cmd.get("mode") or "")
    if mode == "venom-restart":
        raise ValueError("Python 引擎已前置校验毒液费用，无需修订回合")
    if mode in ("force-step", "force-to"):
        if not allow_force:
            raise ValueError("强制撤回必须通过专用强制撤回流程执行")
        raw_target = str(cmd.get("target") or "").strip()
        try:
            target = int(raw_target)
        except Exception:
            raise ValueError("强制撤回缺少有效的目标序号") from None
        valid_targets = _valid_force_undo_targets(events)
        if target < 0 or target >= len(states) or target not in valid_targets:
            raise ValueError(f"强制撤回目标 {target} 不在当前有效对局路径上")
        return S.clone(states[target]), turns[target], target, False
    step_target, restart_target, objective_only, reason = _undo_targets(states, events, seat)
    if mode == "step":
        target = step_target
    elif mode == "turn":
        target = restart_target
    else:
        raise ValueError("请选择撤回上一步或重置可撤回部分")
    if target < 0:
        raise ValueError(f"不能撤回：{reason}")
    nxt = S.clone(states[target])
    t_next = turns[target]
    return nxt, t_next, target, objective_only


def _maybe_replay_legacy_base_uni_order(
    st: S.State,
    seat: int,
    cmd: dict[str, Any],
    entries: list[dict[str, Any]],
    step_sink: list[tuple[str, int, str]],
) -> None:
    """Backward-compatibility shim for pre-Issue-#3 saves replayed in `_handle_rebuild_room`.

    Before Issue #3, base universities resolved reputation immediately before map-slot rewards.
    If an existing save recorded e.g. `upgrade` directly after taking a 2nd base university
    (without a `reef` order choice), auto-step the legacy order (`reputation` first, then map
    reward) and emit the exact `reef` steps into `step_sink` so both Python and Rust ParityEnv
    replay the legacy save bit-for-bit without affecting any live games.
    """
    _ORDER_VERBS = ("reef", "done", "use_track_tile", "harbor", "return_stored")
    choice_s = str(cmd.get("choice") or "")
    target_s = str(cmd.get("target") or "")
    target_verb = ""
    if target_s.startswith("["):
        try:
            parsed = json.loads(target_s)
            if isinstance(parsed, list) and parsed:
                target_verb = str(parsed[0])
        except Exception:
            target_verb = ""
    if target_verb in _ORDER_VERBS:
        return
    if cmd.get("kind") == "choice" and (choice_s.startswith("pyopt:") or choice_s.isdigit()) and not target_verb:
        return
    _LEGACY_FIRST_SOURCES = frozenset({"hand", "science_rep", "build", "partner_zoo"})
    for _ in range(4):
        if not st.stack:
            return
        top = st.stack[-1]
        if top.kind != "marine_reef_order" or "items" not in top.data:
            return
        items = top.data.get("items") or []
        opts = engine.legal_options(st)
        pick_opt = next((o for o in opts if o.key == ("done",)), None) if len(opts) == 1 else None
        if pick_opt is None:
            if top.player != seat and cmd.get("kind") != "action":
                return
            rep_item_idx = next(
                (
                    i
                    for i, it in enumerate(items)
                    if isinstance(it, dict) and str(it.get("source") or "") in _LEGACY_FIRST_SOURCES
                ),
                None,
            )
            if rep_item_idx is None:
                return
            pick_opt = next(
                (o for o in opts if o.key and o.key[0] == "reef" and o.key[-1] == rep_item_idx),
                None,
            )
            if pick_opt is None:
                pick_opt = next((o for o in opts if o.key == ("done",)), None)
        if pick_opt is None:
            return
        _public_step(st, pick_opt, entries, step_sink)
        # If Python still sits on a 1-item `marine_reef_order` (remaining map reward),
        # auto-step that single confirmation frame too (tagged `skip:` for Rust ParityEnv!).
        if st.stack and st.stack[-1].kind == "marine_reef_order" and len(st.stack[-1].data.get("items") or ()) == 1:
            rem_opts = engine.legal_options(st)
            rem_opt = next((o for o in rem_opts if o.key and o.key[0] == "reef"), None)
            if rem_opt is not None:
                _public_step(st, rem_opt, entries, step_sink)


def _order_frame_item_count(frame: S.Frame) -> int:
    if frame.kind == "marine_reef_order":
        return len(frame.data.get("items") or ())
    if frame.kind == "marine_project_reward_order":
        has_tok = 1 if frame.data.get("token") is not None else 0
        return has_tok + len(frame.data.get("program") or ())
    return 0


def _probe_same_turn_ok(
    st: S.State,
    seat: int,
    first_cmd: dict[str, Any],
    events: list[dict[str, Any]],
    start_idx: int,
    names: list[str],
    turn_num: int,
) -> bool:
    """Dry-run `first_cmd` and up to 16 subsequent same-seat choice events on a clone.
    Returns True if no ValueError is raised before the next action / undo / seat switch.
    Used exclusively inside `_handle_rebuild_room` to disambiguate pre-audit two-stage
    `marine_project_reward_order` clicks from post-audit flattened menu clicks."""
    probe = S.clone(st)
    try:
        _step_and_log(probe, seat, first_cmd, names, turn_num)
    except Exception:
        return False
    limit = min(len(events), start_idx + 17)
    for j in range(start_idx + 1, limit):
        nc = dict(events[j].get("command") or {})
        nseat = int(nc.get("player", events[j].get("player", 0)))
        if nc.get("kind") != "choice" or nseat != seat:
            break
        nc["player"] = nseat
        try:
            _step_and_log(probe, nseat, nc, names, turn_num)
        except Exception:
            return False
    return True


def _handle_rebuild_room(req: dict[str, Any]) -> dict[str, Any]:
    # Pass 1: strict replay with ZERO legacy shims (100% of post-audit and future saves).
    if not req.get("legacy_pre_issue2"):
        try:
            return _handle_rebuild_room_impl(req, legacy_compat=False, legacy_pre_issue2=False)
        except ValueError:
            pass
        # Pass 2: legacy pre-audit UI/ordering shims with current card data.
        try:
            return _handle_rebuild_room_impl(req, legacy_compat=True, legacy_pre_issue2=False)
        except ValueError:
            pass
    # Pass 3: legacy pre-audit shims + pre-Issue-#2 card data (129/279/482).
    return _handle_rebuild_room_impl(req, legacy_compat=True, legacy_pre_issue2=True)


def _handle_rebuild_room_impl(
    req: dict[str, Any],
    *,
    legacy_compat: bool = False,
    legacy_pre_issue2: bool = False,
) -> dict[str, Any]:
    code = str(req["code"])
    seed = int(req.get("seed") or 0)
    names = list(req["names"])
    options = dict(req.get("options") or {})
    events = list(req.get("events") or [])
    force = bool(req.get("force", False))
    st0 = _new_python_state(seed, names, options, merge_effect_choices=bool(req.get("merge_effect_choices")))
    if legacy_pre_issue2:
        st0._legacy_pre_issue2 = True
        for _p in st0.players:
            _p._legacy_pre_issue2 = True
    eff_seed = _effective_seed(seed)
    t0 = 1 if _is_clean_turn_start(st0) else 0
    states = [st0]
    turns = [t0]
    rounds = [1]
    snaps = [synthesize_go_state(st0, names, options, eff_seed, turn_num=t0, round_num=1)]
    recorded_events: list[dict[str, Any]] = []
    rust_steps: list[list[tuple[str, int, str]]] = [[]]
    # Track 1-remaining-item `marine_reef_order` / `marine_project_reward_order` auto-resolutions
    # and pre-audit two-stage `marine_project_reward_order` menus (`[project, cube]` -> `[project 0, 1]`)
    # ONLY when `legacy_compat=True` (Pass 2/3 fallback for pre-2026-12-29 historical saves).
    legacy_reef_confirms: dict[int, int] = {}
    legacy_reef_history: list[dict[int, int]] = [{}]
    legacy_proj_stage2: dict[int, bool] = {}
    legacy_proj_history: list[dict[int, bool]] = [{}]
    cur = st0
    for idx, ev in enumerate(events):
        cmd = dict(ev.get("command") or {})
        seat = int(cmd.get("player", ev.get("player", 0)))
        cmd["player"] = seat
        if cmd.get("kind") == "undo":
            nxt, t_cur, target, obj_only = _apply_undo_to_room(
                states, turns, recorded_events, seat, cmd, allow_force=True
            )
            if ev.get("undoTo") is not None and int(ev["undoTo"]) != target:
                raise ValueError(f"撤回目标不符合当时的合法范围：{ev['undoTo']} != {target}")
            r_cur = rounds[target] if 0 <= target < len(rounds) else rounds[-1]
            recorded_events.append({"command": cmd, "undoTo": target, "objectiveOnly": obj_only})
            rust_steps.append(list(rust_steps[target]))
            legacy_reef_confirms = dict(legacy_reef_history[target]) if 0 <= target < len(legacy_reef_history) else {}
            legacy_proj_stage2 = dict(legacy_proj_history[target]) if 0 <= target < len(legacy_proj_history) else {}
        elif not legacy_compat:
            nxt = S.clone(cur)
            step_rec: list[tuple[str, int, str]] = []
            _step_and_log(nxt, seat, cmd, names, turns[-1], step_sink=step_rec)
            t_cur = _advance_turn_num(turns[-1], cur, nxt)
            r_cur = _advance_round_num(rounds[-1], cur, nxt)
            recorded_events.append({"command": cmd})
            rust_filtered = [item for item in step_rec if not str(item[0]).startswith("skip:")]
            rust_steps.append(list(rust_steps[-1]) + rust_filtered)
        else:
            nxt = S.clone(cur)
            step_rec = []
            # Absorb legacy 1-item `marine_reef_order` / `marine_project_reward_order` confirmation clicks
            # that effects.py:113 / marine.py now auto-resolve.
            top_cur = nxt.stack[-1] if nxt.stack else None
            c_choice = str(cmd.get("choice") or "")
            c_target = str(cmd.get("target") or "")
            _ORDER_KINDS = ("marine_reef_order", "marine_project_reward_order")
            _ORDER_OR_TOKEN_KINDS = ("marine_reef_order", "marine_project_reward_order", "token")
            is_legacy_reef_confirm = (
                legacy_reef_confirms.get(seat, 0) > 0
                and cmd.get("kind") == "choice"
                and (top_cur is None or top_cur.kind not in _ORDER_OR_TOKEN_KINDS)
                and (
                    (c_choice == "0" and c_target == "")
                    or (
                        c_choice == "pyopt:0"
                        and (
                            c_target in ('["done"]', '["cube"]', '["project"]', '["project", 0]')
                            or (c_target.startswith('["reef",') and c_target.endswith(", 0]"))
                        )
                    )
                )
            )
            # Detect legacy two-stage `marine_project_reward_order` Stage 1 (`[("project",), ("cube",)]`)
            # when `token is not None` and `len(program) > 1` (post-audit flattened menu puts `("cube",)` at 0).
            is_proj_multi = (
                top_cur is not None
                and top_cur.kind == "marine_project_reward_order"
                and top_cur.player == seat
                and top_cur.data.get("token") is not None
                and len(top_cur.data.get("program") or ()) > 1
                and cmd.get("kind") == "choice"
                and len(engine.legal_options(nxt)) > 1
            )
            is_legacy_proj_stage1_defer = False
            if is_proj_multi and not legacy_proj_stage2.get(seat):
                if c_target == '["project"]':
                    is_legacy_proj_stage1_defer = True
                elif c_target == "" and c_choice == "0" and idx + 1 < len(events):
                    ev1 = events[idx + 1].get("command") or {}
                    ev1_choice = str(ev1.get("choice") or "")
                    if (
                        ev1.get("kind") == "choice"
                        and int(ev1.get("player", events[idx + 1].get("player", 0))) == seat
                        and str(ev1.get("target") or "") == ""
                        and ev1_choice.isdigit()
                        and 0 <= int(ev1_choice) < len(top_cur.data.get("program") or ())
                        and not _probe_same_turn_ok(nxt, seat, cmd, events, idx, names, turns[-1])
                    ):
                        is_legacy_proj_stage1_defer = True
                elif c_target == "" and c_choice == "1":
                    if not _probe_same_turn_ok(nxt, seat, cmd, events, idx, names, turns[-1]):
                        cmd_cube = {**cmd, "choice": "0"}
                        if _probe_same_turn_ok(nxt, seat, cmd_cube, events, idx, names, turns[-1]):
                            cmd = cmd_cube
                            c_choice = "0"
            if is_legacy_reef_confirm:
                legacy_reef_confirms[seat] -= 1
                t_cur = turns[-1]
                r_cur = rounds[-1]
                recorded_events.append({"command": cmd})
                rust_steps.append(list(rust_steps[-1]))
            elif is_legacy_proj_stage1_defer:
                legacy_proj_stage2[seat] = True
                t_cur = turns[-1]
                r_cur = rounds[-1]
                recorded_events.append({"command": cmd})
                rust_steps.append(list(rust_steps[-1]))
            else:
                if cmd.get("kind") == "action":
                    legacy_reef_confirms.pop(seat, None)
                    legacy_proj_stage2.pop(seat, None)
                if is_proj_multi and legacy_proj_stage2.get(seat):
                    if c_target == "" and c_choice.isdigit():
                        cmd = {**cmd, "choice": str(int(c_choice) + 1)}
                elif (
                    top_cur is not None
                    and top_cur.kind == "marine_project_reward_order"
                    and top_cur.player == seat
                    and top_cur.data.get("token") is not None
                    and len(top_cur.data.get("program") or ()) == 1
                    and cmd.get("kind") == "choice"
                    and c_target == '["project", 0]'
                ):
                    cmd = {**cmd, "target": '["project"]'}
                _maybe_replay_legacy_base_uni_order(nxt, seat, cmd, [], step_rec)
                top_pre = nxt.stack[-1] if nxt.stack else None
                was_2_item_reef = (
                    top_pre is not None
                    and top_pre.kind in _ORDER_KINDS
                    and top_pre.player == seat
                    and _order_frame_item_count(top_pre) == 2
                    and (top_pre.kind == "marine_project_reward_order" or bool(nxt.merge_effect_choices))
                    and len(engine.legal_options(nxt)) > 1
                )
                _step_and_log(nxt, seat, cmd, names, turns[-1], step_sink=step_rec)
                if legacy_proj_stage2.get(seat):
                    top_post = nxt.stack[-1] if nxt.stack else None
                    still_multi = (
                        top_post is not None
                        and top_post.kind == "marine_project_reward_order"
                        and top_post.player == seat
                        and top_post.data.get("token") is not None
                        and len(top_post.data.get("program") or ()) > 1
                    )
                    if not still_multi:
                        legacy_proj_stage2.pop(seat, None)
                if was_2_item_reef:
                    legacy_reef_confirms[seat] = legacy_reef_confirms.get(seat, 0) + 1
                t_cur = _advance_turn_num(turns[-1], cur, nxt)
                r_cur = _advance_round_num(rounds[-1], cur, nxt)
                recorded_events.append({"command": cmd})
                rust_filtered = [item for item in step_rec if not str(item[0]).startswith("skip:")]
                rust_steps.append(list(rust_steps[-1]) + rust_filtered)
        states.append(nxt)
        turns.append(t_cur)
        rounds.append(r_cur)
        legacy_reef_history.append(dict(legacy_reef_confirms))
        legacy_proj_history.append(dict(legacy_proj_stage2))
        snaps.append(synthesize_go_state(nxt, names, options, eff_seed, turn_num=t_cur, round_num=r_cur))
        cur = nxt

    # RT-61: Monotonic sequence guard — never allow a stale concurrent RebuildRoom snapshot
    # (with fewer events) to silently roll back a newer in-memory `_ROOMS[code]` unless `force=True`.
    prev = _ROOMS.get(code)
    if not force and prev is not None and len(prev.get("events") or ()) > len(recorded_events):
        return {
            "ok": True,
            "stale": True,
            "currentSeq": len(prev["events"]),
            "states": snaps,
        }

    _ROOMS[code] = {
        "seed": eff_seed,
        "names": names,
        "options": options,
        "states": states,
        "turns": turns,
        "rounds": rounds,
        "events": recorded_events,
        "rust_steps": rust_steps,
    }
    return {"ok": True, "stale": False, "currentSeq": len(recorded_events), "states": snaps}


def _handle_undo_status(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    viewer = int(req.get("viewer", -1))
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": True, "undo": {"canUndo": False, "canRestart": False, "reason": "当前没有可撤回的操作"}}
    step_target, restart_target, obj_only, reason = _undo_targets(room["states"], room["events"], viewer)
    undo_payload: dict[str, Any] = {
        "canUndo": step_target >= 0,
        "canRestart": restart_target >= 0,
        "objectiveOnly": obj_only,
        "reason": reason,
    }
    if restart_target >= 0:
        undo_payload["restartTarget"] = restart_target
    return {
        "ok": True,
        "undo": undo_payload,
    }


def _handle_undo_command(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    exp_seq = req.get("expected_seq")
    if exp_seq is not None and len(room["events"]) != int(exp_seq):
        return {"ok": False, "error": f"Python worker 房间 {code} 序号不一致（{len(room['events'])} != {int(exp_seq)}）"}
    cmd = dict(req["command"])
    seat = int(req.get("player", cmd.get("player", 0)))
    cmd["player"] = seat
    allow_force = bool(req.get("allow_force", False))
    try:
        nxt, t_next, target, obj_only = _apply_undo_to_room(
            room["states"], room["turns"], room["events"], seat, cmd, allow_force=allow_force
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    rounds_list = room.setdefault("rounds", [1] * len(room["states"]))
    r_next = rounds_list[target] if 0 <= target < len(rounds_list) else rounds_list[-1]
    go_st = synthesize_go_state(nxt, room["names"], room["options"], room["seed"], turn_num=t_next, round_num=r_next)
    room["states"].append(nxt)
    room["turns"].append(t_next)
    rounds_list.append(r_next)
    room["events"].append({"command": cmd, "undoTo": target, "objectiveOnly": obj_only})
    if "rust_steps" in room:
        room["rust_steps"].append(list(room["rust_steps"][target]))
    return {"ok": True, "state": go_st, "undoTo": target, "objectiveOnly": obj_only}


_PRIVATE_ACTION_FRAMES = frozenset({
    "action_draft",
    "setup_keep",
    "discard_final",
    "discard_hand",
    "ab_pick",
    "ab_resist",
    "ab_pouch",
    "marine_pouch",
    "marine_adapt",
    "map_store_card",
    "marine_hunter_proof",
})


def _handle_apply_command(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    exp_seq = req.get("expected_seq")
    if exp_seq is not None and len(room["events"]) != int(exp_seq):
        return {"ok": False, "error": f"Python worker 房间 {code} 序号不一致（{len(room['events'])} != {int(exp_seq)}）"}
    cmd = dict(req["command"])
    seat = int(req.get("player", cmd.get("player", 0)))
    cmd["player"] = seat
    if cmd.get("kind") == "undo":
        return _handle_undo_command(req)
    cur = room["states"][-1]

    # RT-29: Snapshot legal options before executing command so we return authoritative
    # executedAction {seq, player, pyKey, optionIndex, frameKind, totalOptions}.
    exec_frame_kind = ""
    exec_total_opts = 0
    exec_opt_idx = -1
    exec_py_key = ""
    key_to_idx_before: dict[str, int] = {}
    if cur.stack and cur.stack[-1].kind == "py_project_cube":
        exec_frame_kind = "py_project_cube"
        cubes = [str(c) for c in (cur.stack[-1].data.get("cubes") or ())]
        exec_total_opts = len(cubes)
        ch_s = str(cmd.get("choice") or "")
        if ch_s in cubes:
            exec_opt_idx = cubes.index(ch_s)
            exec_py_key = json.dumps(["project_cube", ch_s], separators=(",", ":"), ensure_ascii=False)
    else:
        try:
            eval_before, seat_frame = _clone_for_seat(cur, seat)
            if seat_frame is not None:
                exec_frame_kind = str(seat_frame.kind)
                if cur.action_draft is not None and seat_frame.kind == "action_draft":
                    opts_before = draft.options(cur, S.Frame("action_draft", seat))
                else:
                    opts_before = engine.legal_options(eval_before)
                exec_total_opts = len(opts_before)
                for oi, o in enumerate(opts_before):
                    k_str = json.dumps(_json_safe(o.key), separators=(",", ":"), ensure_ascii=False)
                    if k_str not in key_to_idx_before:
                        key_to_idx_before[k_str] = oi
        except Exception:
            pass

    nxt = S.clone(cur)
    step_rec: list[tuple[str, int, str]] = []
    try:
        prev_log_len = _step_and_log(nxt, seat, cmd, room["names"], room["turns"][-1], step_sink=step_rec)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    t_next = _advance_turn_num(room["turns"][-1], cur, nxt)
    rounds_list = room.setdefault("rounds", [1] * len(room["states"]))
    r_next = _advance_round_num(rounds_list[-1], cur, nxt)
    go_st = synthesize_go_state(nxt, room["names"], room["options"], room["seed"], turn_num=t_next, round_num=r_next)
    room["states"].append(nxt)
    room["turns"].append(t_next)
    rounds_list.append(r_next)
    room["events"].append({"command": cmd})
    if "rust_steps" in room:
        rust_filtered = [item for item in step_rec if not str(item[0]).startswith("skip:")]
        room["rust_steps"].append(list(room["rust_steps"][-1]) + rust_filtered)
    if not exec_py_key and step_rec:
        exec_py_key = str(step_rec[0][2])
        exec_opt_idx = int(key_to_idx_before.get(exec_py_key, -1))
    added_logs = [str(m) for m in (nxt.log or [])[prev_log_len:]]
    summary = added_logs[0] if added_logs else ""
    resp_out: dict[str, Any] = {"ok": True, "state": go_st, "logs": added_logs, "summary": summary}
    if exec_py_key:
        resp_out["executedAction"] = {
            "seq": len(room["events"]),
            "player": seat,
            "pyKey": exec_py_key,
            "optionIndex": exec_opt_idx,
            "frameKind": exec_frame_kind,
            "totalOptions": exec_total_opts,
            "private": exec_frame_kind in _PRIVATE_ACTION_FRAMES,
        }
    return resp_out


def _handle_delete_room(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req.get("code") or "")
    removed = _ROOMS.pop(code, None) is not None
    return {"ok": True, "removed": removed, "roomsRemaining": len(_ROOMS)}


def _handle_ping(req: dict[str, Any]) -> dict[str, Any]:
    force = bool(req.get("force", False))
    gpu_locked, lock_info = _check_gpu_lock(force=force)
    has_hip = _live_hip_graph_status(gpu_locked)
    return {
        "ok": True,
        "fastforward": os.environ.get("ARKNOVA_FASTFORWARD"),
        "gpuLocked": bool(gpu_locked),
        "gpuLockInfo": lock_info,
        "effectiveDefaultCompute": "cpu" if gpu_locked else "gpu",
        "hasHipGraph": bool(has_hip),
        "arkos20GpuRunning": bool(_ARKOS20_GPU_CLIENT is not None and _ARKOS20_GPU_CLIENT.is_running()),
        "arkos20CpuRunning": bool(_ARKOS20_CPU_CLIENT is not None and _ARKOS20_CPU_CLIENT.is_running()),
        "u22GpuRunning": bool(_U22_GPU_CLIENT is not None and _U22_GPU_CLIENT.is_running()),
        "u22CpuRunning": bool(_U22_CPU_CLIENT is not None and _U22_CPU_CLIENT.is_running()),
        "roomsCached": len(_ROOMS),
    }


def _handle_preview_command(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    cmd = dict(req["command"])
    if cmd.get("kind") in ("undo", "confirmTurn"):
        return {"ok": True, "requiresConfirmation": False, "reason": ""}
    cur = room["states"][-1]
    nxt = S.clone(cur)
    if "dice-tower-2024" in nxt.promo_packs:
        nxt.ledger = []
    seat = int(req.get("player", cmd.get("player", 0)))
    cmd["player"] = seat
    try:
        translate_and_step(nxt, seat, cmd)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    if cur.action_draft is not None or not cur.stack or cur.stack[-1].kind in ("setup_keep", "final_scoring") or any(f.kind == "break" for f in cur.stack):
        return {"ok": True, "requiresConfirmation": False, "reason": ""}
    info_reason = _information_boundary(cur, nxt, cmd)
    if info_reason:
        return {
            "ok": True,
            "requiresConfirmation": True,
            "reason": "此操作会揭示新的卡牌或信息，之后无法撤回到这一步之前。",
        }
    turn_reason = _rollback_boundary(cur, nxt, cmd, seat)
    if turn_reason:
        return {
            "ok": True,
            "requiresConfirmation": True,
            "reason": "此操作会结束当前可撤回阶段或交由其他玩家处理，之后无法撤回到这一步之前。",
        }
    return {"ok": True, "requiresConfirmation": False, "reason": ""}


def _handle_legal_options(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    viewer = int(req.get("viewer", -1))
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": True, "options": []}
    return {"ok": True, "options": legal_options_view(room["states"][-1], viewer)}


def _action_variant_zh(card_id: str) -> str:
    if "_" in card_id:
        act, var = card_id.split("_", 1)
        if act in _ACTION_NAMES and var.isdigit():
            return f"{_ACTION_NAMES[act]}{var}"
    return _ACTION_NAMES.get(card_id, card_id)


_TILE_NAMES_ZH = {
    "money10": "立即 +10 钱币",
    "money_10": "立即 +10 钱币",
    "xtoken3": "立即 +3 X",
    "x_tokens_3": "立即 +3 X",
    "reputation2": "立即 +2 声望",
    "reputation_2": "立即 +2 声望",
    "university": "领取 1 所大学",
    "university_1": "领取 1 所大学",
    "partner_zoo": "领取 1 个合作动物园",
    "partner_zoo_1": "领取 1 个合作动物园",
    "enclosure3": "免费建造 3 格标准饲养区",
    "standard_enclosure_3": "免费建造 3 格标准饲养区",
    "cards3": "从牌库/展示区拿取 3 张牌",
    "draw_cards_3": "从牌库/展示区拿取 3 张牌",
    "multiplier": "放置 1 枚双重标记",
    "multiplier_1": "放置 1 枚双重标记",
    "sponsor": "营销（按等级付钱打赞助商）",
    "marketing": "营销（按等级付钱打赞助商）",
    "ignore_animal_requirements_3": "忽略 3 项动物条件",
    "base_project_requirement_icon_1": "基础保护项目图标 +1",
    "extra_shift_1": "加班（收回 1 名协会事务员）",
    "posturing_3": "姿态（免费建亭至多 3 座）",
    "adaptation_3": "适应 3（抽 3 张终局卡再弃 3 张）",
    "snap_and_hand_limit_1": "精选 1 张展示区牌且手牌上限 +1",
}

_WORKER_TASK_NAMES_ZH = {
    "reputation": "声望格",
    "partner": "合作动物园格",
    "partner_zoo": "合作动物园格",
    "university": "大学格",
    "project": "保护项目格",
}

_CONTINENT_REWARD_ZH = {
    "reputation_1": "1 声望",
    "money_4": "4 钱币",
    "appeal_2": "2 魅力",
    "clever_1": "机灵（行动卡移至 1 号槽）",
    "free_kiosk_or_pavilion": "免费建造贩售亭或休憩亭",
    "kiosk": "免费建造贩售亭",
    "pavilion": "免费建造休憩亭",
}


def _display_slot_zh(st: S.State, slot: int) -> str:
    if isinstance(slot, int) and 0 <= slot < len(st.display) and st.display[slot]:
        return f"展示区第 {slot + 1} 槽「{_public_card(st, str(st.display[slot]))}」"
    return f"展示区第 {int(slot) + 1} 槽"


def _cards_list_zh(st: S.State, cids: Any) -> str:
    return "、".join(f"「{_public_card(st, str(c))}」" for c in cids)


def _format_cells_zh(cells: Any) -> str:
    if not isinstance(cells, (tuple, list)) or not cells:
        return ""
    coords = ",".join(f"({int(c[0])},{int(c[1])})" for c in cells if isinstance(c, (tuple, list)) and len(c) >= 2)
    return f" @ [{coords}]" if coords else ""


def _hint_option_label(st: S.State, frame: S.Frame, opt: S.Option) -> str:
    key = tuple(opt.key or ())
    if not key:
        return opt.label or "默认选项"
    tag = str(key[0])
    fkind = frame.kind

    # 1. Universal interrupts / held-tile / map-rule actions that may appear on ANY frame
    if tag == "use_track_tile" and len(key) >= 2:
        tname = str(key[1])
        return f"使用奖励板块：{_TILE_NAMES_ZH.get(tname, tname)}"
    if tag == "harbor" and len(key) >= 2:
        return f"使用商业港口：弃置「{_public_card(st, str(key[1]))}」获得 3 钱币"
    if tag == "return_stored" and len(key) >= 2:
        return f"从洞穴储藏取回「{_public_card(st, str(key[1]))}」"
    if tag == "repeat":
        act_name = _ACTION_NAMES.get(str((st.turn or {}).get("action") or ""), "")
        return f"使用双重标记：再次执行{act_name}行动"

    # 2. Action draft (rounds 1-2 pick 1 card; round 3 pick final 2 cards)
    if fkind == "action_draft":
        if tag in ("draft", "keep_final") and len(key) >= 3:
            return f"最终保留轮抽行动卡：{_action_variant_zh(str(key[1]))}、{_action_variant_zh(str(key[2]))}"
        if tag == "draft" and len(key) >= 2:
            return f"保留轮抽行动卡：{_action_variant_zh(str(key[1]))}"

    # 3. Private setup/hand/final-card choices (NEVER mask with _public_choice redaction!)
    if fkind == "setup_keep" and tag == "keep" and len(key) >= 2:
        return f"保留起手牌：{_cards_list_zh(st, key[1:])}"
    if fkind == "discard_final" and tag in ("discard", "discard_final") and len(key) >= 2:
        return f"弃置终局计分卡「{_public_card(st, str(key[-1]))}」"
    if fkind == "discard_hand" and tag == "discard" and len(key) >= 2:
        return f"弃置手牌：{_cards_list_zh(st, key[1:])}"
    if tag == "keep" and len(key) >= 2:
        verb = "保留终局计分卡" if fkind == "ab_resist" else "保留"
        return f"{verb}：{_cards_list_zh(st, key[1:])}"

    # 4. Root turn actions & extras
    if tag == "act" and len(key) >= 2:
        base = _public_choice(st, frame, key)
        extras = []
        if len(key) >= 3 and isinstance(key[2], int) and key[2] > 0:
            extras.append(f"X +{key[2]}")
        if len(key) >= 4:
            extras.append(f"弃「{_public_card(st, str(key[-1]))}」+1")
        return base + (f"（{'、'.join(extras)}）" if extras else "")
    if tag == "xtoken" and len(key) >= 2:
        return f"用{_ACTION_NAMES.get(str(key[1]), str(key[1]))}拿取 1 枚 X"

    # 4. Play animals & small display take
    if fkind == "act_animals":
        if tag == "done":
            return "结束动物行动"
        if tag == "skip":
            return "跳过公共小动物领取"
        if tag == "take_small" and len(key) >= 2:
            return f"免费拿取{_display_slot_zh(st, key[1])}"
        cid = _opt_card_id(st, fkind, opt)
        if cid:
            cname = _public_card(st, cid)
            src = f"从{_display_slot_zh(st, key[1])}打出" if "display" in tag and len(key) >= 2 else f"打出「{cname}」"
            if "display" in tag:
                src = f"从展示区第 {int(key[1]) + 1} 槽打出「{cname}」"
            dest = ""
            if len(key) >= 3:
                h = key[2]
                if h == "flock":
                    dest = "（安置到群集动物）"
                elif isinstance(h, int):
                    dest = f"（安置到 #{h + 1} 号住房）"
                elif isinstance(h, (tuple, list)):
                    alloc = "、".join(f"#{int(b) + 1}占{int(n)}格" for b, n in h if isinstance(b, int))
                    dest = f"（安置到水族馆：{alloc}）" if alloc else "（安置到水族馆）"
            mods = []
            for m in key[3:]:
                if m == "extra_payment":
                    mods.append("+2钱忽略条件")
                elif m == "ignore_animal_requirements_3":
                    mods.append("奖励板块忽略条件")
                elif isinstance(m, tuple) and m:
                    if m[0] == "variant_waiver":
                        mods.append("动物1免除条件")
                    else:
                        mods.append(f"伪装「{_public_card(st, str(m[0]))}」")
            mod_txt = f"[{'、'.join(mods)}]" if mods else ""
            return f"{src}{dest}{mod_txt}"

    # 5. Play sponsors
    if fkind == "act_sponsors":
        if tag == "break":
            return _public_choice(st, frame, key)
        if tag == "done":
            return "结束赞助商行动"
        cid = _opt_card_id(st, fkind, opt)
        if cid:
            cname = _public_card(st, cid)
            if tag == "play_display" and len(key) >= 2:
                return f"从展示区第 {int(key[1]) + 1} 槽打出「{cname}」"
            return f"打出「{cname}」"

    # 6. Association tasks & standalone partner/university gains
    if fkind in ("act_association", "gain_partner_zoo", "gain_university"):
        if tag in ("partner", "partner_zoo") and len(key) >= 2:
            return f"领取{_CONTINENT_NAMES.get(str(key[1]), str(key[1]))}合作动物园"
        if tag == "university" and len(key) >= 2:
            return f"领取{_UNIVERSITY_NAMES.get(str(key[1]), str(key[1]))}"
        if tag == "hire_worker":
            return "雇用 1 名协会事务员（放入项目格）"
        if tag == "reputation":
            return "推进声望（+2 声望）"
        if tag == "donate":
            return _public_choice(st, frame, key)
        if tag == "take_card_instead":
            return "免费取 1 张牌代替捐赠"
        if tag == "determination":
            return "果断：先滑动协会卡再执行额外行动"
        if tag == "done":
            return "结束协会行动"
        if tag in ("support", "release", "play_project", "play_release", "play_project_display", "play_release_display", "project") and len(key) >= 2:
            if tag.endswith("_display") and isinstance(key[1], int) and 0 <= key[1] < len(st.display) and st.display[key[1]]:
                p_txt = f"从展示区第 {key[1] + 1} 槽打出并支持「{_public_card(st, str(st.display[key[1]]))}」"
            elif tag.startswith("play_"):
                p_txt = f"打出并支持「{_public_card(st, str(key[1]))}」"
            else:
                p_txt = f"支持保护项目「{_public_card(st, str(key[1]))}」"
            details = []
            if len(key) >= 3 and isinstance(key[2], int):
                details.append(f"第 {key[2]} 档")
            rel_idx = 4 if "release" in tag else None
            if rel_idx is not None and len(key) > rel_idx and isinstance(key[rel_idx], str) and key[rel_idx] not in ("extra_workers",):
                details.append(f"放归「{_public_card(st, key[rel_idx])}」")
            if "extra_workers" in key:
                ew_pos = key.index("extra_workers")
                if ew_pos + 1 < len(key):
                    details.append(f"额外 +{key[ew_pos + 1]} 人")
            return p_txt + (f"（{'、'.join(details)}）" if details else "")

    # 7. Building & sponsor building placement
    if fkind in ("act_build", "free_build", "sponsor_building"):
        if tag == "done":
            return "结束建造行动"
        if tag == "skip":
            return "跳过建造"
        if tag in ("build", "engineer", "build_extra", "place") and len(key) >= 4:
            bname = _BUILDING_NAMES.get(str(key[1]), str(key[1]))
            sz = f" {key[2]} 格" if str(key[1]) == "enclosure" else ""
            prefix = "工程师复制 " if tag == "engineer" else ("额外建造 " if tag == "build_extra" else ("免费建造 " if tag == "place" else "建造 "))
            return f"{prefix}{sz}{bname}{_format_cells_zh(key[3])}"
        if tag in ("place", "sponsor_building") and len(key) >= 2:
            sp_cid = str(frame.data.get("card") or "")
            sp_name = f"「{_public_card(st, sp_cid)}」独有建筑" if sp_cid else "独有建筑"
            return f"放置{sp_name}{_format_cells_zh(key[1])}"

    # 8. Cards / draw / snap / digging / upgrade / conservation tile
    if tag == "upgrade" and len(key) >= 2:
        return f"升级{_ACTION_NAMES.get(str(key[1]), str(key[1]))}到 II 级"
    if tag == "worker":
        return "解锁 1 名协会事务员"
    if fkind == "conservation_tile":
        if tag == "money":
            return "领取 5 钱币（保留公共奖励板块）"
        if tag == "appeal":
            return "领取 1 魅力（保留公共奖励板块）"
        if len(key) >= 2:
            tkey = str(key[1])
            return f"领取保护奖励板块：{_TILE_NAMES_ZH.get(tkey, tkey)}"
    if tag == "deck":
        return "从牌库抽 1 张"
    if tag == "deck_remaining":
        return "剩余全部从牌库摸取"
    if tag == "draw":
        return "按强度取牌"
    if tag == "display" and len(key) >= 2:
        return f"拿取{_display_slot_zh(st, key[1])}"
    if tag == "snap" and len(key) >= 2:
        return f"精选{_display_slot_zh(st, key[1])}"
    if tag == "snap_two" and len(key) >= 3:
        return f"双精选：{_display_slot_zh(st, key[1])} 与 {_display_slot_zh(st, key[2])}"
    if tag == "take" and len(key) >= 2:
        if isinstance(key[1], int):
            return f"拿取{_display_slot_zh(st, key[1])}"
        return f"拿取「{_public_card(st, str(key[1]))}」"
    if tag == "pick" and len(key) >= 2:
        return f"保留「{_public_card(st, str(key[1]))}」"
    if tag == "replenish":
        return "补满展示区并继续精选"
    if tag == "discard_display" and len(key) >= 2:
        return f"弃置{_display_slot_zh(st, key[1])}并补牌"
    if tag == "discard_hand" and len(key) >= 2:
        return f"弃置手牌「{_public_card(st, str(key[1]))}」"
    if tag == "pay":
        return "支付钱币执行机灵"
    if tag == "clever" and len(key) >= 2:
        return f"机灵：将{_ACTION_NAMES.get(str(key[1]), str(key[1]))}移至 1 号槽"
    if tag == "multiplier" and len(key) >= 2:
        return f"将双重标记放到{_ACTION_NAMES.get(str(key[1]), str(key[1]))}"
    if tag == "boost_high":
        return "推动行动卡移至 5 号槽"
    if tag == "boost_low":
        return "推动行动卡移至 1 号槽"

    # 9. Sponsors mode / extras / trade / marine sponsor prompts
    if fkind == "sponsors_mode":
        if tag == "sponsor_money_mode":
            return "赞助商收入分支：推进休息并获得钱币"
        if tag == "sponsor_play_mode":
            return "赞助商出牌分支：打出赞助商牌"
    if fkind in ("sponsors_extra_before", "sponsors_extra_after", "paid_sponsor", "marine_trade"):
        if tag == "skip":
            return "保留到行动后" if fkind == "sponsors_extra_before" else "跳过本次额外效果"
        if tag == "sponsor_discard_money" and len(key) >= 2:
            return f"弃置「{_public_card(st, str(key[1]))}」获得 4 钱币"
        if tag == "sponsor_discard_coupon" and len(key) >= 2:
            return f"弃置「{_public_card(st, str(key[1]))}」使下张赞助商等级 -2"
        if tag == "sponsor_discard_play" and len(key) >= 3:
            return f"弃置「{_public_card(st, str(key[1]))}」并打出「{_public_card(st, str(key[2]))}」"
        if tag == "sponsor_discard_snap" and len(key) >= 2:
            disc_name = _public_card(st, str(key[1]))
            if len(key) >= 3 and isinstance(key[2], int) and 0 <= key[2] < len(st.display) and st.display[key[2]]:
                return f"弃置「{disc_name}」精选{_display_slot_zh(st, key[2])}"
            return f"弃置「{disc_name}」（展示区无赞助商）"
        trade_zh = {
            "x_for_money": "1 X 兑换 5 钱币",
            "money_for_x": "5 钱币兑换 1 X",
            "x_for_reputation": "1 X 兑换 1 声望",
            "money_for_reputation": "5 钱币兑换 1 声望",
        }
        if tag in trade_zh:
            return trade_zh[tag]

    # 10. Marine / map / ability sub-windows
    if tag == "sell" and len(key) >= 2:
        return f"出售手牌「{_public_card(st, str(key[1]))}」"
    if tag == "tuck" and len(key) >= 2:
        return f"育儿袋垫入「{_public_card(st, str(key[1]))}」"
    if tag == "store_card" and len(key) >= 2:
        return f"存入洞穴储藏「{_public_card(st, str(key[1]))}」"
    if tag == "rescue" and len(key) >= 2:
        return f"救护「{_public_card(st, str(key[1]))}」进入救助站"
    if tag in ("glide", "pouch", "adapt", "shark_attack"):
        names = _cards_list_zh(st, key[1:])
        if tag == "glide":
            return f"滑翔弃置：{names}" if names else "跳过滑翔弃牌"
        if tag == "pouch":
            return f"育儿袋垫入：{names}" if names else "不垫入手牌"
        if tag == "adapt":
            return f"弃置终局计分卡：{names}"
        if tag == "shark_attack":
            return f"鲨鱼袭击目标：{names}" if names else "跳过鲨鱼袭击"
    if tag == "mark" and len(key) >= 2:
        return f"标记{_display_slot_zh(st, key[1])}"
    if tag == "return_worker" and len(key) >= 2:
        t_lbl = _WORKER_TASK_NAMES_ZH.get(str(key[1]), str(key[1]))
        return f"加班：从{t_lbl}收回 1 名协会事务员"
    if tag == "sawing" and len(key) >= 2:
        return f"削减空标准饲养区{_format_cells_zh(key[1])}"
    if tag == "expand_enclosure" and len(key) >= 3:
        return f"免费扩建 #{int(key[1]) + 1} 号饲养区{_format_cells_zh(key[2])}"
    if tag == "claim_continent" and len(key) >= 3:
        c_zh = _CONTINENT_NAMES.get(str(key[1]), str(key[1]))
        r_zh = _CONTINENT_REWARD_ZH.get(str(key[2]), str(key[2]))
        return f"移除{c_zh}标记：领取{r_zh}"
    if tag == "copy_uncovered_bonus" and len(key) >= 2:
        return f"考古学家：领取未覆盖格奖励{_format_cells_zh(key[1])}"
    if tag == "copy" and len(key) >= 2:
        return f"共生：复制「{_public_card(st, str(key[1]))}」能力"
    if tag == "discard_person" and len(key) >= 2:
        return f"远征：弃置「{_public_card(st, str(key[1]))}」获得 1 保护点数"
    if tag == "dive":
        return "远征：蛙潜 3 张牌找赞助商"
    if tag == "reveal":
        return "展示手牌证明无动物并执行狩猎"
    if tag == "search" and len(key) >= 2:
        return f"搜索首张 {key[1]} 图标牌"
    if tag == "kind" and len(key) >= 2:
        return "选择小型动物加成（≤2 格 +2 魅力）" if key[1] == "small" else "选择大型动物加成（≥4 格 +4 魅力）"
    if fkind == "okapi_stable":
        return "花 1 枚标记并按等级打出赞助商" if tag == "yes" else "暂不使用霍加狓棚厩"
    if fkind == "marine_animals_reputation":
        return "动物 II：先获得 1 声望" if tag == "reputation" else "放弃 1 声望直接选动物"
    if fkind == "marine_glide_reward":
        return {"reputation": "滑翔奖励：+1 声望", "appeal": "滑翔奖励：+2 魅力", "kiosk": "滑翔奖励：免费建贩售亭"}.get(tag, tag)
    if fkind == "ab_pilfer_pick" and len(key) >= 2:
        return f"偷窃目标：第 {int(key[1]) + 1} 席"
    if fkind == "ab_hypnosis_pick" and len(key) >= 2:
        return f"催眠目标：第 {int(key[1]) + 1} 席"
    if fkind == "ab_pilfer":
        return "交出 1 张随机手牌" if tag == "card" else "支付至多 5 钱币"
    if fkind in ("move_animals", "move_aquarium") and tag in ("move", "migrate_aquarium") and len(key) >= 2:
        return f"迁入「{_public_card(st, str(key[1]))}」"
    if fkind in ("marine_reconstruct_lift", "marine_reconstruct_place"):
        if tag == "lift" and len(key) >= 2:
            return f"重建：抬起建筑{_format_cells_zh(key[1])}"
        if tag == "relocate_selected":
            return "开始放置已选重建建筑"
        if tag == "cancel_relocation":
            return "取消重建并恢复原位"
        if tag == "relocate_building" and len(key) >= 3:
            return f"重建放置 #{int(key[1]) + 1} 号建筑{_format_cells_zh(key[2])}"
    if fkind == "marine_reef_order" and tag == "reef" and len(key) >= 3 and isinstance(key[-1], int):
        items = frame.data.get("items") or ()
        idx_i = int(key[-1])
        if 0 <= idx_i < len(items):
            desc = _describe_marine_item(st, idx_i, items[idx_i])
            if desc.get("op") == "gain":
                return f"先结算「{_public_card(st, desc.get('source', ''))}」：{desc.get('resource')} +{desc.get('amount')}"
            if desc.get("source"):
                return f"先结算「{_public_card(st, desc['source'])}」：{desc.get('op')}"
    if fkind == "marine_project_reward_order":
        if tag == "project":
            return "先领取保护项目奖励" if len(key) == 1 else f"先领取项目第 {int(key[1]) + 1} 项奖励"
        if tag == "cube":
            return "先移走地图方块并领奖"
    if fkind == "token" and tag == "token":
        return opt.label or "结算左缘方块奖励"

    base_choice = _public_choice(st, frame, key)
    if base_choice:
        return base_choice
    if tag == "skip":
        return "跳过当前可选效果"
    if tag == "done":
        return "结束当前阶段"
    if opt.label:
        return opt.label
    return json.dumps(_json_safe(key), ensure_ascii=False)


def _eval_terminal_summary(st: S.State, seat: int) -> tuple[float, float, float, float]:
    """Return `(win_prob, exp_rank, slot_min, hybrid_val)` for a finished game state."""
    n = int(st.n)
    slots = _HYBRID_RANK_SLOTS.get(n, (1.0, -1.0))
    s_min = float(slots[-1])
    scores = [100 + int(p.victory_points) for p in st.players]
    tbs = [int(p.projects_supported) for p in st.players]
    order = sorted(range(n), key=lambda i: (scores[i], tbs[i]), reverse=True)
    my_key = (scores[seat], tbs[seat])
    tied = [i for i in range(n) if (scores[i], tbs[i]) == my_key]
    better = sum(1 for i in range(n) if (scores[i], tbs[i]) > my_key)
    rank_positions = list(range(better, better + len(tied)))
    avg_rank = sum(r + 1 for r in rank_positions) / float(len(rank_positions))
    avg_slot = sum(slots[r] for r in rank_positions) / float(len(rank_positions))
    win_prob = (1.0 / float(len(tied))) if better == 0 else 0.0
    return win_prob, avg_rank, s_min, avg_slot


def _handle_ppo_hint(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seat = int(req["seat"])
    top_k = max(1, min(5, int(req.get("topK") or 3)))
    eval_only = bool(req.get("evalOnly"))
    at_seq_raw = req.get("atSeq")
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}

    requested_compute, compute_mode, gpu_locked, gpu_lock_info, degraded_reason = _resolve_effective_compute(
        req.get("compute")
    )

    states_list = room["states"]
    if eval_only:
        at_seq = (len(states_list) - 1) if at_seq_raw is None else int(at_seq_raw)
        if at_seq < 0 or at_seq >= len(states_list):
            return {"ok": False, "error": f"无效的 atSeq={at_seq}（有效范围 0..{len(states_list) - 1}）"}
        cur = states_list[at_seq]
        turn_num = int(room["turns"][at_seq]) if at_seq < len(room["turns"]) else int(req.get("turn") or 0)
        n_p = int(cur.n)
        if n_p not in PPO_CHECKPOINTS:
            return {"ok": False, "error": f"python-ppo 仅支持 2/3/4 人模型，当前人数：{n_p}"}
        if seat < 0 or seat >= n_p:
            return {"ok": False, "error": f"无效席位 {seat}"}

        if cur.over:
            wp, er, s_min, h_val = _eval_terminal_summary(cur, seat)
            _ckpt, tag, policy_label = _resolve_ppo_checkpoint(cur, seat)
            vobs_term = {"winrate": round(wp, 5), "v_win_mean": round(h_val, 5), "exp_rank": round(er, 3), "source": "terminal"}
            return {
                "ok": True,
                "advice": {
                    "player": seat,
                    "turn": turn_num,
                    "method": f"Python PPO 终局评估（{policy_label} · {n_p}人 · evalOnly）",
                    "recommendations": [],
                    "warnings": [],
                    "needsUndo": False,
                },
                "hintMeta": {
                    "model": tag,
                    "modelLabel": policy_label,
                    "budget": "low",
                    "budgetLabel": "low · evalOnly",
                    "compute": compute_mode,
                    "requestedCompute": requested_compute,
                    "effectiveCompute": compute_mode,
                    "gpuLocked": gpu_locked,
                    "gpuLockInfo": gpu_lock_info,
                    "hipGraph": False,
                    "degradedReason": degraded_reason,
                    "searched": False,
                    "smartSkipped": False,
                    "verified": False,
                    "beliefQueried": False,
                    "beliefApplied": False,
                    "beliefFinalWeightedWorlds": 0,
                    "beliefHandWeightedWorlds": 0,
                    "fallback": False,
                    "fallbackReason": None,
                    "fallbackModel": None,
                    "evalOnly": True,
                    "evaluatedSeq": at_seq,
                    "evalPerspective": "you",
                    "winratePct": round(wp * 100.0, 2),
                    "rootSearchWinPct": None,
                    "rootSearchQ": None,
                    "valueRaw": round(h_val, 4),
                    "expectedRank": round(er, 2),
                    "slotMin": round(s_min, 4),
                    "nPlayers": n_p,
                    "valueKind": "hybrid_rank",
                    "vObs": vobs_term,
                    "searchStats": {"wall_ms": 0.0},
                    "candidates": [],
                    "allCandidates": [],
                },
            }

        eval_cur = cur
        if eval_cur.stack and eval_cur.stack[-1].kind == "py_project_cube":
            eval_cur = S.clone(eval_cur)
            eval_cur.stack.pop()
            eval_cur.cached_options = None
            eval_cur._cached_legal = None

        bot, _ckpt, tag, policy_label = _get_ppo_bot_for_state(eval_cur, seat, compute=compute_mode)
        fallback_reason = ""
        fallback_model = ""
        warnings_ev: list[str] = []
        if degraded_reason:
            warnings_ev.append("检测到训练任务正在持锁占用 GPU，本次盘面评估已自动安全降级至 CPU。")
        ev_res: dict[str, Any] | None = None
        if isinstance(bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter)):
            ev_res = bot.eval_vobs_perspective(
                eval_cur,
                seat,
                room_code=code,
                room=room,
                at_seq=at_seq,
                compute=compute_mode,
            )
            if ev_res is None:
                src_name = "Arkos 2.2 Universal" if isinstance(bot, _U22WSLBotAdapter) else "Arkos 2.2"
                fallback_reason = str(getattr(bot, "last_fallback_reason", "") or f"{src_name} evalOnly fallback")
                fallback_model = "arkos-1.9-universal-600m"
                warnings_ev.append(f"{src_name} evalOnly 同步回退（已切换至 Arkos 1.9 Universal 零泄密评估）：{fallback_reason}")
                u19_bot = _load_ppo_bot_from_path(ARKOS_19_UNIVERSAL_600M, compute=compute_mode)
                ev_res = u19_bot.eval_vobs_perspective(
                    eval_cur,
                    seat,
                    det_seed=20261600 ^ ((int(room.get("seed") or 0) * 131 + at_seq * 17 + seat) & 0xFFFFFFFFFFFFFFFF),
                )
        elif isinstance(bot, _U19WSLBotAdapter):
            ev_res = bot.eval_vobs_perspective(
                eval_cur,
                seat,
                det_seed=20261600 ^ ((int(room.get("seed") or 0) * 131 + at_seq * 17 + seat) & 0xFFFFFFFFFFFFFFFF),
            )
        else:
            _c, sf = _clone_for_seat(eval_cur, seat)
            if sf is None:
                return {"ok": False, "error": "当前模型不支持非行动席位 evalOnly 评估"}
            opts_fb = engine.legal_options(_c)
            _p, fv = bot.probabilities(_c, opts_fb)
            wp_fb, er_fb, sm_fb = _ppo_rank_summary(float(fv), n_p)
            ev_res = {
                "val": float(fv),
                "winrate": wp_fb,
                "exp_rank": er_fb,
                "slot_min": sm_fb,
                "v_obs": {"winrate": round(wp_fb, 5), "v_win_mean": round(float(fv), 5), "source": "v_obs"},
                "wall_ms": 0.0,
            }

        vobs_ev = ev_res.get("v_obs") if isinstance(ev_res.get("v_obs"), dict) else None
        val_ev = float(vobs_ev["v_win_mean"]) if (vobs_ev and vobs_ev.get("v_win_mean") is not None) else float(ev_res.get("val", 0.0))
        wp_def, er_def, s_min_ev = _ppo_rank_summary(val_ev, n_p)
        if vobs_ev is not None and vobs_ev.get("winrate") is not None:
            wp_ev = max(0.0, min(1.0, float(vobs_ev["winrate"])))
        elif ev_res.get("winrate") is not None:
            wp_ev = max(0.0, min(1.0, float(ev_res["winrate"])))
        else:
            wp_ev = wp_def
        if vobs_ev is not None and vobs_ev.get("exp_rank") is not None:
            er_ev = float(vobs_ev["exp_rank"])
        elif ev_res.get("exp_rank") is not None:
            er_ev = float(ev_res["exp_rank"])
        else:
            er_ev = er_def
        wall_ev = float(ev_res.get("wall_ms") or 0.0)
        return {
            "ok": True,
            "advice": {
                "player": seat,
                "turn": turn_num,
                "method": f"Python PPO 静默盘面评估（{policy_label} · {n_p}人 · evalOnly）",
                "recommendations": [],
                "warnings": warnings_ev,
                "needsUndo": False,
            },
            "hintMeta": {
                "model": tag,
                "modelLabel": policy_label,
                "budget": "low",
                "budgetLabel": "low · evalOnly",
                "compute": compute_mode,
                "requestedCompute": requested_compute,
                "effectiveCompute": compute_mode,
                "gpuLocked": gpu_locked,
                "gpuLockInfo": gpu_lock_info,
                "hipGraph": False,
                "degradedReason": degraded_reason,
                "searched": False,
                "smartSkipped": False,
                "verified": False,
                "beliefQueried": False,
                "beliefApplied": False,
                "beliefFinalWeightedWorlds": 0,
                "beliefHandWeightedWorlds": 0,
                "fallback": bool(fallback_reason),
                "fallbackReason": fallback_reason or None,
                "fallbackModel": fallback_model or None,
                "evalOnly": True,
                "evaluatedSeq": at_seq,
                "evalPerspective": "you",
                "winratePct": round(wp_ev * 100.0, 2),
                "rootSearchWinPct": None,
                "rootSearchQ": None,
                "valueRaw": round(val_ev, 4),
                "expectedRank": round(er_ev, 2),
                "slotMin": round(s_min_ev, 4),
                "nPlayers": n_p,
                "valueKind": "hybrid_rank",
                "vObs": vobs_ev,
                "searchStats": {"wall_ms": round(wall_ev, 2)},
                "candidates": [],
                "allCandidates": [],
            },
        }

    # RT-34: Honor `atSeq` on non-evalOnly `/hint` as well!
    at_seq = (len(states_list) - 1) if at_seq_raw is None else int(at_seq_raw)
    if at_seq < 0 or at_seq >= len(states_list):
        return {"ok": False, "error": f"无效的 atSeq={at_seq}（有效范围 0..{len(states_list) - 1}）"}
    cur = states_list[at_seq]
    if cur.over:
        return {"ok": False, "error": "对局已结束"}
    if not cur.stack:
        return {"ok": False, "error": "当前无可执行决策"}

    turn_num = int(room["turns"][at_seq]) if at_seq < len(room["turns"]) else int(req.get("turn") or 0)
    cube_by_opt_idx: dict[int, str] | None = None
    if cur.stack[-1].kind == "py_project_cube":
        if cur.stack[-1].player != seat:
            return {"ok": False, "error": "请在轮到自己选择时查看提示"}
        cubes_list = [str(c) for c in (cur.stack[-1].data.get("cubes") or ())]
        opt_map = dict(cur.stack[-1].data.get("options_by_cube") or {})
        if not cubes_list:
            return {"ok": False, "error": "当前无可选项目方块"}
        eval_st = S.clone(cur)
        eval_st.stack.pop()
        eval_st.cached_options = None
        eval_st._cached_legal = None
        if not eval_st.stack:
            return {"ok": False, "error": "当前无可执行决策"}
        seat_frame = eval_st.stack[-1]
        if eval_st.n not in PPO_CHECKPOINTS:
            return {"ok": False, "error": f"python-ppo 仅支持 2/3/4 人模型，当前人数：{eval_st.n}"}
        opts = engine.legal_options(eval_st)
        mapped: dict[int, str] = {}
        for cid_cube in cubes_list:
            want_json = opt_map.get(cid_cube)
            if want_json is None:
                continue
            for oi, o in enumerate(opts):
                if oi not in mapped and _json_safe(o.key) == want_json:
                    mapped[oi] = cid_cube
                    break
        if mapped:
            cube_by_opt_idx = mapped
        else:
            cid0 = cubes_list[0]
            return {
                "ok": True,
                "advice": {
                    "player": seat,
                    "turn": turn_num,
                    "method": "Python 确定性规则提示（移走左缘项目方块）",
                    "recommendations": [{
                        "command": {"kind": "choice", "choice": cid0},
                        "label": f"移走项目方块：{_project_cube_label_zh(cid0)}",
                        "score": 100.0,
                        "reasons": ["未匹配到对应引擎选项，按左缘默认方块回退。"],
                    }],
                    "warnings": [],
                    "needsUndo": False,
                },
            }
    else:
        if cur.action_draft is not None and cur.stack[-1].kind == "action_draft" and cur.action_draft["submitted"][seat]:
            return {"ok": False, "error": "你已完成本轮行动卡选择，请等待其他玩家"}
        eval_st, seat_frame = _clone_for_seat(cur, seat)
        if seat_frame is None:
            return {"ok": False, "error": "请在轮到自己选择时查看提示"}

        if eval_st.n not in PPO_CHECKPOINTS:
            return {"ok": False, "error": f"python-ppo 仅支持 2/3/4 人模型，当前人数：{eval_st.n}"}

        opts = engine.legal_options(eval_st)
        if not opts:
            return {"ok": False, "error": "当前没有合法决策选项"}

    frame = eval_st.stack[-1]
    raw_budget = str(req.get("budget") or "low").strip().lower()
    norm_budget = _ARKOS20_PRESET_MAP.get(raw_budget, "low")
    bot, ckpt, tag, policy_label = _get_ppo_bot_for_state(eval_st, seat, compute=compute_mode)

    if isinstance(bot, _Arkos20WSLBotAdapter):
        tier_labels = {
            "low": "low · 0-sim 直出",
            "medium": "medium · v10-Light",
            "high": "high · v10-Fast",
            "max": "max · v10-Pro",
            "ultra": "ultra · v10-Apex",
        }
    elif isinstance(bot, _U22WSLBotAdapter):
        if int(eval_st.n) >= 3:
            tier_labels = {
                "low": "low · 0-sim 直出",
                "medium": "medium · v10-Light-MP (1-ply)",
                "high": "high · v10-Fast-MP (1-ply)",
                "max": "max · v10-Pro-MP (1-ply)",
                "ultra": "ultra · v10-Apex-MP (1-ply)",
            }
        else:
            tier_labels = {
                "low": "low · 0-sim 直出",
                "medium": "medium · v10-Light",
                "high": "high · v10-Fast",
                "max": "max · v10-Pro",
                "ultra": "ultra · v10-Apex",
            }
    else:
        tier_labels = {
            "low": "low · 0-sim 直出",
            "medium": "medium · v4.3 / v4.3-MP Shallow",
            "high": "high · v4.3 / v4.3-MP Standard",
            "max": "max · v4.3 / v4.3-MP Verify",
            "ultra": "ultra · v4.3 / v4.3-MP Deep",
        }
    tier_label = tier_labels.get(norm_budget, norm_budget)

    det: dict[str, Any] | None = None
    if isinstance(bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter)):
        det = bot.search_detailed(
            eval_st,
            opts,
            room_code=code,
            room=room,
            at_seq=at_seq,
            preset=norm_budget,
            compute=compute_mode,
        )
    elif isinstance(bot, _U19WSLBotAdapter) and norm_budget != "low":
        det = bot.search_detailed(
            eval_st,
            opts,
            room_code=code,
            room=room,
            at_seq=at_seq,
            preset=norm_budget,
            compute=compute_mode,
        )

    searched = False
    verified = False
    belief_queried = False
    belief_applied = False
    belief_final_worlds = 0
    belief_hand_worlds = 0
    hip_graph_used = False
    v_obs_info: dict[str, Any] | None = None
    search_stats: dict[str, Any] | None = None
    cand_score_map: dict[int, float] = {}
    chosen_idx_search: int | None = None
    root_search_q: float | None = None
    root_search_win_pct: float | None = None

    fallback_reason: str = ""
    fallback_model: str = ""
    warnings: list[str] = []
    if degraded_reason:
        warnings.append("检测到训练任务正在持锁占用 GPU，本次 AI 建议已自动安全降级至 CPU。")
    raw_bias: float = 0.0

    if det is not None:
        probs_list = [float(x) for x in (det.get("probs") or [])]
        if len(probs_list) != len(opts):
            probs_list = [1.0 / max(1, len(opts))] * len(opts)
        val_cal = float(det.get("val", 0.0))
        raw_bias = float(det.get("raw_bias") or 0.0)
        searched = bool(det.get("searched", False))
        verified = bool(det.get("verified", False))
        belief_queried = bool(det.get("belief_queried", False))
        belief_final_worlds = int(det.get("belief_final_weighted_worlds", 0))
        belief_hand_worlds = int(det.get("belief_hand_weighted_worlds", 0))
        belief_applied = bool(det.get("belief_applied", False)) or (belief_final_worlds > 0 or belief_hand_worlds > 0)
        hip_graph_used = bool(det.get("hipGraph", False))
        v_obs_info = det.get("v_obs") if isinstance(det.get("v_obs"), dict) else None
        if v_obs_info is None and det.get("v_obs_val") is not None:
            vo_v = float(det["v_obs_val"])
            vo_wp, vo_er, _ = _ppo_rank_summary(vo_v, eval_st.n)
            v_obs_info = {"winrate": round(vo_wp, 5), "v_win_mean": round(vo_v, 5), "exp_rank": round(vo_er, 3), "source": "v_obs"}
        search_stats = det.get("stats") if isinstance(det.get("stats"), dict) else None
        if searched:
            chosen_idx_search = int(det.get("chosen_idx", 0))
            for ci, sc in zip(det.get("cands") or [], det.get("cand_scores") or []):
                ci_int = int(ci)
                if 0 <= ci_int < len(opts):
                    cand_score_map[ci_int] = float(sc)
            best_sc_raw = det.get("best_score")
            if best_sc_raw is not None:
                # RT-74: Never subtract `raw_bias = best_sc - v_obs`, which collapsed `rootSearchWinPct`
                # identically back to `v_obs`! Report the true MacroSearch root evaluation directly.
                q_root_eff = float(best_sc_raw)
                root_search_q = round(q_root_eff, 4)
                root_search_win_pct = round(_ppo_rank_summary(q_root_eff, eval_st.n)[0] * 100.0, 2)
    else:
        if isinstance(bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter)):
            src_name = "Arkos 2.2 Universal" if isinstance(bot, _U22WSLBotAdapter) else "Arkos 2.2"
            fallback_reason = str(getattr(bot, "last_fallback_reason", "") or f"{src_name} ParityEnv fallback")
            probs, val = bot._fallback_probabilities(
                eval_st,
                opts,
                compute=compute_mode,
                reason=fallback_reason,
                room_code=code,
            )
            fallback_model = str(getattr(bot, "last_fallback_model", "") or "arkos-1.9-universal-600m")
            warnings.append(f"{src_name} 同步回退（已切换至 {fallback_model} 实时评估）：{fallback_reason}")
            val_cal = float(val)
            probs_list = [float(x) for x in probs.tolist()]
        elif isinstance(bot, _U19WSLBotAdapter):
            if norm_budget != "low":
                fallback_reason = str(getattr(bot, "last_fallback_reason", "") or "u19 MacroSearch fallback")
                fallback_model = "arkos-1.9-universal-600m-0sim"
                warnings.append(f"Arkos 1.9 MacroSearch 回退至 0-sim 直出评估：{fallback_reason}")
            u19_resp = bot.probabilities_detailed(eval_st, opts)
            probs_list = [float(x) for x in (u19_resp.get("probs") or [])]
            if len(probs_list) != len(opts):
                probs_list = [1.0 / max(1, len(opts))] * len(opts)
            val_cal = float(u19_resp.get("val", 0.0))
            raw_bias = float(u19_resp.get("raw_bias") or 0.0)
            if isinstance(u19_resp.get("v_obs"), dict):
                v_obs_info = u19_resp["v_obs"]
        else:
            probs, val = bot.probabilities(eval_st, opts)
            val_cal = float(val)
            probs_list = [float(x) for x in probs.tolist()]

    if v_obs_info is not None and v_obs_info.get("v_win_mean") is not None:
        val_for_win = float(v_obs_info["v_win_mean"])
    else:
        val_for_win = val_cal
    win_prob, exp_rank, slot_min = _ppo_rank_summary(val_for_win, eval_st.n)
    if v_obs_info is not None and v_obs_info.get("source") in (
        "v_obs",
        "v_obs_endgame_rollout",
        "v_obs_multiseat_zero_leak",
        "v_obs_pure_mc",
        "expected_vobs_zero_leak",
    ):
        if v_obs_info.get("winrate") is not None:
            win_prob = max(0.0, min(1.0, float(v_obs_info["winrate"])))
        if v_obs_info.get("exp_rank") is not None:
            exp_rank = float(v_obs_info["exp_rank"])
    win_pct = win_prob * 100.0

    if cube_by_opt_idx is not None:
        cand_pool = sorted(cube_by_opt_idx.keys())
        z_sub = sum(probs_list[i] for i in cand_pool)
        if z_sub > 1e-12:
            disp_probs = {i: probs_list[i] / z_sub for i in cand_pool}
        else:
            disp_probs = {i: 1.0 / max(1, len(cand_pool)) for i in cand_pool}
    else:
        cand_pool = list(range(len(opts)))
        disp_probs = {i: probs_list[i] for i in cand_pool}

    # RT-30 / RT-35: Compute search-calibrated `eval_probs` over all options so that when
    # MacroSearch ran (`searched=True`), search #1 ALWAYS carries the highest `evalProbPct`
    # and `recommendations[].score` uses one consistent unit across the entire array.
    q_eff_map: dict[int, float] = {}
    q_win_pct_map: dict[int, float] = {}
    if searched and cand_score_map:
        for ci, q_raw in cand_score_map.items():
            if ci in disp_probs:
                q_eff_map[ci] = q_raw
                q_win_pct_map[ci] = _ppo_rank_summary(q_raw, eval_st.n)[0] * 100.0

    if searched and q_eff_map:
        searched_set = set(q_eff_map.keys())
        unsearched_list = [i for i in cand_pool if i not in searched_set]
        prior_searched_sum = sum(disp_probs[i] for i in searched_set)
        mass_searched = 1.0 if not unsearched_list else min(0.98, max(0.90, prior_searched_sum))
        mass_tail = max(0.0, 1.0 - mass_searched)
        max_q = max(q_eff_map.values())
        tau = 0.03
        w_s = {i: math.exp(max(-30.0, (q_eff_map[i] - max_q) / tau)) for i in searched_set}
        if chosen_idx_search in w_s:
            # Tiny deterministic tie-breaker ensuring chosen_idx_search stays strictly #1 on ties
            w_s[chosen_idx_search] = max(w_s[chosen_idx_search], max(w_s.values()) * (1.0 + 1e-6))
        z_s = sum(w_s.values()) or 1.0
        eval_probs: dict[int, float] = {i: mass_searched * (w_s[i] / z_s) for i in searched_set}
        if unsearched_list:
            z_u = sum(disp_probs[i] for i in unsearched_list)
            for i in unsearched_list:
                eval_probs[i] = mass_tail * ((disp_probs[i] / z_u) if z_u > 1e-12 else (1.0 / len(unsearched_list)))
    else:
        eval_probs = dict(disp_probs)

    if searched and q_eff_map:
        full_order = sorted(
            cand_pool,
            key=lambda i: (
                1 if i == chosen_idx_search else 0,
                1 if i in q_eff_map else 0,
                q_eff_map.get(i, -1e9),
                disp_probs[i],
            ),
            reverse=True,
        )
    else:
        full_order = sorted(cand_pool, key=lambda i: disp_probs[i], reverse=True)
    order = full_order[:top_k]

    # RT-35: Honest `smartSkipped` — never claim high-confidence skip on 1-option or trivial order frames!
    _TRIVIAL_ORDER_FRAMES = ("marine_reef_order", "marine_project_reward_order", "token")
    smart_skipped = bool(
        norm_budget != "low"
        and det is not None
        and not searched
        and len(opts) > 1
        and frame.kind not in _TRIVIAL_ORDER_FRAMES
        and max(probs_list, default=0.0) >= 0.80
    )
    if searched:
        state_badge = "已搜索"
    elif smart_skipped:
        state_badge = "高置信快跳"
    else:
        state_badge = "直出"
    mode_tag = f"{tier_label} · {state_badge}" + (" · 信念网" if belief_applied else "")
    method = f"Python PPO 实时建议（{policy_label} · {eval_st.n}人 · {mode_tag}）"

    all_cands_list: list[dict[str, Any]] = []
    for full_rank, idx in enumerate(full_order):
        opt = opts[idx]
        if cube_by_opt_idx is not None:
            py_key_s = json.dumps(["project_cube", cube_by_opt_idx[idx]], separators=(",", ":"), ensure_ascii=False)
        else:
            py_key_s = json.dumps(_json_safe(opt.key), separators=(",", ":"), ensure_ascii=False)
        is_sc = searched and (idx in q_eff_map)
        all_cands_list.append({
            "optionIndex": idx,
            "pyKey": py_key_s,
            "rank": full_rank + 1,
            "priorProbPct": round(disp_probs[idx] * 100.0, 2),
            "evalProbPct": round(eval_probs[idx] * 100.0, 2),
            "searched": is_sc,
            "searchQ": round(q_eff_map[idx], 4) if is_sc else None,
            "searchWinPct": round(q_win_pct_map[idx], 2) if is_sc else None,
            "scoreKind": "search_win_pct" if is_sc else "policy_prob_pct",
        })

    recs = []
    cand_eval_list = []
    n_cands_disp = len(cand_pool)
    for rank, idx in enumerate(order):
        opt = opts[idx]
        p_pct = disp_probs[idx] * 100.0
        eval_p_pct = eval_probs[idx] * 100.0
        is_searched_cand = searched and (idx in q_eff_map)
        # RT-35: Uniform `score` unit across the entire recommendations[] array (evalProbPct).
        score_val = round(eval_p_pct, 1)
        if is_searched_cand:
            q_eff = q_eff_map[idx]
            q_win_pct = q_win_pct_map[idx]
            reasons = [
                f"MacroSearch 深度评估（{tier_label}）：胜率 {q_win_pct:.1f}%（搜索估值 {q_eff:+.3f} · 综合权重 {eval_p_pct:.1f}% · 先验策略 {p_pct:.1f}% · 共 {n_cands_disp} 候选）"
            ]
        else:
            q_eff = None
            q_win_pct = None
            if cube_by_opt_idx is not None:
                raw_p_pct = probs_list[idx] * 100.0
                reasons = [
                    f"PPO 条件策略概率：{p_pct:.1f}%（在当前 {n_cands_disp} 个可选项目方块中归一化，原分支概率 {raw_p_pct:.1f}% · 模型 {policy_label}）"
                ]
            else:
                reasons = [f"PPO 策略概率：{p_pct:.1f}%（候选共 {n_cands_disp} 项，模型 {policy_label}）"]
        if rank == 0:
            if v_obs_info is not None and v_obs_info.get("v_mgn_mean") is not None:
                mgn = float(v_obs_info["v_mgn_mean"])
                extra_parts = [f"预计分差 {mgn:+.1f} VP"]
                if v_obs_info.get("rem_turns_hat") is not None:
                    extra_parts.append(f"预计剩余 {float(v_obs_info['rem_turns_hat']):.1f} 回合")
                if v_obs_info.get("rem_breaks_hat") is not None:
                    extra_parts.append(f"约 {float(v_obs_info['rem_breaks_hat']):.1f} 次休息")
                reasons.append(
                    f"公开盘面零泄密评估（V_obs）：胜率 {win_pct:.1f}%（{' · '.join(extra_parts)}）"
                )
            elif eval_st.n > 2:
                reasons.append(
                    f"当前局面夺冠率评估：{win_pct:.1f}%（预计第 {exp_rank:.2f} 名 · {policy_label} 排位价值估值 {val_for_win:+.2f}，{eval_st.n}人局区间 [{slot_min:+.2f}, +1.00]）"
                )
            else:
                reasons.append(f"当前局面胜率评估：{win_pct:.1f}%（{policy_label} 价值估值 {val_for_win:+.2f}）")
            if (searched or smart_skipped) and search_stats is not None:
                wall_ms = search_stats.get("wall_ms")
                ver_txt = " · Student-t 二次核验" if verified else ""
                bel_txt = " · 终局信念加权已生效" if belief_applied else ""
                skip_txt = " · 高置信度触发快跳" if smart_skipped else ""
                reasons.append(
                    f"搜索状态：{tier_label}（{compute_mode.upper()} · 耗时 {wall_ms} ms{skip_txt}{bel_txt}{ver_txt}）"
                )
        if cube_by_opt_idx is not None:
            cid_cube = cube_by_opt_idx[idx]
            lbl = f"移走项目方块：{_project_cube_label_zh(cid_cube)}"
            py_key_s = json.dumps(["project_cube", cid_cube], separators=(",", ":"), ensure_ascii=False)
            rec_cmd: dict[str, Any] = {"kind": "choice", "choice": cid_cube}
        else:
            lbl = _hint_option_label(eval_st, frame, opt)
            py_key_s = json.dumps(_json_safe(opt.key), separators=(",", ":"), ensure_ascii=False)
            rec_cmd = {"kind": "choice", "choice": f"pyopt:{idx}", "target": json.dumps(_json_safe(opt.key), ensure_ascii=False)}
        recs.append({
            "command": rec_cmd,
            "label": lbl,
            "score": score_val,
            "reasons": reasons,
        })
        cand_eval_list.append({
            "rank": rank + 1,
            "optionIndex": idx,
            "pyKey": py_key_s,
            "label": lbl,
            "priorProbPct": round(p_pct, 2),
            "evalProbPct": round(eval_p_pct, 2),
            "searched": is_searched_cand,
            "searchQ": round(q_eff, 4) if q_eff is not None else None,
            "searchWinPct": round(q_win_pct, 2) if q_win_pct is not None else None,
            "scoreKind": "search_win_pct" if is_searched_cand else "policy_prob_pct",
        })

    hint_meta = {
        "model": tag,
        "modelLabel": policy_label,
        "budget": norm_budget,
        "budgetLabel": tier_label,
        "compute": compute_mode,
        "requestedCompute": requested_compute,
        "effectiveCompute": compute_mode,
        "gpuLocked": gpu_locked,
        "gpuLockInfo": gpu_lock_info,
        "hipGraph": hip_graph_used,
        "degradedReason": degraded_reason,
        "searched": searched,
        "smartSkipped": smart_skipped,
        "verified": verified,
        "beliefQueried": belief_queried,
        "beliefApplied": belief_applied,
        "beliefFinalWeightedWorlds": belief_final_worlds,
        "beliefHandWeightedWorlds": belief_hand_worlds,
        "fallback": bool(fallback_reason),
        "fallbackReason": fallback_reason or None,
        "fallbackModel": fallback_model or None,
        "evaluatedSeq": at_seq,
        "winratePct": round(win_pct, 2),
        "rootSearchWinPct": root_search_win_pct,
        "rootSearchQ": root_search_q,
        "valueRaw": round(val_for_win, 4),
        "expectedRank": round(exp_rank, 2),
        "slotMin": round(slot_min, 4),
        "nPlayers": int(eval_st.n),
        "valueKind": "hybrid_rank",
        "vObs": v_obs_info,
        "searchStats": search_stats,
        "candidates": cand_eval_list,
        "allCandidates": all_cands_list,
    }

    return {
        "ok": True,
        "advice": {
            "player": seat,
            "turn": turn_num,
            "method": method,
            "recommendations": recs,
            "warnings": warnings,
            "needsUndo": False,
        },
        "hintMeta": hint_meta,
    }


def _handle_ppo_advice(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seat = int(req["seat"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    cur = room["states"][-1]
    if cur.over:
        return {"ok": False, "error": "对局已结束"}
    eval_st, seat_frame = _clone_for_seat(cur, seat)
    if seat_frame is None:
        return {"ok": False, "error": f"当前并非席位 {seat} 的决策窗口"}
    requested_compute, compute_mode, gpu_locked, _lock_info, degraded_reason = _resolve_effective_compute(
        req.get("compute")
    )
    if seat_frame.kind == "py_project_cube":
        cubes_list = [str(c) for c in (seat_frame.data.get("cubes") or ())]
        opt_map = dict(seat_frame.data.get("options_by_cube") or {})
        if not cubes_list:
            return {"ok": False, "error": "当前无可选项目方块"}
        picked_cid = cubes_list[0]
        policy = req.get("policy", "python-ppo")
        budget_mode = str(req.get("budget") or "high").strip().lower()
        if len(cubes_list) > 1 and policy == "python-ppo" and eval_st.n in PPO_CHECKPOINTS:
            try:
                base_st = S.clone(eval_st)
                base_st.stack.pop()
                base_st.cached_options = None
                base_st._cached_legal = None
                all_opts = engine.legal_options(base_st)
                mapped_idx: dict[int, str] = {}
                for cid_c in cubes_list:
                    wj = opt_map.get(cid_c)
                    if wj is None:
                        continue
                    for oi, o in enumerate(all_opts):
                        if oi not in mapped_idx and _json_safe(o.key) == wj:
                            mapped_idx[oi] = cid_c
                            break
                if mapped_idx:
                    routed_bot, _, _, _ = _get_ppo_bot_for_state(base_st, seat, compute=compute_mode)
                    if isinstance(routed_bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter, _Gen4TitanWSLBotAdapter, _U19WSLBotAdapter)):
                        probs, _ = routed_bot.search_probabilities(
                            base_st, all_opts, room_code=code, room=room, preset=budget_mode, compute=compute_mode
                        )
                    else:
                        probs, _ = routed_bot.probabilities(base_st, all_opts)
                    best_oi = max(mapped_idx.keys(), key=lambda i: float(probs[i]))
                    picked_cid = mapped_idx[best_oi]
            except Exception:
                pass
        key_json = json.dumps(["project_cube", picked_cid], ensure_ascii=False)
        return {
            "ok": True,
            "method": policy,
            "requestedCompute": requested_compute,
            "effectiveCompute": compute_mode,
            "gpuLocked": gpu_locked,
            "degradedReason": degraded_reason,
            "command": {
                "kind": "choice",
                "player": seat,
                "choice": picked_cid,
                "target": key_json,
            },
            "summary": f"移走项目方块：{_project_cube_label_zh(picked_cid)}",
        }
    policy = req.get("policy", "python-ppo")
    routed_bot = None
    if policy == "python-ppo":
        if eval_st.n not in PPO_CHECKPOINTS:
            return {"ok": False, "error": "python-ppo 仅支持 2/3/4 人模型"}
        routed_bot, _, tag, _ = _get_ppo_bot_for_state(eval_st, seat, compute=compute_mode)
        method = f"python-ppo-{tag}-{eval_st.n}p"
    elif policy == "python-heuristic":
        method = policy
    else:
        return {"ok": False, "error": f"不支持的 Python 机器人策略：{policy}"}
    opts = engine.legal_options(eval_st)
    if not opts:
        return {"ok": False, "error": "当前无合法 Python 选项"}
    fb_reason = ""
    fb_model = ""
    if len(opts) == 1:
        idx = 0
    elif policy == "python-heuristic":
        from arknova.bot import GreedyBot

        rng = random.Random(f"{code}:{len(room['states'])}:{seat}")
        choice = GreedyBot().choose(eval_st, rng)
        idx = next(i for i, option in enumerate(opts) if option.key == choice.key)
    else:
        budget_mode = str(req.get("budget") or "high").strip().lower()
        if isinstance(routed_bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter, _Gen4TitanWSLBotAdapter, _U19WSLBotAdapter)):
            probs, _ = routed_bot.search_probabilities(
                eval_st,
                opts,
                room_code=code,
                room=room,
                preset=budget_mode,
                compute=compute_mode,
            )
            fb_reason = str(getattr(routed_bot, "last_fallback_reason", "") or "")
            fb_model = str(getattr(routed_bot, "last_fallback_model", "") or "")
            if fb_reason:
                method = f"python-ppo-fallback-{fb_model or '0sim'}-{eval_st.n}p"
        elif eval_st.n in (2, 3, 4) and budget_mode not in ("fast", "low") and hasattr(routed_bot, "search_probabilities"):
            prev_budget = getattr(routed_bot, "soft_budget", 5.0)
            routed_bot.soft_budget = 1.5 if budget_mode in ("standard", "medium", "high") else 5.0
            try:
                probs, _ = routed_bot.search_probabilities(eval_st, opts)
            finally:
                routed_bot.soft_budget = prev_budget
        else:
            probs, _ = routed_bot.probabilities(eval_st, opts)
        idx = int(probs.argmax())
    opt = opts[idx]
    key_json = json.dumps(_json_safe(opt.key), ensure_ascii=False)
    return {
        "ok": True,
        "method": method,
        "fallback": bool(fb_reason),
        "fallbackReason": fb_reason or None,
        "fallbackModel": fb_model or None,
        "requestedCompute": requested_compute,
        "effectiveCompute": compute_mode,
        "gpuLocked": gpu_locked,
        "degradedReason": degraded_reason,
        "command": {
            "kind": "choice",
            "player": seat,
            "choice": f"pyopt:{idx}",
            "target": key_json,
        },
        "summary": opt.label or key_json,
    }


def _opt_card_id(st: S.State, fkind: str, opt: S.Option) -> str:
    k = opt.key
    if not k:
        return ""
    verb = k[0]
    if fkind == "act_animals":
        if verb in ("play", "aquarium_play") and len(k) >= 2:
            return str(k[1])
        if verb in ("play_display", "aquarium_play_display") and len(k) >= 2:
            slot = int(k[1])
            if 0 <= slot < len(st.display) and st.display[slot]:
                return str(st.display[slot])
    elif fkind == "act_sponsors":
        if verb == "play" and len(k) >= 2:
            return str(k[1])
        if verb == "play_display" and len(k) >= 2:
            slot = int(k[1])
            if 0 <= slot < len(st.display) and st.display[slot]:
                return str(st.display[slot])
    return ""


def _would_cross_info_boundary(cur: S.State, opt: S.Option) -> bool:
    probe = S.clone(cur)
    if "dice-tower-2024" in probe.promo_packs:
        probe.ledger = []
    engine.step(probe, opt)
    return bool(_information_boundary(cur, probe))


def _pick_ai_option(st: S.State, cand_opts: list[S.Option], code: str, n_states: int) -> S.Option:
    if len(cand_opts) == 1:
        return cand_opts[0]
    if st.n in PPO_CHECKPOINTS:
        actor_seat = engine.to_move(st)
        bot, _, _, _ = _get_ppo_bot_for_state(st, actor_seat, compute="cpu")
        if isinstance(bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter)):
            room = _ROOMS.get(code)
            all_opts = engine.legal_options(st)
            probs, _ = bot.probabilities(st, all_opts, room_code=code, room=room, compute="cpu")
            prob_by_key = {o.key: float(probs[i]) for i, o in enumerate(all_opts)}
            return max(cand_opts, key=lambda o: prob_by_key.get(o.key, -1.0))
        probs, _ = bot.probabilities(st, cand_opts)
        return cand_opts[int(probs.argmax())]
    from arknova.bot import GreedyBot

    all_opts = engine.legal_options(st)
    if set(o.key for o in cand_opts) == set(o.key for o in all_opts):
        rng = random.Random(f"assist:{code}:{n_states}:{engine.to_move(st)}")
        chosen = GreedyBot().choose(st, rng)
        return next((o for o in cand_opts if o.key == chosen.key), cand_opts[0])
    return cand_opts[0]


def _animal_housing_key(opt: S.Option) -> Any:
    k = tuple(opt.key or ())
    verb = str(k[0]) if k else ""
    if len(k) >= 3:
        return (verb.startswith("aquarium_"), k[2])
    return (verb.startswith("aquarium_"), None)


def _ai_assist_button_hint(frame: S.Frame, opt: S.Option) -> str:
    k = tuple(opt.key or ())
    tag = str(k[0]) if k else ""
    fkind = frame.kind
    if fkind == "marine_animals_reputation":
        return "获得 1 声望" if tag in ("reputation", "gain") else "放弃声望"
    if fkind == "act_animals":
        return "结束出牌" if tag == "done" else "确认安置"
    if fkind == "act_sponsors":
        return "结束赞助商行动" if tag == "done" else "确认打出赞助商"
    if fkind == "act_build":
        return "结束建造" if tag == "done" else ""
    if fkind == "act_association":
        return "结束协会行动" if tag == "done" else ""
    return ""


def _sponsor_has_unique_building(st: S.State, cid: str) -> bool:
    if not cid:
        return False
    cdef = cards.opening_card(st, cid) or cards.card(cid) or {}
    return bool(cdef.get("building") or cdef.get("marine_building"))


def _non_interfering_play_options(
    st: S.State, seat: int, fkind: str, play_opts: list[S.Option], uniq_cards: set[str]
) -> list[S.Option]:
    if not uniq_cards or not play_opts:
        return []
    frame = st.stack[-1]
    if fkind == "act_animals":
        rem = 1 if frame.data.get("phase") == "bonus" else int(frame.data.get("remaining", 0))
        if len(uniq_cards) > rem:
            return []
        housing_by_card: dict[str, set[Any]] = {cid: set() for cid in uniq_cards}
        for opt in play_opts:
            cid = _opt_card_id(st, "act_animals", opt)
            if cid in housing_by_card:
                housing_by_card[cid].add(_animal_housing_key(opt))
        if any(len(hset) != 1 for hset in housing_by_card.values()):
            return []
    elif fkind == "act_sponsors":
        # Unique-building sponsors must stay on sponsorNext so the player places the authentic
        # unique building footprint (with rotation-only rules) in one combined step.
        if any(_sponsor_has_unique_building(st, cid) for cid in uniq_cards):
            return []
    if len(uniq_cards) == 1:
        return [o for o in play_opts if not _would_cross_info_boundary(st, o)]

    safe_by_card: dict[str, list[S.Option]] = {cid: [] for cid in uniq_cards}
    safe_opts: list[S.Option] = []
    for opt in play_opts:
        cid = _opt_card_id(st, fkind, opt)
        if not cid:
            continue
        probe = S.clone(st)
        if "dice-tower-2024" in probe.promo_packs:
            probe.ledger = []
        engine.step(probe, opt)
        if _information_boundary(st, probe):
            continue
        crossed = False
        for _ in range(12):
            if probe.over or not probe.stack or engine.to_move(probe) != seat:
                break
            skind = probe.stack[-1].kind
            if skind in ("marine_reef_order", "marine_project_reward_order", "marine_animals_reputation"):
                sopts = engine.legal_options(probe)
                if not sopts:
                    break
                before_sub = S.clone(probe)
                if "dice-tower-2024" in before_sub.promo_packs:
                    before_sub.ledger = []
                engine.step(probe, sopts[0])
                if _information_boundary(before_sub, probe):
                    crossed = True
                    break
                continue
            break
        if crossed or probe.over or not probe.stack or probe.stack[-1].kind != fkind or probe.stack[-1].player != seat:
            continue
        after_opts = [
            o for o in engine.legal_options(probe)
            if o.key[0] not in ("done", "skip", "break")
        ]
        after_cards = {_opt_card_id(probe, fkind, o) for o in after_opts} - {""}
        if (uniq_cards - {cid}) <= after_cards:
            safe_by_card[cid].append(opt)
            safe_opts.append(opt)
    if all(safe_by_card.get(cid) for cid in uniq_cards):
        return safe_opts
    return []


def _choose_ai_assist_option(st: S.State, seat: int, code: str, n_states: int) -> tuple[dict[str, Any], str] | None:
    if st.over or not st.stack or st.action_draft is not None or engine.to_move(st) != seat:
        return None
    frame = st.stack[-1]
    fkind = frame.kind
    if fkind in ("turn", "action_draft", "setup_keep", "discard_final", "discard_hand", "act_cards"):
        return None

    if fkind == "py_project_cube":
        cubes = [str(c) for c in (frame.data.get("cubes") or ())]
        if not cubes:
            return None
        # RT-34: `cubes` contains string reward labels (e.g. "2_money", "appeal"), not numeric token indices.
        distinct_specs = set(cubes)
        if len(cubes) == 1 or len(distinct_specs) == 1:
            cid0 = cubes[0]
            return (
                {
                    "kind": "choice",
                    "player": seat,
                    "mode": "ai-assist",
                    "choice": cid0,
                    "target": json.dumps(["project_cube", cid0], ensure_ascii=False),
                },
                f"AI辅助选择项目方块：{_project_cube_label_zh(cid0)}",
                {
                    "frameKind": fkind,
                    "cardId": "",
                    "effectIndex": -1,
                    "buttonHint": cid0,
                    "label": f"移走项目方块：{_project_cube_label_zh(cid0)}",
                },
            )
        return None

    opts = engine.legal_options(st)
    if not opts:
        return None
    _EXTRA_OPT_VERBS = ("use_track_tile", "harbor", "return_stored")
    core_opts = [o for o in opts if o.key and o.key[0] not in _EXTRA_OPT_VERBS]
    if not core_opts:
        return None

    chosen_opt: S.Option | None = None
    if fkind in ("marine_reef_order", "marine_project_reward_order", "token"):
        if fkind == "token":
            cand = core_opts
        else:
            safe = [o for o in core_opts if not _would_cross_info_boundary(st, o)]
            cand = safe if safe else core_opts
        chosen_opt = _pick_ai_option(st, cand, code, n_states)
    elif fkind == "marine_animals_reputation":
        if not any(_would_cross_info_boundary(st, o) for o in core_opts):
            chosen_opt = _pick_ai_option(st, core_opts, code, n_states)
    elif fkind == "archaeologist_bonus":
        zoo = st.players[seat].zoo
        bonuses = {zoo.mapdef.cells[o.key[1][0]].bonus for o in core_opts if o.key and o.key[0] == "copy_uncovered_bonus"}
        if len(core_opts) == 1 or len(bonuses) == 1:
            if not _would_cross_info_boundary(st, core_opts[0]):
                chosen_opt = core_opts[0]
    elif fkind == "act_animals" and frame.data.get("phase") == "play":
        play_opts = [o for o in core_opts if o.key[0] in ("play", "play_display", "aquarium_play", "aquarium_play_display")]
        uniq_cards = {_opt_card_id(st, "act_animals", o) for o in play_opts} - {""}
        safe_opts = _non_interfering_play_options(st, seat, "act_animals", play_opts, uniq_cards)
        done_opt = next((o for o in core_opts if o.key[0] == "done"), None)
        if int(frame.data.get("played", 0)) == 0:
            if safe_opts:
                chosen_opt = _pick_ai_option(st, safe_opts, code, n_states)
        else:
            if not play_opts and len(opts) == len(core_opts) and done_opt is not None and not _would_cross_info_boundary(st, done_opt):
                chosen_opt = done_opt
            elif safe_opts:
                cand = safe_opts + ([done_opt] if done_opt is not None and not _would_cross_info_boundary(st, done_opt) else [])
                chosen_opt = _pick_ai_option(st, cand, code, n_states)
    elif fkind == "act_sponsors":
        play_opts = [o for o in core_opts if o.key[0] in ("play", "play_display")]
        uniq_cards = {_opt_card_id(st, "act_sponsors", o) for o in play_opts} - {""}
        safe_opts = _non_interfering_play_options(st, seat, "act_sponsors", play_opts, uniq_cards)
        done_opt = next((o for o in core_opts if o.key[0] == "done"), None)
        if int(frame.data.get("played", 0)) == 0:
            if safe_opts:
                chosen_opt = _pick_ai_option(st, safe_opts, code, n_states)
        else:
            if not play_opts and len(opts) == len(core_opts) and done_opt is not None and not _would_cross_info_boundary(st, done_opt):
                chosen_opt = done_opt
            elif safe_opts:
                cand = safe_opts + ([done_opt] if done_opt is not None and not _would_cross_info_boundary(st, done_opt) else [])
                chosen_opt = _pick_ai_option(st, cand, code, n_states)
    elif fkind != "sponsor_building" and len(opts) == 1 and len(core_opts) == 1:
        if not _would_cross_info_boundary(st, core_opts[0]):
            chosen_opt = core_opts[0]

    if chosen_opt is None:
        return None
    idx = next((i for i, o in enumerate(opts) if o.key == chosen_opt.key), -1)
    if idx < 0:
        return None
    key_json = json.dumps(_json_safe(chosen_opt.key), ensure_ascii=False)
    cmd = {
        "kind": "choice",
        "player": seat,
        "mode": "ai-assist",
        "choice": f"pyopt:{idx}",
        "target": key_json,
    }
    label_zh = _hint_option_label(st, frame, chosen_opt)
    visual = {
        "frameKind": fkind,
        "cardId": _opt_card_id(st, fkind, chosen_opt),
        "effectIndex": idx if fkind in ("marine_reef_order", "marine_project_reward_order", "token") else -1,
        "buttonHint": _ai_assist_button_hint(frame, chosen_opt),
        "label": label_zh,
    }
    return cmd, label_zh, visual


def _handle_ai_assist_step(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seat = int(req["seat"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    cur = room["states"][-1]
    picked = _choose_ai_assist_option(cur, seat, code, len(room["states"]))
    if picked is None:
        return {"ok": True, "shouldAssist": False}
    cmd, summary, visual = picked
    return {"ok": True, "shouldAssist": True, "command": cmd, "summary": summary, "visual": visual}


def _handle_prepare_h_bridge(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seat = int(req["seat"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    cur = room["states"][-1]
    if cur.over:
        return {"ok": False, "supported": False, "error": "对局已结束"}
    eval_st, top = _clone_for_seat(cur, seat)
    if top is None:
        return {"ok": False, "supported": False, "error": f"当前并非席位 {seat} 的决策窗口"}
    if _combined_option(eval_st):
        return {"ok": True, "supported": True,
                "forced_command": {"kind": "pyOption", "player": seat, "choice": "pyopt:0", "target": '["done"]'}}
    is_clean_turn = top.kind == "turn" and int(top.data.get("phase", 0)) == 0 and not eval_st.turn_flags
    if top.kind not in BRIDGE_SUPPORTED_FRAMES and not is_clean_turn:
        return {
            "ok": False,
            "supported": False,
            "frame_kind": top.kind,
            "error": f"go-h-bridge 不支持 Python 内部子窗口 {top.kind}（Python 无原生 H，且严禁静默回退）",
        }
    rounds_list = room.get("rounds") or [1]
    return {
        "ok": True,
        "supported": True,
        "frame_kind": top.kind,
        "bridge_state": synthesize_go_state(
            eval_st,
            room["names"],
            room["options"],
            room["seed"],
            redact_for=seat,
            turn_num=room["turns"][-1],
            round_num=rounds_list[-1],
        ),
    }


def _handle_apply_h_bridge(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seat = int(req["seat"])
    candidates = list(req.get("candidates") or [])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    cur = room["states"][-1]
    errors = []
    for cand in candidates:
        cmd = dict(cand.get("command") or {})
        cmd["player"] = seat
        forced = (_combined_option(cur) and cmd.get("kind") == "pyOption" and cmd.get("target") == '["done"]')
        response = _handle_apply_command({"code": code, "player": seat, "command": cmd})
        if not response["ok"]:
            errors.append(response["error"])
            continue
        response["command"] = cmd
        response["method"] = "python-equivalent-effects" if forced else "go-h-bridge(legacy-full-r3)"
        return response
    return {
        "ok": False,
        "error": f"go-h-bridge 无法将 legacy-full-r3 候选动作映射到当前 Python 状态（禁止回退）：{'; '.join(errors[:3])}",
    }


def _training_undone_indices(events: list[dict[str, Any]]) -> set[int]:
    removed: set[int] = set()

    def head(at: int) -> int:
        while at > 0 and events[at - 1].get("undoTo") is not None and not events[at - 1].get("objectiveOnly"):
            at = int(events[at - 1]["undoTo"])
        return at

    for i, ev in enumerate(events):
        undo_to = ev.get("undoTo")
        if undo_to is None:
            continue
        if ev.get("objectiveOnly"):
            removed.add(int(undo_to))
            continue
        h = head(i)
        while h > int(undo_to):
            removed.add(h - 1)
            h = head(h - 1)
    return removed


class _CapturedFirstOpt(Exception):
    def __init__(self, opt: S.Option):
        self.opt = opt


def _find_cmd_option_index(eval_st: S.State, seat: int, cmd: dict[str, Any], opts: list[S.Option]) -> int | None:
    if cmd.get("kind") == "choice":
        try:
            opt = _resolve_option(eval_st, cmd, opts)
            for idx, item in enumerate(opts):
                if item.key == opt.key:
                    return idx
        except Exception:
            pass
    probe = S.clone(eval_st)

    def grab(_state, opt):
        raise _CapturedFirstOpt(opt)

    try:
        translate_and_step(probe, seat, cmd, step=grab)
    except _CapturedFirstOpt as cap:
        for idx, item in enumerate(opts):
            if item.key == cap.opt.key:
                return idx
    except Exception:
        return None
    return None


def _handle_match_statistics(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    import py_match_analytics as _MA
    stats = _MA.compute_arknova_match_statistics(
        room,
        translate_and_step=translate_and_step,
        undone_indices_fn=_training_undone_indices,
    )
    return {"ok": True, "players": stats}


def _handle_ppo_analysis(req: dict[str, Any]) -> dict[str, Any]:
    code = str(req["code"])
    seat = int(req["seat"])
    names = list(req.get("names") or [])
    _req_comp, compute_mode, _gpu_locked, _lock_info, _deg_reason = _resolve_effective_compute(req.get("compute"))
    room = _ROOMS.get(code)
    if room is None:
        return {"ok": False, "error": f"Python worker 未找到房间 {code}"}
    states: list[S.State] = room["states"]
    turns: list[int] = room["turns"]
    events: list[dict[str, Any]] = room["events"]
    if not states or not states[-1].over:
        return {"ok": False, "error": "对局结束后可查看赛后评价"}
    eff_names = [
        names[j] if 0 <= j < len(names) else (room["names"][j] if 0 <= j < len(room["names"]) else f"Seat {j + 1}")
        for j in range(states[-1].n)
    ]
    player_name = eff_names[seat] if 0 <= seat < len(eff_names) else f"Seat {seat + 1}"
    st_end = states[-1]
    if st_end.n not in PPO_CHECKPOINTS:
        return {"ok": False, "error": f"python-ppo 仅支持 2/3/4 人模型，当前人数：{st_end.n}"}
    bot, _, tag, _raw_policy_label = _get_ppo_bot_for_state(st_end, seat, compute=compute_mode)
    # RT-35: Post-game /analysis runs 0-sim policy + V_obs only — NEVER claim MacroSearch or BeliefNet!
    policy_label = (
        "Arkos 2.2 (1.80B v21_fp)"
        if tag in ("arkos-2.2-1.80b", "arkos-2.0-5.5b", "arkos-2.0-4.5b")
        else (
            "Arkos 2.2 Universal 600M (v21u_fp + V_obs v2)"
            if tag == "arkos-2.2-universal-600m"
            else "Arkos 1.9 Universal 600M (Pure-MC V_obs)"
        )
    )
    removed = _training_undone_indices(events)

    pending_evals: list[dict[str, Any]] = []
    unrated = 0
    for i, ev in enumerate(events):
        cmd = ev.get("command") or {}
        if int(cmd.get("player", -1)) != seat or i in removed or cmd.get("kind") in ("undo", "confirmTurn"):
            continue
        before = states[i]
        if before.over or not before.stack or before.stack[-1].kind == "py_project_cube":
            unrated += 1
            continue
        if before.action_draft is not None and before.stack[-1].kind == "action_draft" and before.action_draft["submitted"][seat]:
            continue
        eval_st, seat_frame = _clone_for_seat(before, seat)
        if seat_frame is None:
            unrated += 1
            continue
        opts = engine.legal_options(eval_st)
        if len(opts) <= 1:
            continue
        actual_idx = _find_cmd_option_index(eval_st, seat, cmd, opts)
        if actual_idx is None:
            unrated += 1
            continue
        frame = eval_st.stack[-1]
        pending_evals.append({
            "state_idx": i,
            "seq": i + 1,
            "turn": int(turns[i]) if i < len(turns) else 0,
            "eval_st": eval_st,
            "opts": opts,
            "actual_idx": actual_idx,
            "frame_kind": frame.kind,
            "opt_key": opts[actual_idx].key,
            "chosen": _hint_option_label(eval_st, frame, opts[actual_idx]),
        })

    fallback_steps = 0
    fallback_model: str | None = None
    if isinstance(bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter)) and pending_evals:
        batch_out = bot.eval_room_history(room, pending_evals, compute=compute_mode)
        fallback_steps = int(getattr(bot, "last_eval_fallback_steps", 0))
        fallback_model = str(getattr(bot, "last_eval_fallback_model", "") or "") or None
    elif hasattr(bot, "probabilities_batch") and pending_evals:
        batch_out = bot.probabilities_batch([(x["eval_st"], x["opts"]) for x in pending_evals])
    else:
        batch_out = []
        for x in pending_evals:
            probs, val = bot.probabilities(x["eval_st"], x["opts"])
            batch_out.append(([float(p) for p in probs.tolist()], float(val)))

    # RT-35: Compute immediate post-action `val_after` whenever control passes to an opponent
    # so opponent moves & lucky draws are NEVER attributed as `seat`'s own move blunder.
    val_after_list: list[float | None] = [None] * len(pending_evals)
    u19_fb_bot: Any = None
    for idx_e, x in enumerate(pending_evals):
        s_idx = int(x["state_idx"])
        after_idx = s_idx + 1
        if after_idx >= len(states):
            continue
        st_after = states[after_idx]
        if st_after.over:
            val_after_list[idx_e] = _eval_terminal_summary(st_after, seat)[3]
            continue
        next_eval_idx = int(pending_evals[idx_e + 1]["state_idx"]) if idx_e + 1 < len(pending_evals) else len(events)
        opp_intervened = any(
            j not in removed
            and (events[j].get("command") or {}).get("kind") not in ("undo", "confirmTurn")
            and int((events[j].get("command") or {}).get("player", -1)) != seat
            for j in range(after_idx, min(next_eval_idx, len(events)))
        )
        if not opp_intervened and idx_e + 1 < len(pending_evals):
            # Consecutive same-seat step (no opponent moved in between) -> exact next `val`
            continue
        try:
            eval_after_st = st_after
            if eval_after_st.stack and eval_after_st.stack[-1].kind == "py_project_cube":
                eval_after_st = S.clone(eval_after_st)
                eval_after_st.stack.pop()
                eval_after_st.cached_options = None
                eval_after_st._cached_legal = None
            ev_post: dict[str, Any] | None = None
            if isinstance(bot, (_Arkos20WSLBotAdapter, _U22WSLBotAdapter)):
                ev_post = bot.eval_vobs_perspective(
                    eval_after_st,
                    seat,
                    room_code=code,
                    room=room,
                    at_seq=after_idx,
                    compute=compute_mode,
                    k_worlds=4,
                )
                if ev_post is None:
                    fallback_steps += 1
                    fallback_model = fallback_model or "arkos-1.9-universal-600m"
                    if u19_fb_bot is None:
                        u19_fb_bot = _load_ppo_bot_from_path(ARKOS_19_UNIVERSAL_600M, compute=compute_mode)
                    ev_post = u19_fb_bot.eval_vobs_perspective(
                        eval_after_st,
                        seat,
                        det_seed=20261700 ^ ((int(room.get("seed") or 0) * 131 + after_idx * 17 + seat) & 0xFFFFFFFFFFFFFFFF),
                        k_worlds=2,
                    )
            elif isinstance(bot, _U19WSLBotAdapter):
                ev_post = bot.eval_vobs_perspective(
                    eval_after_st,
                    seat,
                    det_seed=20261700 ^ ((int(room.get("seed") or 0) * 131 + after_idx * 17 + seat) & 0xFFFFFFFFFFFFFFFF),
                    k_worlds=2,
                )
            if ev_post is not None:
                vo_p = ev_post.get("v_obs") if isinstance(ev_post.get("v_obs"), dict) else None
                val_after_list[idx_e] = (
                    float(vo_p["v_win_mean"])
                    if (vo_p and vo_p.get("v_win_mean") is not None)
                    else float(ev_post.get("val", 0.0))
                )
        except Exception:
            pass

    raw_evals: list[dict[str, Any]] = []
    for idx_e, (x, (probs_list, val_raw)) in enumerate(zip(pending_evals, batch_out)):
        opts = x["opts"]
        actual_idx = x["actual_idx"]
        eval_st = x["eval_st"]
        frame = eval_st.stack[-1]
        best_idx = max(range(len(opts)), key=lambda k: probs_list[k]) if probs_list else 0
        best_p = (probs_list[best_idx] * 100.0) if probs_list else 0.0
        actual_p = (probs_list[actual_idx] * 100.0) if actual_idx < len(probs_list) else 0.0
        choice_rank = 1 + sum(1 for p_val in probs_list if p_val > (probs_list[actual_idx] if actual_idx < len(probs_list) else -1.0) + 1e-9)
        prob_gap = max(0.0, best_p - actual_p)
        gap = round(prob_gap / 10.0, 2)
        if actual_idx == best_idx:
            rating = "与模型建议一致"
        elif gap >= 4.0:
            rating = "值得重点复盘"
        elif gap >= 1.0:
            rating = "可比较其他方案"
        else:
            rating = "接近策略建议"
        raw_evals.append({
            "state_idx": x["state_idx"],
            "seq": x["seq"],
            "turn": x["turn"],
            "frame_kind": x["frame_kind"],
            "opt_key": x["opt_key"],
            "actual_idx": actual_idx,
            "best_idx": best_idx,
            "choice_rank": choice_rank,
            "num_opts": len(opts),
            "actual_p": actual_p,
            "best_p": best_p,
            "prob_gap": prob_gap,
            "gap": gap,
            "rating": rating,
            "val": float(val_raw),
            "val_after": val_after_list[idx_e],
            "chosen": x["chosen"],
            "suggested": _hint_option_label(eval_st, frame, opts[best_idx]),
        })

    import py_match_analytics as _MA
    all_player_stats = _MA.compute_arknova_match_statistics(
        room,
        translate_and_step=translate_and_step,
        undone_indices_fn=_training_undone_indices,
    )
    analysis = _MA.build_strategic_postgame_analysis(
        room=room,
        seat=seat,
        player_name=player_name,
        names=eff_names,
        policy_label=policy_label,
        raw_evals=raw_evals,
        unrated=unrated,
        all_player_stats=all_player_stats,
        rank_summary_fn=_ppo_rank_summary,
        removed_indices=removed,
        fallback_steps=fallback_steps,
        fallback_model=fallback_model,
    )
    return {"ok": True, "analysis": analysis}


HANDLERS = {
    "ping": _handle_ping,
    "init_room": _handle_init_room,
    "rebuild_room": _handle_rebuild_room,
    "delete_room": _handle_delete_room,
    "apply_command": _handle_apply_command,
    "preview_command": _handle_preview_command,
    "undo_status": _handle_undo_status,
    "undo_command": _handle_undo_command,
    "legal_options_view": _handle_legal_options,
    "ppo_advice": _handle_ppo_advice,
    "ppo_hint": _handle_ppo_hint,
    "ppo_analysis": _handle_ppo_analysis,
    "match_statistics": _handle_match_statistics,
    "ai_assist_step": _handle_ai_assist_step,
    "prepare_h_bridge": _handle_prepare_h_bridge,
    "apply_h_bridge": _handle_apply_h_bridge,
}


def main() -> None:
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                op = req.get("op")
                fn = HANDLERS.get(op)
                if fn is None:
                    resp = {"ok": False, "error": f"未知 worker 操作: {op}"}
                else:
                    resp = fn(req)
            except Exception as exc:
                resp = {"ok": False, "error": str(exc)}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    finally:
        _shutdown_all_wsl_clients()


if __name__ == "__main__":
    main()
