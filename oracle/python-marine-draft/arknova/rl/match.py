"""Games between two networks, batched on one device: for evaluation during and after training."""
import math

import torch

from .. import cards
from . import encode, model
from .env import SelfPlayEnv, _safe_step
from .v1 import encode as encode_v1, model as model_v1
from .v2 import encode as encode_v2, model as model_v2
from .v16 import encode as encode_v16, model as model_v16

VERSIONS = {1: (encode_v1, model_v1), 2: (encode_v2, model_v2), 16: (encode_v16, model_v16)}
if encode.VERSION != 16:
    VERSIONS[encode.VERSION] = (encode, model)


def load(checkpoint, device):
    """(network, its encoder module) from a checkpoint file; checkpoints without a version are v1."""
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    version = saved.get("version", 1)
    if version not in VERSIONS:
        raise ValueError(f"checkpoint encoder version {version} is unavailable in this build")
    encoder, module = VERSIONS[version]
    net = (module.Net(**saved.get("net", {})) if version >= 2 else module.Net()).to(device)
    state_dict = saved["model"]
    if version in (16, encode.VERSION) and any(
        k in state_dict and state_dict[k].shape != net.state_dict()[k].shape
        for k in ("card_features", "card_id.weight", "card_printed.weight")
    ):
        module.load_compatible_state_dict(net, state_dict)
    else:
        net.load_state_dict(state_dict)
    net.eval()
    net.lookahead = saved.get("lookahead", False)  # v3 networks may be trained with look-ahead features
    net.map_encoder = bool(saved.get("net", {}).get("map_encoder", False))
    net.max_seats = int(saved.get("net", {}).get("max_seats", 4))
    return net, encoder


def _choose(net, encoder, envs, device, generator=None):
    """Each game's option: the most likely one, or sampled from the policy when a generator is given."""
    extra = {"lookahead": True} if getattr(net, "lookahead", False) else {}
    ver = getattr(encoder, "VERSION", 0)
    if getattr(net, "map_encoder", False) and ver >= 16:
        extra["compact_maps"] = True
    if ver >= 17:
        extra["max_seats"] = getattr(net, "max_seats", 4)
    batch = model.to_tensors(encoder.collate([encoder.observe(e.state, e.options, **extra) for e in envs]), device)
    with torch.no_grad():
        logits, _, _ = net(batch)
    out = []
    for part in torch.split(logits, batch["counts"].tolist()):
        if generator is None:
            out.append(int(part.argmax()))
        else:
            out.append(int(torch.multinomial(torch.softmax(part, 0), 1, generator=generator)))
    return out


class MatchMargins(list):
    """Per-game margins list (`NaN` for failed/truncated games) carrying structured `.records`."""

    def __init__(self, iterable=(), *, records=None):
        super().__init__(iterable)
        self.records = list(records) if records is not None else []


def _classify_record(game_idx, deal, my_seat, seats, info, *, record_scores_fallback=True):
    """Build a canonical per-game evaluation ledger record from terminal env/bot `info`."""
    if info.get("crashed"):
        status = "failed"
    elif info.get("finished"):
        status = "finished"
    else:
        status = "truncated"

    raw_scores = info.get("scores")
    scores = [int(x) for x in raw_scores] if raw_scores is not None else ([0] * seats if record_scores_fallback else [])
    if status == "finished":
        winners = [int(w) for w in info.get("winners", ())]
        best_opp = max(scores[s] for s in range(seats) if s != my_seat)
        margin = int(scores[my_seat] - best_opp)
        if my_seat in winners:
            outcome = "tie" if len(winners) > 1 else "win"
        else:
            outcome = "loss"
    else:
        winners = []
        margin = None
        outcome = None

    rec = {
        "game": int(game_idx),
        "deal": int(deal),
        "seed": info.get("seed"),
        "seat": int(my_seat),
        "seat_maps": list(info.get("seat_maps") or ()),
        "status": status,
        "outcome": outcome,
        "scores": scores,
        "winners": winners,
        "margin": margin,
        "decisions": int(info.get("decisions", 0)),
    }
    if "error" in info:
        rec["error"] = info["error"]
    return rec


def match(first, second, games, device, seed=0, sample=False, actions=None, maps=("map0",), *,
          marine_preview=False, marine_draft=True, peaceful=False, mixed_seat_maps=False, seats=2,
          promo_packs=(), return_records=False):
    """`first` and `second` are (network, encoder). Each seat assignment rotates over `games // seats`
    deals (games `k * seats .. k * seats + seats - 1` share a deal), taking its most likely option,
    or sampling from its policy with `sample`. Returns `MatchMargins` carrying per-game `.records`
    (or the list of per-game ledger dicts directly when `return_records=True`). A dict passed as
    `actions` counts first's main actions. Deal k is on maps[k % len(maps)]."""
    promo_packs = cards.parse_promo_packs(promo_packs)
    generator = torch.Generator(device=device).manual_seed(seed) if sample else None
    envs = []
    for g in range(games):
        deal = g // seats
        i = deal % len(maps)
        assigned = tuple(maps[(i + s) % len(maps)] for s in range(seats)) if mixed_seat_maps else None
        envs.append(SelfPlayEnv(seed * 100003 + deal, maps=(maps[i],), marine_preview=marine_preview,
                               marine_draft=marine_draft, peaceful=peaceful, seat_maps=assigned, seats=seats,
                               promo_packs=promo_packs))
    seat = [g % seats for g in range(games)]  # first's seat in game g
    records = [None] * games
    while any(r is None for r in records):
        for side, (net, encoder) in enumerate((first, second)):
            mine = [g for g in range(games) if records[g] is None and (envs[g].player == seat[g]) == (side == 0)]
            if not mine:
                continue
            for g, index in zip(mine, _choose(net, encoder, [envs[g] for g in mine], device, generator)):
                key = envs[g].options[index].key
                if actions is not None and side == 0:
                    if key[0] == "act":
                        actions[key[1]] = actions.get(key[1], 0) + 1
                    elif key[0] == "xtoken":
                        actions["xtoken"] = actions.get("xtoken", 0) + 1
                # an engine error is recorded for replay and tagged status="failed" in the ledger
                _, done, info = _safe_step(envs[g], index, 0.0)
                if done:
                    records[g] = _classify_record(g, g // seats, seat[g], seats, info)
    if return_records:
        return records
    return MatchMargins(
        [float(r["margin"]) if r["status"] == "finished" else float("nan") for r in records],
        records=records,
    )


def summary(margins, group=2):
    """Separated ledger summary for natural finishes (wins/losses/ties via official support tie-breaks),
    truncated games, and failed games. Score margins and win rate are computed strictly over natural
    finishes; per-deal clustering uses finished games per `group` deal slice."""
    records = getattr(margins, "records", None)
    if records is None and isinstance(margins, (list, tuple)) and margins and isinstance(margins[0], dict):
        records = list(margins)
    if records is not None:
        games = len(records)
        wins = sum(1 for r in records if r["outcome"] == "win")
        losses = sum(1 for r in records if r["outcome"] == "loss")
        ties = sum(1 for r in records if r["outcome"] == "tie")
        failed = sum(1 for r in records if r["status"] == "failed")
        truncated = sum(1 for r in records if r["status"] == "truncated")
        finished = wins + losses + ties
        assert games == finished + failed + truncated, (
            f"ledger conservation failed: games={games} != {finished}+{failed}+{truncated}"
        )
        fin_margins = [r["margin"] for r in records if r["status"] == "finished"]
        deals = []
        for i in range(0, games, group):
            vals = [r["margin"] for r in records[i:i + group] if r["status"] == "finished"]
            if vals:
                deals.append(sum(vals) / len(vals))
        if fin_margins:
            mean = sum(fin_margins) / len(fin_margins)
            k = len(deals)
            error = math.sqrt(sum((d - mean) ** 2 for d in deals) / (k - 1) / k) if k > 1 else 0.0
            margin_val, error_val = round(mean, 2), round(error, 2)
            win_rate = round((wins + 0.5 * ties) / finished, 3)
        else:
            margin_val, error_val, win_rate = None, None, 0.0
        return {
            "games": games,
            "finished": finished,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "failed": failed,
            "truncated": truncated,
            "win_rate": win_rate,
            "margin": margin_val,
            "error": error_val,
        }

    # Legacy fallback for bare float sequences without `.records`.
    n = len(margins)
    finite = [(i, m) for i, m in enumerate(margins) if math.isfinite(m)]
    fin_vals = [m for _, m in finite]
    deals = []
    for i in range(0, n, group):
        vals = [m for m in margins[i:i + group] if math.isfinite(m)]
        if vals:
            deals.append(sum(vals) / len(vals))
    if not fin_vals:
        return {"games": n, "finished": 0, "wins": 0, "losses": 0, "ties": 0,
                "failed": 0, "truncated": n, "win_rate": 0.0, "margin": None, "error": None}
    mean = sum(fin_vals) / len(fin_vals)
    k = len(deals)
    error = math.sqrt(sum((d - mean) ** 2 for d in deals) / (k - 1) / k) if k > 1 else 0.0
    wins, losses = sum(m > 0 for m in fin_vals), sum(m < 0 for m in fin_vals)
    ties = len(fin_vals) - wins - losses
    return {
        "games": n,
        "finished": len(fin_vals),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "failed": 0,
        "truncated": n - len(fin_vals),
        "win_rate": round((wins + 0.5 * ties) / len(fin_vals), 3),
        "margin": round(mean, 2),
        "error": round(error, 2),
    }
