# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Cython C-compiled hot-path accelerator for `arknova.rl.encode`.

Auto-imported by `encode.py` when compiled via `python tools/build_cython.py`; falls back transparently
to pure Python when unavailable. Every routine is verified bit-exact against pure-Python `encode.py`.
"""
cimport cython
from libc.string cimport memset
import numpy as np
cimport numpy as cnp

cnp.import_array()


def fill_map_features_cy(list blds, dict bidx_dict, dict cidx_dict, int fallback, unsigned char[:, ::1] buf):
    """Fill [N_CELLS, CELL_FEATURES] map feature array directly in C."""
    cdef Py_ssize_t n_blds = len(blds)
    cdef Py_ssize_t i
    cdef int kind, sz, ci, n_cols = buf.shape[1]
    cdef unsigned char occ
    cdef object b, cell, kv
    for i in range(n_blds):
        b = blds[i]
        kv = bidx_dict.get(b.kind)
        kind = fallback if kv is None else <int>kv
        sz = <int>b.size
        occ = 1 if (b.occupied or b.used > 0) else 0
        for cell in b.cells:
            ci = <int>cidx_dict[cell]
            buf[ci, kind] = 1
            buf[ci, n_cols - 2] = <unsigned char>sz
            buf[ci, n_cols - 1] = occ


def fill_set_slice_cy(short[::1] sets, int start, int stop, object ids, dict card_index):
    """Fill `sets[start:stop]` from `ids` without temporary Python lists."""
    cdef int pos = start
    cdef object cid
    for cid in ids:
        if cid is not None:
            sets[pos] = <short>card_index[cid]
            pos += 1
            if pos >= stop:
                break


def compute_option_slots_cy(short[::1] sets, short[:, ::1] card_ids, int n_cards):
    """Map option card IDs to 1-based first slot index in `sets` using C stack LUT (zero np.flatnonzero)."""
    cdef Py_ssize_t n_sets = sets.shape[0]
    cdef Py_ssize_t n_opts = card_ids.shape[0]
    cdef Py_ssize_t n_cols = card_ids.shape[1]
    cdef Py_ssize_t i, j
    cdef short cid
    cdef short slot_lut[2048]
    cdef cnp.ndarray[cnp.int16_t, ndim=2] out_arr = np.empty((n_opts, n_cols), dtype=np.int16)
    cdef short[:, ::1] out = out_arr

    if n_cards > 2048:
        raise ValueError(f"n_cards={n_cards} exceeds stack LUT size 2048")
    memset(slot_lut, 0, n_cards * sizeof(short))
    for i in range(n_sets - 1, -1, -1):
        cid = sets[i]
        if cid > 0:
            slot_lut[cid] = <short>(i + 1)
    slot_lut[0] = 0
    for i in range(n_opts):
        for j in range(n_cols):
            out[i, j] = slot_lut[card_ids[i, j]]
    return out_arr


def option_rows_cy(
    object state,
    object frame,
    list options,
    bint compact_option_cells,
    dict card_index,
    dict word_index,
    dict cell_index,
    dict tank_alloc_index,
    set display_verbs,
    set display_frames,
    int unknown_id,
    int n_cells,
    int max_option_cells,
    int option_args,
    int option_cards,
    int option_numbers,
):
    """Cython-accelerated `_option_rows` with direct typed memoryview writes."""
    cdef Py_ssize_t n = len(options)
    cdef cnp.ndarray[cnp.int16_t, ndim=2] words_arr = np.zeros((n, 1 + option_args), dtype=np.int16)
    cdef cnp.ndarray[cnp.int16_t, ndim=2] card_ids_arr = np.zeros((n, option_cards), dtype=np.int16)
    cdef cnp.ndarray[cnp.float32_t, ndim=2] numbers_arr = np.zeros((n, option_numbers), dtype=np.float32)
    cdef cnp.ndarray[cnp.uint8_t, ndim=2] cells_arr
    if compact_option_cells:
        cells_arr = np.full((n, max_option_cells), n_cells, dtype=np.uint8)
    else:
        cells_arr = np.zeros((n, n_cells), dtype=np.uint8)

    cdef short[:, ::1] words = words_arr
    cdef short[:, ::1] card_ids = card_ids_arr
    cdef float[:, ::1] numbers = numbers_arr
    cdef unsigned char[:, ::1] cells = cells_arr

    cdef bint folders = frame.kind in display_frames
    cdef int fplayer = <int>frame.player
    cdef object fkind = frame.kind
    cdef bint is_act_animals = (fkind == "act_animals")
    cdef int state_n = <int>state.n
    cdef list buildings = state.players[fplayer].zoo.buildings
    cdef list display = state.display
    cdef Py_ssize_t disp_len = len(display)

    cdef Py_ssize_t i, j, offset, klen, p_idx
    cdef int n_cell, n_args, n_cards, n_numbers, wv, cid_i, ci, amt, tidx_val, part_i
    cdef bint folder
    cdef tuple key, allocations
    cdef object option, verb, source_enclosure, allocation, pair, bld_idx, cell, part, head, tail, cid_obj, w_obj, shown

    for i in range(n):
        option = options[i]
        key = <tuple>option.key
        verb = key[0]
        if verb == "play" or verb == "play_display" or verb == "aquarium_play" or verb == "aquarium_play_display":
            if "ignore_animal_requirements_3" in key[3:]:
                numbers[i, option_numbers - 2] = 1.0
        elif verb == "support":
            if "base_project_requirement_icon_1" in key[4:]:
                numbers[i, option_numbers - 1] = 1.0

        allocations = ()
        source_enclosure = None
        if verb == "aquarium_play" or verb == "aquarium_play_display" or verb == "migrate_aquarium":
            if verb == "migrate_aquarium":
                allocations = (key[3], key[2])
                if len(key) > 4:
                    source_enclosure = key[4]
                key = key[:2]
            else:
                allocations = (key[2],)
                key = key[:2] + key[3:]
        elif (verb == "release" or verb == "play_release" or verb == "play_release_display") and len(key) > 5:
            source_enclosure, allocation = key[5]
            allocations = ((), allocation)
            key = key[:5]

        if allocations:
            for j in range(len(allocations)):
                for bld_idx, amt in allocations[j]:
                    tidx_val = <int>tank_alloc_index[buildings[<int>bld_idx].kind]
                    numbers[i, 1 + 6 * j + tidx_val] = (<float>(amt + 1)) / 6.0

        n_cell = 0
        if source_enclosure is not None:
            if compact_option_cells:
                for cell in buildings[<int>source_enclosure].cells:
                    if n_cell < max_option_cells:
                        cells[i, n_cell] = <unsigned char>(<int>cell_index[cell])
                        n_cell += 1
            else:
                for cell in buildings[<int>source_enclosure].cells:
                    cells[i, <int>cell_index[cell]] = 1

        w_obj = word_index.get(verb)
        words[i, 0] = <short>(unknown_id if w_obj is None else <int>w_obj)
        n_args = 0
        n_cards = 0
        n_numbers = 0
        folder = (verb in display_verbs) or (folders and verb == "take")
        klen = len(key)
        for offset in range(1, klen):
            part = key[offset]
            if type(part) is str:
                if ":" in <str>part:
                    head, _, tail = (<str>part).partition(":")
                    cid_obj = card_index.get(tail)
                else:
                    head = part
                    tail = ""
                    cid_obj = card_index.get(head)
                cid_i = 0 if cid_obj is None else <int>cid_obj
                if cid_i and n_cards < option_cards:
                    card_ids[i, n_cards] = <short>cid_i
                    n_cards += 1
                if (tail or not cid_i) and n_args < option_args:
                    n_args += 1
                    w_obj = word_index.get(head)
                    words[i, n_args] = <short>(unknown_id if w_obj is None else <int>w_obj)
            elif type(part) is tuple:
                if compact_option_cells:
                    for cell in <tuple>part:
                        if n_cell < max_option_cells:
                            cells[i, n_cell] = <unsigned char>(<int>cell_index[cell])
                            n_cell += 1
                else:
                    for cell in <tuple>part:
                        cells[i, <int>cell_index[cell]] = 1
            else:
                part_i = <int>part
                if verb == "target":
                    part_i = (fplayer - part_i) % state_n
                if offset == 2 and is_act_animals and (verb == "play" or verb == "play_display"):
                    if compact_option_cells:
                        for cell in buildings[part_i].cells:
                            if n_cell < max_option_cells:
                                cells[i, n_cell] = <unsigned char>(<int>cell_index[cell])
                                n_cell += 1
                    else:
                        for cell in buildings[part_i].cells:
                            cells[i, <int>cell_index[cell]] = 1
                if folder or verb == "snap_two":
                    folder = False
                    shown = display[part_i] if part_i < disp_len else None
                    if shown is not None and n_cards < option_cards:
                        card_ids[i, n_cards] = <short>(<int>card_index[shown])
                        n_cards += 1
                if n_numbers < option_numbers - 2:
                    numbers[i, n_numbers] = (<float>(part_i + 1)) / 5.0
                    n_numbers += 1

    return words_arr, card_ids_arr, numbers_arr, cells_arr


def fill_player_features_cy(
    object player,
    float[::1] out,
    int pos,
    tuple actions_tuple,
    tuple token_kinds_tuple,
    tuple continents_tuple,
    tuple all_unis_tuple,
    tuple icons_tuple,
    dict bidx_dict,
    int n_bldg_kinds,
    tuple held_track_tiles_tuple,
    int n_cells,
    object icons_ro_fn,
):
    """Write all per-player scalar features directly into `out[pos:]` and return new `pos`."""
    cdef int p = pos
    cdef int i, j, idx, n_tok = len(token_kinds_tuple)
    cdef int sa_load = 0, la_load = 0, tn_load = 0
    cdef int kinds[16]
    cdef int empty[5]
    cdef bint has_slots = bool(player.slots)
    cdef set upgraded = player.upgraded
    cdef dict action_tokens = player.action_tokens
    cdef list pzoos = player.partner_zoos
    cdef list unis = player.universities
    cdef list ptokens = player.tokens
    cdef list blds = player.zoo.buildings
    cdef set claimed = player.claimed_continents
    cdef dict icons_d
    cdef object action, toks, bk, b, kv, ic_v, tile

    out[p] = (<float>player.money) / 50.0; p += 1
    out[p] = (<float>player.appeal) / 100.0; p += 1
    out[p] = (<float>player.conservation) / 40.0; p += 1
    out[p] = (<float>player.reputation) / 15.0; p += 1
    out[p] = (<float>player.xtokens) / 5.0; p += 1
    out[p] = (<float>player.workers) / 4.0; p += 1
    out[p] = (<float>player.active_workers) / 4.0; p += 1
    out[p] = (<float>len(player.hand)) / 10.0; p += 1
    out[p] = (<float>player.projects_supported) / 7.0; p += 1
    out[p] = (<float>player.victory_points) / 100.0; p += 1

    for action in actions_tuple:
        out[p] = 1.0 if (action in upgraded) else 0.0; p += 1
        out[p] = ((<float>player.action_power(action)) / 5.0) if has_slots else 0.0; p += 1
        toks = action_tokens.get(action)
        if toks:
            for j in range(n_tok):
                out[p] = <float>toks.count(token_kinds_tuple[j]); p += 1
        else:
            for j in range(n_tok):
                out[p] = 0.0; p += 1

    for i in range(len(continents_tuple)):
        out[p] = 1.0 if (continents_tuple[i] in pzoos) else 0.0; p += 1
    for i in range(len(all_unis_tuple)):
        out[p] = 1.0 if (all_unis_tuple[i] in unis) else 0.0; p += 1
    for i in range(len(ptokens)):
        out[p] = 1.0 if ptokens[i] else 0.0; p += 1

    icons_d = icons_ro_fn(player)
    for i in range(len(icons_tuple)):
        ic_v = icons_d.get(icons_tuple[i])
        out[p] = 0.0 if ic_v is None else (<float>(<int>ic_v)) / 5.0
        p += 1

    memset(kinds, 0, (n_bldg_kinds + 1) * sizeof(int))
    memset(empty, 0, 5 * sizeof(int))
    for i in range(len(blds)):
        b = blds[i]
        bk = b.kind
        kv = bidx_dict.get(bk)
        idx = n_bldg_kinds if kv is None else <int>kv
        kinds[idx] += 1
        if bk == "enclosure":
            if not b.occupied:
                j = <int>b.size
                if j > 5:
                    j = 5
                empty[j - 1] += 1
        elif bk == "small_aquarium":
            sa_load = <int>b.used
        elif bk == "large_aquarium":
            la_load = <int>b.used
        elif bk == "tunnel":
            tn_load = <int>b.used

    for i in range(n_bldg_kinds + 1):
        out[p] = (<float>kinds[i]) / 5.0; p += 1
    for i in range(5):
        out[p] = <float>empty[i]; p += 1
    out[p] = (<float>sa_load) / 2.0; p += 1
    out[p] = (<float>la_load) / 5.0; p += 1
    out[p] = (<float>tn_load) / 2.0; p += 1
    out[p] = (<float>len(player.zoo.cell_owner)) / (<float>n_cells); p += 1

    for tile in held_track_tiles_tuple:
        out[p] = 1.0 if player.has_track_tile(tile) else 0.0; p += 1
    out[p] = (<float>player.hand_limit) / 6.0; p += 1
    out[p] = (<float>len(player.stored_cards)) / 3.0; p += 1
    for i in range(len(continents_tuple)):
        out[p] = 1.0 if (continents_tuple[i] in claimed) else 0.0; p += 1
    return p


def fill_scalars_global_cy(
    object state,
    object frame,
    tuple seats,
    object me,
    list opponents,
    int max_seats,
    float[::1] out,
    int pos,
    int break_track_n,
    tuple continents_tuple,
    tuple universities_tuple,
    tuple animal_unis_tuple,
    object can_take_uni_fn,
    tuple bonus_tile_names_tuple,
    tuple frame_numbers_tuple,
    tuple frame_flags_tuple,
    dict map_name_idx,
    int n_maps,
    dict last_act_idx,
    int n_last_acts,
    list disc_list,
    int disc_len,
    int priv_scalars,
    object draft_view_fn,
    tuple draft_variants_tuple,
    tuple actions_tuple,
):
    """Write all global + frame + map + discard + draft + variants scalar features directly into `out[pos:]`."""
    cdef int p = pos
    cdef int state_n = <int>state.n
    cdef int i, j, idx, n_bnames = len(bonus_tile_names_tuple)
    cdef int n_dvars = len(draft_variants_tuple)
    cdef object pl, space, btiles, val, m_obj, la_obj, act, av_dict, priv_d, own
    cdef dict data = frame.data
    cdef dict state_bt = state.bonus_tiles
    cdef set pza = state.partner_zoos_available
    cdef set ua = state.universities_available
    cdef int me_idx = <int>me.idx

    for i in range(max_seats):
        out[p] = 1.0 if i < state_n else 0.0; p += 1
    out[p] = (<float>state.break_pos) / (<float>break_track_n); p += 1
    out[p] = (<float>state.donations) / 5.0; p += 1
    out[p] = (<float>len(state.deck)) / 200.0; p += 1
    out[p] = 1.0 if (state.final_turns is not None) else 0.0; p += 1
    out[p] = (<float>len(state.stack)) / 4.0; p += 1

    for i in range(state_n):
        out[p] = 1.0 if (state.end_by == seats[i].idx) else 0.0; p += 1
    p += (max_seats - state_n)

    for i in range(len(continents_tuple)):
        out[p] = 1.0 if (continents_tuple[i] in pza) else 0.0; p += 1
    for i in range(len(universities_tuple)):
        out[p] = 1.0 if (universities_tuple[i] in ua) else 0.0; p += 1
    for i in range(len(animal_unis_tuple)):
        out[p] = 1.0 if can_take_uni_fn(state, me_idx, animal_unis_tuple[i]) else 0.0; p += 1

    # Up to 2 lowest conservation bonus tile spaces
    j = 0
    for space in sorted(state_bt):
        if j >= 2:
            break
        btiles = state_bt[space]
        for i in range(n_bnames):
            out[p] = 1.0 if (bonus_tile_names_tuple[i] in btiles) else 0.0; p += 1
        j += 1
    p += n_bnames * (2 - j)

    btiles = state_bt.get(15)
    if btiles:
        for i in range(n_bnames):
            out[p] = 1.0 if (bonus_tile_names_tuple[i] in btiles) else 0.0; p += 1
    else:
        p += n_bnames

    for i in range(len(frame_numbers_tuple)):
        val = data.get(frame_numbers_tuple[i])
        if isinstance(val, int) and val:
            out[p] = (<float>(<int>val)) / 5.0
        p += 1
    for i in range(len(frame_flags_tuple)):
        if data.get(frame_flags_tuple[i]):
            out[p] = 1.0
        p += 1

    for i in range(state_n):
        m_obj = map_name_idx.get(state.map_name_for(seats[i].idx))
        if m_obj is not None:
            out[p + <int>m_obj] = 1.0
        p += n_maps
    p += n_maps * (max_seats - state_n)

    for i in range(len(opponents)):
        la_obj = last_act_idx.get(opponents[i].last_action)
        if la_obj is not None:
            out[p + <int>la_obj] = 1.0
        p += n_last_acts
    p += n_last_acts * (max_seats - state_n)

    if disc_list is not None:
        for i in range(priv_scalars - 1):
            out[p] = <float>disc_list[i]; p += 1
        out[p] = (<float>disc_len) / 50.0; p += 1
    else:
        p += priv_scalars

    if state.action_draft is not None:
        priv_d = draft_view_fn(state, me_idx)
        out[p] = (<float>priv_d["round"]) / 3.0; p += 1
        for i in range(state_n):
            out[p] = 1.0 if priv_d["submitted"][seats[i].idx] else 0.0; p += 1
        p += (max_seats - state_n)
        for own in (priv_d["packet"], priv_d["kept"], (priv_d["required"],)):
            for i in range(n_dvars):
                out[p] = 1.0 if (draft_variants_tuple[i] in own) else 0.0; p += 1
    else:
        p += 1 + max_seats + 3 * n_dvars

    for i in range(state_n):
        av_dict = seats[i].action_variants
        for act in actions_tuple:
            val = av_dict.get(act)
            idx = 0 if val is None else <int>val
            if 0 <= idx < 5:
                out[p + idx] = 1.0
            p += 5
    p += 5 * len(actions_tuple) * (max_seats - state_n)

    out[p] = 1.0 if (state.ruleset == "marine") else 0.0; p += 1
    out[p] = 1.0 if state.draft_enabled else 0.0; p += 1
    out[p] = 1.0 if state.peaceful else 0.0; p += 1
    out[p] = 1.0 if state.turn_flags.get("discard_boost") else 0.0; p += 1
    for i in range(state_n):
        out[p] = 1.0 if seats[i].discard_boost_unlocked else 0.0; p += 1
    p += (max_seats - state_n)
    return p


def fill_set_extras_cy(
    object state,
    object me,
    list opponents,
    float[:, ::1] out,
    int hand_start, int hand_stop,
    tuple zoo_starts, tuple zoo_stops,
    int disp_start,
    int proj_start, int proj_stop,
    int fin_start, int fin_stop,
    int reachable,
    object opening_card_fn,
    object marine_req_fn,
    object unmet_req_fn,
    object marine_spon_req_fn,
    object final_progress_fn,
):
    """Fill `[n_set_slots, SET_EXTRA]` directly in C via typed memoryview."""
    cdef int at, stop, folder, me_idx = <int>me.idx, n_seats = <int>state.n
    cdef int n_me, n_opp, n_blk, money, spon_power, s_idx
    cdef bint is_marine = (state.ruleset == "marine")
    cdef bint anim_up, has_slots
    cdef dict c, ctok, dmarks, ptoks, taken
    cdef set rescued
    cdef list hand_l, zoo_l, disp_l, projs_l, fin_l
    cdef object card_id, ctype, meets, affordable, tokens, owner, t_val, pl, fp_res
    cdef Py_ssize_t i, n_opps = len(opponents)

    if not state.setup_only:
        at = hand_start
        anim_up = "animals" in me.upgraded
        money = <int>me.money
        has_slots = bool(me.slots)
        spon_power = (
            <int>me.action_power("sponsors") + <int>me.xtokens + (1 if "sponsors" in me.upgraded else 0)
        ) if has_slots else 0
        hand_l = me.hand
        for i in range(min(len(hand_l), hand_stop - hand_start)):
            card_id = hand_l[i]
            c = opening_card_fn(state, card_id)
            ctype = c["type"]
            if ctype == "animal":
                meets = (not marine_req_fn(me, c, anim_up)) if is_marine else (unmet_req_fn(me, card_id) == 0)
                affordable = (c.get("cost") or 0) <= money
            elif ctype == "sponsor":
                meets = (
                    marine_spon_req_fn(state, me_idx, c)
                    if (is_marine and "sponsor_requirements" in c)
                    else (unmet_req_fn(me, card_id) == 0)
                )
                affordable = ((c.get("level") or 0) <= spon_power) if has_slots else False
            else:
                meets = False
                affordable = False
            out[at, 0] = 1.0 if meets else 0.0
            out[at, 1] = 1.0 if affordable else 0.0
            at += 1

    for s_idx in range(1 + n_opps):
        pl = me if s_idx == 0 else opponents[s_idx - 1]
        at = <int>zoo_starts[s_idx]
        stop = <int>zoo_stops[s_idx]
        ctok = pl.card_tokens
        rescued = pl.rescued_animals
        zoo_l = pl.zoo_cards
        for i in range(min(len(zoo_l), stop - at)):
            card_id = zoo_l[i]
            tokens = ctok.get(card_id, 0)
            out[at, 0] = (<float>(<int>tokens) if isinstance(tokens, int) else 1.0) / 5.0
            out[at, 1] = 1.0 if (card_id in rescued) else 0.0
            at += 1

    at = disp_start
    dmarks = state.display_marks
    disp_l = state.display
    for folder in range(min(len(disp_l), 6)):
        card_id = disp_l[folder]
        if card_id is not None:
            owner = dmarks.get(card_id)
            out[at, 0] = (<float>(folder + 1)) / 6.0
            out[at, 1] = 1.0 if (folder < reachable) else 0.0
            out[at, 2] = 1.0 if (owner == me_idx) else 0.0
            out[at, 3] = <float>((me_idx - <int>owner) % n_seats) if (owner is not None) else 0.0
            at += 1

    at = proj_start
    ptoks = state.project_tokens
    projs_l = state.base_projects + state.projects
    for i in range(min(len(projs_l), proj_stop - proj_start)):
        card_id = projs_l[i]
        taken = ptoks.get(card_id)
        if taken:
            n_me = 0; n_opp = 0; n_blk = 0
            for t_val in taken.values():
                if t_val == me_idx:
                    n_me += 1
                elif t_val == "blocked":
                    n_blk += 1
                elif isinstance(t_val, int):
                    n_opp += 1
            out[at, 0] = <float>n_me
            out[at, 1] = <float>n_opp
            out[at, 2] = <float>n_blk
            out[at, 3] = <float>(len(opening_card_fn(state, card_id).get("slots") or ()) - len(taken))
        else:
            out[at, 3] = <float>len(opening_card_fn(state, card_id).get("slots") or ())
        at += 1

    if not state.setup_only:
        at = fin_start
        fin_l = me.final_cards
        for i in range(min(len(fin_l), fin_stop - fin_start)):
            try:
                fp_res = final_progress_fn(state, me, fin_l[i], is_marine)
                out[at, 0] = (<float>fp_res[0]) / 4.0
                out[at, 1] = <float>fp_res[1]
            except Exception:
                pass
            at += 1

