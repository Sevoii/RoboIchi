# SPDX-License-Identifier: Apache-2.0
"""Round format: Mortal-46 decision rows <-> per-decision heads (docs/plans/round_format_plan.md section 3).

One shared module for the dataset (targets, legality, weights) and the future arena agent (head outputs -> environment
action). Everything is plain numpy and vectorised over the decision rows of one tokenizer output.

Mortal-46 layout (also the ``VecEnv.step`` action ids): 0-33 discard tile type, 34-36 discard red 5m/5p/5s, 37 riichi,
38/39/40 chi low/mid/high (low = the called tile is the lowest of the sequence), 41 pon, 42 kan (own turn) or daiminkan
(response), 43 agari (tsumo on our turn, ron on a response), 44 kyuushu, 45 pass.

Decision groups (a ``kan_select`` row is its own group):
  * turn rows (our draw, after riichi, after a call): the ``discard`` head always, plus ``turn_action`` when the mask
    offers more than discards (riichi / tsumo / kan / kyuushu);
  * response rows (mask bit 45 = pass is legal; an opponent discard or a chankan chance): ``response``;
  * kan-select rows: ``kan_select`` (34 tile types, legal bits 0-33 of the mask).

Heads and their labels
  turn_action   5 options (discard, riichi, tsumo, kan, kyuushu); applies at turn rows that offer more than discards.
  discard       34 tile types (a red 5 is its type); applies at turn rows whose label is a discard.
  discard_copy  4 bit logits: red 5m, red 5p, red 5s, tsumogiri.
                red_k   applies when the label is a discard of that suit's 5, the hand holds both the red and a normal
                        copy of it and the type is legal; label = the red one was discarded.
                tsumo.  applies when the label is exactly the drawn tile (same type and redness) and another identical
                        copy is in the hand; label = the ACT_DISCARD token's tsumogiri flag.
  response      7 options (pass, chi low, chi mid, chi high, pon, daiminkan, ron).
  call_red      4 logits (chi low, chi mid, chi high, pon), one per call variant; applies to the labelled variant when
                the call could be made with or without a red 5 from the hand; label = the ACT_CHI / ACT_PON meld
                holds a red 5.
  kan_select    34 tile types.

``derive_head_targets`` works on the arrays of one tokenizer call (round format or game format: it only needs token
arrays, the decision arrays and ``dec_pos`` in the same coordinates). A decision keyed on a ``SEAT`` or
``RIICHI_ACCEPTED`` token reads the hand from the last token before them (those tokens carry no / a stale hand).
"""

import numpy as np

from riichienv_ext import KINDS

HEADS = ("turn_action", "discard", "response", "kan_select", "discard_copy", "call_red")
TURN = ("discard", "riichi", "tsumo", "kan", "kyuushu")
RESPONSE = ("pass", "chi_low", "chi_mid", "chi_high", "pon", "daiminkan", "ron")
CALL_VARIANTS = ("chi_low", "chi_mid", "chi_high", "pon")
COPY_BITS = ("red_5m", "red_5p", "red_5s", "tsumogiri")

RED_TILE = (34, 35, 36)
RED_TYPE = (4, 13, 22)
FLAT_OF_TURN = (None, 37, 43, 42, 44)  # None: a discard (see ``discard_flat``)
FLAT_OF_RESPONSE = (45, 38, 39, 40, 41, 42, 43)

_K = KINDS
_NO_HAND = (_K["SEAT"], _K["RIICHI_ACCEPTED"])

TYPE_OF = np.array([*range(34), 4, 13, 22], np.int64)  # tile id (0-36) -> type
RED_OF_TYPE = np.full(34, -1, np.int64)  # type -> hand index of its red count (34-36) or -1
for _k, _t in enumerate(RED_TYPE):
    RED_OF_TYPE[_t] = 34 + _k
TURN_OF_FLAT = np.full(46, -1, np.int64)
TURN_OF_FLAT[:37] = 0
for _i, _f in enumerate(FLAT_OF_TURN):
    if _f is not None:
        TURN_OF_FLAT[_f] = _i
RESPONSE_OF_FLAT = np.full(46, -1, np.int64)
for _i, _f in enumerate(FLAT_OF_RESPONSE):
    RESPONSE_OF_FLAT[_f] = _i
LOW34 = (1 << 34) - 1


def popcount(x, bits=46):
    x = np.asarray(x).astype(np.int64)
    return sum((x >> k) & 1 for k in range(bits))


def _bit(x, k):
    return (x >> k) & 1


# ---------------------------------------------------------------------------------------------------- legality
def head_legal(mask, kan_select):
    """Per-head legal sets from the Mortal-46 mask rows.

    mask: int [D] (uint64 accepted); kan_select: bool [D]. Returns int64 arrays and bool group flags:
    ``turn`` (5 bits, bit 0 = some discard is legal), ``turn_applies`` (turn rows offering more than discards),
    ``disc`` (34 type bits, a red-5 bit counts for its type), ``resp`` (7 bits), ``is_turn`` / ``is_resp`` / ``is_kan``.
    Rows outside a group get 0 in that group's mask.
    """
    mask = np.asarray(mask).astype(np.int64)
    ks = np.asarray(kan_select).astype(bool)
    is_resp = _bit(mask, 45).astype(bool) & ~ks
    is_turn = ~ks & ~is_resp
    disc = mask & LOW34
    for k in range(3):
        disc = disc | (_bit(mask, 34 + k) << RED_TYPE[k])
    any_disc = ((mask & ((1 << 37) - 1)) != 0).astype(np.int64)
    turn = any_disc | (_bit(mask, 37) << 1) | (_bit(mask, 43) << 2) | (_bit(mask, 42) << 3) | (_bit(mask, 44) << 4)
    resp = (_bit(mask, 45) | (_bit(mask, 38) << 1) | (_bit(mask, 39) << 2) | (_bit(mask, 40) << 3)
            | (_bit(mask, 41) << 4) | (_bit(mask, 42) << 5) | (_bit(mask, 43) << 6))
    return {"is_turn": is_turn, "is_resp": is_resp, "is_kan": ks,
            "turn": np.where(is_turn, turn, 0), "turn_applies": is_turn & ((turn & ~1) != 0),
            "disc": np.where(is_turn, disc, 0), "resp": np.where(is_resp, resp, 0),
            "kan": np.where(ks, mask & LOW34, 0)}


def copy_red_legal(hand, disc_legal):
    """bool [D, 3]: the red 5 of that suit can be chosen (both a red and a normal copy in hand, type legal)."""
    hand = np.asarray(hand).astype(np.int64)
    out = np.zeros((len(hand), 3), bool)
    for k in range(3):
        red, norm = hand[:, 34 + k], hand[:, RED_TYPE[k]] - hand[:, 34 + k]
        out[:, k] = (red > 0) & (norm > 0) & _bit(np.asarray(disc_legal).astype(np.int64), RED_TYPE[k]).astype(bool)
    return out


def exact_count(hand, tile):
    """Copies of the exact tile (same type and redness) in each hand. hand [D, 37], tile int [D] (0-36)."""
    hand = np.asarray(hand).astype(np.int64)
    tile = np.asarray(tile).astype(np.int64)
    rows = np.arange(len(hand))
    t = np.clip(tile, 0, 36)
    ty = TYPE_OF[t]
    red = RED_OF_TYPE[ty]
    return np.where(t >= 34, hand[rows, t], hand[rows, ty] - np.where(red >= 0, hand[rows, np.maximum(red, 0)], 0))


def tsumogiri_legal(hand, drawn):
    """bool [D]: the drawn tile (drawn < 0: none) and another identical copy are both in the hand."""
    drawn = np.asarray(drawn).astype(np.int64)
    return (drawn >= 0) & (exact_count(hand, drawn) >= 2)


def call_red_legal(hand, claimed, variant):
    """bool [D]: the call could be made both with and without a red 5 from the hand.

    hand [D, 37] before the call, claimed int [D] (exact tile of the opponent's discard), variant int [D] in
    0 chi low, 1 chi mid, 2 chi high, 3 pon.
    """
    hand = np.asarray(hand).astype(np.int64)
    claimed = np.clip(np.asarray(claimed).astype(np.int64), 0, 36)
    variant = np.asarray(variant).astype(np.int64)
    rows = np.arange(len(hand))
    ct = TYPE_OF[claimed]

    def choice(ty, n_need):  # types ty [D]: a 5 with a red and enough normal copies to make both variants
        is5 = (ty % 9 == 4) & (ty < 27)
        ty = np.clip(ty, 0, 33)
        red = np.where(is5, hand[rows, np.maximum(RED_OF_TYPE[ty], 0)], 0)
        norm = hand[rows, ty] - red
        if n_need == 1:
            return is5 & (red >= 1) & (norm >= 1)
        return is5 & (norm >= 2) & (((red >= 1) & (norm >= 1)) | (red >= 2))

    offs = np.array([[1, 2], [-1, 1], [-2, -1], [0, 0]])[np.clip(variant, 0, 3)]
    chi = choice(ct + offs[:, 0], 1) | choice(ct + offs[:, 1], 1)
    return np.where(variant == 3, choice(ct, 2), chi & (variant < 3))


# ---------------------------------------------------------------------------------------------------- targets
def hand_source(kind):
    """Index of the last token at or before each position that carries a hand (not SEAT / RIICHI_ACCEPTED)."""
    kind = np.asarray(kind)
    bad = (kind == _NO_HAND[0]) | (kind == _NO_HAND[1])
    return np.maximum.accumulate(np.where(bad, -1, np.arange(len(kind))))


def drawn_tile(kind, tile, pos):
    """Exact drawn tile at each decision position (SELF_DRAW, or the ACT_RIICHI that follows it), else -1."""
    kind, tile, pos = np.asarray(kind), np.asarray(tile), np.asarray(pos).astype(np.int64)
    prev = np.maximum(pos - 1, 0)
    after_riichi = (kind[pos] == _K["ACT_RIICHI"]) & (pos > 0) & (kind[prev] == _K["SELF_DRAW"])
    return np.where(kind[pos] == _K["SELF_DRAW"], tile[pos].astype(np.int64),
                    np.where(after_riichi, tile[prev].astype(np.int64), -1))


def derive_head_targets(o):
    """Head targets of every decision row of tokenizer output ``o`` (token arrays + dec_* arrays).

    Returns (all indexed by decision row):
      dec_turn_t int8 (-1 not applicable, else index into TURN), dec_turn_m int8 (5 legal bits),
      dec_disc_t int8 (-1 or tile type), dec_disc_m int64 (34 legal type bits),
      dec_resp_t int8 (-1 or index into RESPONSE), dec_resp_m int8 (7 legal bits),
      dec_copy_a uint8 (bits red_5m red_5p red_5s tsumogiri: the bit applies), dec_copy_t uint8 (their labels),
      dec_call_i int8 (-1 or CALL_VARIANTS index the label applies to), dec_call_t uint8 (label: red 5 used),
      dec_hw float32 [D, 6] (per-head decision weight, HEADS order: the flat ``dec_weight`` where the head applies
      and has more than one legal option, else 0).
    The kan-select head keeps ``dec_kan_select`` / ``dec_target`` / ``dec_mask`` (34 tile types).
    """
    kind, tile, hand, flags, meld = (np.asarray(o[k]) for k in ("kind", "tile", "hand", "flags", "meld"))
    pos = np.asarray(o["dec_pos"]).astype(np.int64)
    t = np.asarray(o["dec_target"]).astype(np.int64)
    mask = np.asarray(o["dec_mask"]).astype(np.int64)
    ks = np.asarray(o["dec_kan_select"]).astype(bool)
    wflat = np.asarray(o["dec_weight"]).astype(np.float32)
    D = len(pos)
    leg = head_legal(mask, ks)
    is_turn, is_resp = leg["is_turn"], leg["is_resp"]
    nxt = np.minimum(pos + 1, len(kind) - 1)
    h = hand[hand_source(kind)[pos]].astype(np.int64) if D else np.zeros((0, 37), np.int64)

    # ---- turn_action / discard
    is_disc = is_turn & (t <= 36)
    turn_t = np.where(leg["turn_applies"], TURN_OF_FLAT[t], -1)
    ty = TYPE_OF[np.clip(t, 0, 36)]
    disc_t = np.where(is_disc, ty, -1)
    # ---- response
    resp_t = np.where(is_resp, RESPONSE_OF_FLAT[t], -1)
    # ---- discard_copy
    copy_a = np.zeros(D, np.int64)
    copy_t = np.zeros(D, np.int64)
    red_ok = copy_red_legal(h, leg["disc"]) if D else np.zeros((0, 3), bool)
    for k in range(3):
        app = is_disc & (ty == RED_TYPE[k]) & red_ok[:, k]
        copy_a |= app.astype(np.int64) << k
        copy_t |= (app & (t == 34 + k)).astype(np.int64) << k
    drawn = drawn_tile(kind, tile, pos) if D else np.zeros(0, np.int64)
    app = is_disc & (t == drawn) & tsumogiri_legal(h, drawn) & (kind[nxt] == _K["ACT_DISCARD"])
    copy_a |= app.astype(np.int64) << 3
    copy_t |= (app & ((flags[nxt] & 1) != 0)).astype(np.int64) << 3
    # ---- call_red
    is_call = is_resp & (t >= 38) & (t <= 41)
    variant = np.clip(t - 38, 0, 3)
    claimed = np.where(is_call, tile[nxt].astype(np.int64), 0)
    call_ok = is_call & call_red_legal(h, claimed, variant)
    used = ((meld[nxt] >= 34) & (meld[nxt] <= 36)).any(-1) if D else np.zeros(0, bool)
    call_i = np.where(call_ok, variant, -1)
    call_t = (call_ok & used).astype(np.int64)

    base = np.where(wflat > 0, wflat, 0.0).astype(np.float32)
    hw = np.stack([
        np.where(leg["turn_applies"], base, 0), np.where(is_disc & (popcount(leg["disc"], 34) >= 2), base, 0),
        np.where(is_resp & (popcount(leg["resp"], 7) >= 2), base, 0),
        np.where(ks & (popcount(leg["kan"], 34) >= 2), base, 0),
        np.where(copy_a != 0, base, 0), np.where(call_i >= 0, base, 0)], -1).astype(np.float32).reshape(D, 6)
    return {"dec_turn_t": turn_t.astype(np.int8), "dec_turn_m": leg["turn"].astype(np.int8),
            "dec_disc_t": disc_t.astype(np.int8), "dec_disc_m": leg["disc"].astype(np.int64),
            "dec_resp_t": resp_t.astype(np.int8), "dec_resp_m": leg["resp"].astype(np.int8),
            "dec_copy_a": copy_a.astype(np.uint8), "dec_copy_t": copy_t.astype(np.uint8),
            "dec_call_i": call_i.astype(np.int8), "dec_call_t": call_t.astype(np.uint8), "dec_hw": hw}


# ------------------------------------------------------------------------------------- heads -> environment action
def discard_flat(disc_type, red=False):
    """Mortal-46 id of a discard: the type, or the red 5 of that suit when ``red`` and the type is a 5."""
    disc_type = int(disc_type)
    return 34 + RED_TYPE.index(disc_type) if red and disc_type in RED_TYPE else disc_type


def turn_flat(turn_choice, disc_type=None, red=False):
    """Environment action of our-turn heads: ``turn_choice`` index into TURN; a discard needs ``disc_type``."""
    f = FLAT_OF_TURN[int(turn_choice)]
    if f is None:
        if disc_type is None:
            raise ValueError("a discard needs the discard head's tile type")
        return discard_flat(disc_type, red)
    return f


def response_flat(response_choice):
    """Environment action of the ``response`` head (index into RESPONSE)."""
    return FLAT_OF_RESPONSE[int(response_choice)]


def choose_discard(disc_logits, red_logits, tsumogiri_logit, legal_types, hand, drawn):
    """Greedy discard from the heads of one decision: (Mortal-46 id, tsumogiri preference).

    disc_logits [34], red_logits [3] (red 5m/5p/5s), tsumogiri_logit scalar, legal_types: 34 bool, hand [37] counts at the
    decision, drawn: exact drawn tile or -1. The red logit only counts when both copies are in the hand (otherwise the
    only existing copy is discarded); tsumogiri is only meaningful when the drawn tile has an identical copy.
    """
    logits = np.where(np.asarray(legal_types, bool), np.asarray(disc_logits, np.float64), -np.inf)
    ty = int(np.argmax(logits))
    hand = np.asarray(hand, np.int64)
    flat, tsumogiri = ty, False
    if ty in RED_TYPE:
        k = RED_TYPE.index(ty)
        red, norm = hand[34 + k], hand[ty] - hand[34 + k]
        if red > 0 and norm > 0:
            flat = 34 + k if red_logits[k] > 0 else ty
        elif red > 0:
            flat = 34 + k
    exact = flat
    tsumogiri = bool(drawn >= 0 and exact == drawn and exact_count(hand[None], np.array([drawn]))[0] >= 2
                     and tsumogiri_logit > 0)
    return flat, tsumogiri
