# SPDX-License-Identifier: Apache-2.0
"""Pretty printer / helpers for token dictionaries (tests and debugging)."""
from __future__ import annotations

import numpy as np

KIND_NAMES = ["GAME_START", "ROUND_START", "DORA", "ROUND_END", "REVEAL", "URA", "GAME_END", "SELF_DRAW", "OPP_TURN",
              "OPP_DRAW", "OPP_CALL", "RIICHI_ACCEPTED", "ACT_DISCARD", "ACT_RIICHI", "ACT_CHI", "ACT_PON", "ACT_KAN",
              "ACT_KAN_SELECT", "ACT_AGARI", "ACT_RYUKYOKU", "ACT_PASS", "SEAT"]
KIND = {n: i for i, n in enumerate(KIND_NAMES)}
OUTCOME = ["tsumo", "ron", "exhaustive", "nagashi", "kyuushu", "suufon", "suucha", "suukaikan", "sanchahou"]
CALL = ["chi", "pon", "daiminkan", "kakan", "ankan"]
TILE_NAMES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["0m", "0p", "0s"]
FLAG_NAMES = [(1, "tsumogiri"), (2, "riichi"), (4, "rinshan"), (8, "last"), (16, "chankan"), (32, "trunc"),
              (64, "aftercall"), (128, "omni"), (1 << 13, "update")]


def tn(t) -> str:
    t = int(t)
    return "-" if t == 255 else TILE_NAMES[t]


def fmt(out: dict, i: int) -> str:
    k = int(out["kind"][i])
    name = KIND_NAMES[k]
    parts = [name]
    a, tg, t, t2, sub = (int(out[x][i]) for x in ("actor", "target", "tile", "tile2", "sub"))
    if a != 255:
        parts.append(f"a{a}")
    if tg != 255:
        parts.append(f"->{tg}")
    if k == KIND["ROUND_END"]:
        parts.append(OUTCOME[sub])
    elif k == KIND["OPP_CALL"]:
        parts.append(CALL[sub])
    elif k == KIND["ACT_KAN_SELECT"]:
        parts.append(CALL[sub])
    elif k == KIND["ACT_CHI"]:
        parts.append(f"type{sub}")
    if t != 255:
        parts.append(tn(t))
    if t2 != 255:
        parts.append("/" + tn(t2))
    m = [tn(x) for x in out["meld"][i] if x != 255]
    if m:
        parts.append("[" + " ".join(m) + "]")
    fl = int(out["flags"][i])
    names = [n for b, n in FLAG_NAMES if fl & b]
    if k == KIND["ROUND_END"] and (fl >> 8) & 15:
        names.append("seats=%x" % ((fl >> 8) & 15))
    if k == KIND["REVEAL"] and fl & (1 << 12):
        names.append("winner")
    if names:
        parts.append("{" + ",".join(names) + "}")
    return " ".join(parts)


def seq(out: dict, lo: int = 0, hi: int | None = None) -> list[str]:
    hi = len(out["kind"]) if hi is None else hi
    return [fmt(out, i) for i in range(lo, hi)]


def kinds_of(out: dict, lo: int = 0, hi: int | None = None) -> list[str]:
    hi = len(out["kind"]) if hi is None else hi
    return [KIND_NAMES[int(k)] for k in out["kind"][lo:hi]]


def dump(out: dict, lo: int = 0, hi: int | None = None, decs: bool = True) -> str:
    dpos = {int(p): j for j, p in enumerate(out.get("dec_pos", []))}
    lines = []
    hi = len(out["kind"]) if hi is None else hi
    for i in range(lo, hi):
        s = f"{i:4d} {fmt(out, i)}"
        if decs and i in dpos:
            s += f"    <== decision target={int(out['dec_target'][dpos[i]])} w={float(out['dec_weight'][dpos[i]])}"
        lines.append(s)
    return "\n".join(lines)
