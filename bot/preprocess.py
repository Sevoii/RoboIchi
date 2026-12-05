"""Preprocess Tenhou mjlogs (SQLite) into compact, lossless, sharded .npz files.

Each shard holds the full mjai event stream of ~N games (all hidden info kept:
every hand, every draw) plus Mortal-style per-player decision labels and legal
masks, so an autoregressive event-sequence model can be trained without
re-parsing XML.

Usage (full run):
    .venv/Scripts/python.exe bot/preprocess.py --db db/all_games_clean.db \
        --out data/shards --workers 14

Shards are named shard_{first_db_id:08d}.npz and cover db ids
[first_db_id, first_db_id + games_per_shard). Existing shards are skipped, so an
interrupted run can simply be restarted with the same arguments. A sidecar
shard_XXXXXXXX.json holds per-shard stats and the list of failed games;
manifest.json summarises the run.

------------------------------------------------------------------------------
Tile ids (uint8)   0-8 = 1m-9m, 9-17 = 1p-9p, 18-26 = 1s-9s,
                   27-33 = E S W N P F C, 34/35/36 = 5mr/5pr/5sr (aka),
                   255 = none.  (Same as Mortal/libriichi tile ids.)
Event types (uint8, ``EV_TYPES``):
    0 start_game  1 start_kyoku  2 tsumo  3 dahai  4 chi  5 pon  6 daiminkan
    7 kakan  8 ankan  9 dora  10 reach  11 reach_accepted  12 hora
    13 ryukyoku  14 end_kyoku  15 end_game
Bakaze (uint8): 0 E, 1 S, 2 W, 3 N.
Actions (Mortal v4, 46): 0-36 discard tile id, 37 riichi, 38/39/40 chi
    low/mid/high, 41 pon, 42 kan, 43 agari, 44 ryukyoku, 45 pass.  A kan
    decision (42) is followed by a kan_select row whose action is the
    de-aka'd tile id (0-33) of the kan.

Shard arrays (prefix = table; "row" = row index inside the same shard):
  events  (one row per mjai event, in game order; E rows)
    ev_type      u8[E]     EV_TYPES
    ev_actor     u8[E]     0-3 or 255
    ev_target    u8[E]     0-3 or 255  (chi/pon/daiminkan/hora)
    ev_pai       u8[E]     tile id or 255; for dora/start_kyoku = dora marker
    ev_consumed  u8[E,4]   tile ids, 255-padded, original order
    ev_flags     u8[E]     bit0 = tsumogiri (dahai)
  kyoku   (one row per start_kyoku; K rows)
    ky_game u32, ky_event_row u32, ky_bakaze u8, ky_kyoku u8 (1-4),
    ky_honba u8, ky_kyotaku u8, ky_oya u8, ky_dora_marker u8,
    ky_scores i32[K,4], ky_tehais u8[K,4,13]
  outcome (one row per hora/ryukyoku; O rows)
    oc_game u32, oc_event_row u32, oc_kind u8 (0 hora, 1 ryukyoku),
    oc_actor u8, oc_target u8 (255 for ryukyoku), oc_deltas i32[O,4],
    oc_ura_markers u8[O,5] (255-padded; hora only)
  decisions (one row per (player, decision point); D rows, sorted by
             event_row, player, kan_select)
    dec_game u32, dec_player u8, dec_event_row u32 (the decision is taken
    right after observing this event; the chosen action is realised by the
    following event(s), or by nothing for a pass), dec_action u8,
    dec_mask u64 (bit i = action i legal), dec_kan_select bool,
    dec_kyoku u8 (kyoku index within game, 0-based), dec_at_turn u8
  games (G rows)
    g_db_id i64, g_log_id S31, g_names S[G,4] (utf-8 bytes),
    g_kyoku_first u8, g_aka_flag bool,
    g_ev_off i64[G+1], g_ky_off i64[G+1], g_oc_off i64[G+1], g_dec_off i64[G+1]
        (game g owns rows [off[g], off[g+1]) of each table),
    g_final_scores i32[G,4], g_rank_by_player u8[G,4] (0 = 1st),
    g_dan u8[G,4], g_rate f32[G,4] (from <UN dan=.. rate=..>, 255/nan if absent),
    g_go_type i32 (<GO type=..>), g_lobby i32,
    g_is_val bool (md5(log_id) % 100 == 0)

Keys intentionally dropped from the mjai stream: none (round trip is exact).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

import numpy as np

# ----------------------------------------------------------------------------
# Enums
# ----------------------------------------------------------------------------
TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
TILE_ID = {t: i for i, t in enumerate(TILES)}
NONE = 255

EV_TYPES = [
    "start_game", "start_kyoku", "tsumo", "dahai", "chi", "pon", "daiminkan",
    "kakan", "ankan", "dora", "reach", "reach_accepted", "hora", "ryukyoku",
    "end_kyoku", "end_game",
]
EV_ID = {t: i for i, t in enumerate(EV_TYPES)}
(T_START_GAME, T_START_KYOKU, T_TSUMO, T_DAHAI, T_CHI, T_PON, T_DAIMINKAN,
 T_KAKAN, T_ANKAN, T_DORA, T_REACH, T_REACH_ACC, T_HORA, T_RYUKYOKU,
 T_END_KYOKU, T_END_GAME) = range(16)
BAKAZE = ["E", "S", "W", "N"]
BAKAZE_ID = {b: i for i, b in enumerate(BAKAZE)}

ACTION_NAMES = [f"discard_{t}" for t in TILES] + [
    "riichi", "chi_low", "chi_mid", "chi_high", "pon", "kan", "agari", "ryukyoku", "pass"]

UN_RE = re.compile(r"<UN\s[^>]*\bdan=\"([^\"]*)\"[^>]*>")
UN_ATTR_RE = re.compile(r"(\w+)=\"([^\"]*)\"")
GO_RE = re.compile(r"<GO\s([^>]*)>")

SHARD_PREFIX = "shard_"


def is_val(log_id: str) -> bool:
    return int(hashlib.md5(log_id.encode()).hexdigest(), 16) % 100 == 0


def parse_header(xml: str):
    """Return (dan[4] u8, rate[4] f32, go_type, lobby) from the mjlog XML."""
    dan = np.full(4, NONE, np.uint8)
    rate = np.full(4, np.nan, np.float32)
    m = UN_RE.search(xml)
    if m:
        attrs = dict(UN_ATTR_RE.findall(m.group(0)))
        d = [int(v) for v in attrs.get("dan", "").split(",") if v != ""]
        r = [float(v) for v in attrs.get("rate", "").split(",") if v != ""]
        dan[: min(4, len(d))] = d[:4]
        rate[: min(4, len(r))] = r[:4]
    go_type, lobby = -1, -1
    m = GO_RE.search(xml)
    if m:
        attrs = dict(UN_ATTR_RE.findall(m.group(1)))
        go_type = int(attrs.get("type", -1))
        lobby = int(attrs.get("lobby", -1))
    return dan, rate, go_type, lobby


# ----------------------------------------------------------------------------
# Shard builder
# ----------------------------------------------------------------------------
class ShardBuilder:
    def __init__(self):
        # events: one packed u8[n, 9] chunk per game
        # (type, actor, target, pai, flags, consumed0..3) -- keeps worker RAM ~9 B/event
        self.ev_chunks = []
        self.n_ev = 0
        # kyoku
        self.ky = {k: [] for k in ("game", "event_row", "bakaze", "kyoku", "honba", "kyotaku",
                                   "oya", "dora_marker", "scores", "tehais")}
        # outcome
        self.oc = {k: [] for k in ("game", "event_row", "kind", "actor", "target", "deltas", "ura")}
        # decisions (numpy chunks)
        self.dec = {k: [] for k in ("game", "player", "event_row", "action", "mask",
                                    "kan_select", "kyoku", "at_turn")}
        self.n_dec = 0
        # games
        self.g = {k: [] for k in ("db_id", "log_id", "names", "kyoku_first", "aka_flag",
                                  "final_scores", "rank_by_player", "dan", "rate",
                                  "go_type", "lobby", "is_val")}
        self.ev_off, self.ky_off, self.oc_off, self.dec_off = [0], [0], [0], [0]

    @property
    def n_games(self):
        return len(self.g["db_id"])

    def add_game(self, db_id: int, log_id: str, xml: str, events: list, gameplays) -> None:
        """Encode one game. Raises on anything unexpected (nothing is appended then)."""
        gi = self.n_games
        base = self.n_ev
        # ---- encode events into local buffers first (so a failure leaves no partial state)
        rows = []
        ky_rows, oc_rows = [], []
        start = events[0]
        if start["type"] != "start_game" or events[-1]["type"] != "end_game":
            raise ValueError("bad game framing")
        T = TILE_ID
        for i, e in enumerate(events):
            t = EV_ID[e["type"]]
            a = e.get("actor", NONE)
            g = e.get("target", NONE)
            p = NONE
            f = 0
            cons = (NONE, NONE, NONE, NONE)
            if "pai" in e:
                p = T[e["pai"]]
            if "consumed" in e:
                c = [T[x] for x in e["consumed"]]
                cons = tuple(c + [NONE] * (4 - len(c)))
            if t == T_DAHAI:
                f = 1 if e["tsumogiri"] else 0
            elif t == T_DORA:
                p = T[e["dora_marker"]]
            elif t == T_START_KYOKU:
                p = T[e["dora_marker"]]
                ky_rows.append((gi, base + i, BAKAZE_ID[e["bakaze"]], e["kyoku"], e["honba"],
                                e["kyotaku"], e["oya"], p, e["scores"],
                                bytes(T[x] for h in e["tehais"] for x in h)))
            elif t == T_HORA:
                ura = [T[x] for x in e["ura_markers"]]
                oc_rows.append((gi, base + i, 0, a, g, e["deltas"], ura + [NONE] * (5 - len(ura))))
            elif t == T_RYUKYOKU:
                oc_rows.append((gi, base + i, 1, NONE, NONE, e["deltas"], [NONE] * 5))
            rows.append((t, a, g, p, f) + cons)

        # ---- decisions from libriichi (one Gameplay per seat)
        parts = []
        grp = None
        for gp in gameplays:
            pid = gp.take_player_id()
            acts = np.asarray(gp.take_actions(), np.int64)
            n = len(acts)
            if grp is None:
                grp = gp.take_grp()
            parts.append((
                np.full(n, pid, np.uint8),
                np.asarray(gp.take_event_idxs(), np.uint32) + np.uint32(base),
                acts.astype(np.uint8),
                np.asarray(gp.take_mask_bits(), np.uint64),
                np.asarray(gp.take_kan_selects(), np.bool_),
                np.frombuffer(gp.take_at_kyoku(), np.uint8),  # Vec<u8> -> bytes
                np.frombuffer(gp.take_at_turns(), np.uint8),
            ))
        if len(parts) != 4:
            raise ValueError(f"expected 4 gameplays, got {len(parts)}")
        player, erow, act, mask, ks, kyo, turn = (np.concatenate(x) for x in zip(*parts))
        order = np.lexsort((ks, player, erow))
        final_scores = list(grp.take_final_scores())
        rank_by_player = list(grp.take_rank_by_player())
        dan, rate, go_type, lobby = parse_header(xml)

        packed = np.array(rows, np.uint8)
        if any(len(r[9]) != 52 for r in ky_rows):
            raise ValueError("tehais must be 4x13")

        # ---- commit
        self.ev_chunks.append(packed)
        self.n_ev += len(packed)
        for r in ky_rows:
            for k, v in zip(self.ky, r):
                self.ky[k].append(v)
        for r in oc_rows:
            for k, v in zip(self.oc, r):
                self.oc[k].append(v)
        nd = len(order)
        for k, v in zip(("player", "event_row", "action", "mask", "kan_select", "kyoku", "at_turn"),
                        (player, erow, act, mask, ks, kyo, turn)):
            self.dec[k].append(v[order])
        self.dec["game"].append(np.full(nd, gi, np.uint32))
        self.n_dec += nd
        gd = self.g
        gd["db_id"].append(db_id); gd["log_id"].append(log_id.encode())
        gd["names"].append([n.encode("utf-8") for n in start["names"]])
        gd["kyoku_first"].append(start["kyoku_first"]); gd["aka_flag"].append(start["aka_flag"])
        gd["final_scores"].append(final_scores); gd["rank_by_player"].append(rank_by_player)
        gd["dan"].append(dan); gd["rate"].append(rate)
        gd["go_type"].append(go_type); gd["lobby"].append(lobby); gd["is_val"].append(is_val(log_id))
        self.ev_off.append(self.n_ev); self.ky_off.append(len(self.ky["game"]))
        self.oc_off.append(len(self.oc["game"])); self.dec_off.append(self.n_dec)

    def arrays(self) -> dict:
        u8, u32, i32 = np.uint8, np.uint32, np.int32
        if self.n_ev >= 2**32:
            raise OverflowError("too many events in shard for u32 rows")
        # Consumes the builder (chunks are freed as they are concatenated to cap peak RAM).
        ev = np.concatenate(self.ev_chunks) if self.ev_chunks else np.zeros((0, 9), u8)
        self.ev_chunks = []
        out = {
            "ev_type": ev[:, 0].copy(),
            "ev_actor": ev[:, 1].copy(),
            "ev_target": ev[:, 2].copy(),
            "ev_pai": ev[:, 3].copy(),
            "ev_consumed": ev[:, 5:9].copy(),
            "ev_flags": ev[:, 4].copy(),
            "ky_game": np.asarray(self.ky["game"], u32),
            "ky_event_row": np.asarray(self.ky["event_row"], u32),
            "ky_bakaze": np.asarray(self.ky["bakaze"], u8),
            "ky_kyoku": np.asarray(self.ky["kyoku"], u8),
            "ky_honba": np.asarray(self.ky["honba"], u8),
            "ky_kyotaku": np.asarray(self.ky["kyotaku"], u8),
            "ky_oya": np.asarray(self.ky["oya"], u8),
            "ky_dora_marker": np.asarray(self.ky["dora_marker"], u8),
            "ky_scores": np.asarray(self.ky["scores"], i32).reshape(-1, 4),
            "ky_tehais": np.frombuffer(b"".join(self.ky["tehais"]), u8).reshape(-1, 4, 13),
            "oc_game": np.asarray(self.oc["game"], u32),
            "oc_event_row": np.asarray(self.oc["event_row"], u32),
            "oc_kind": np.asarray(self.oc["kind"], u8),
            "oc_actor": np.asarray(self.oc["actor"], u8),
            "oc_target": np.asarray(self.oc["target"], u8),
            "oc_deltas": np.asarray(self.oc["deltas"], i32).reshape(-1, 4),
            "oc_ura_markers": np.asarray(self.oc["ura"], u8).reshape(-1, 5),
            "g_db_id": np.asarray(self.g["db_id"], np.int64),
            "g_log_id": np.asarray(self.g["log_id"], dtype="S31"),
            "g_names": np.asarray(self.g["names"], dtype=bytes).reshape(-1, 4),
            "g_kyoku_first": np.asarray(self.g["kyoku_first"], u8),
            "g_aka_flag": np.asarray(self.g["aka_flag"], np.bool_),
            "g_ev_off": np.asarray(self.ev_off, np.int64),
            "g_ky_off": np.asarray(self.ky_off, np.int64),
            "g_oc_off": np.asarray(self.oc_off, np.int64),
            "g_dec_off": np.asarray(self.dec_off, np.int64),
            "g_final_scores": np.asarray(self.g["final_scores"], i32).reshape(-1, 4),
            "g_rank_by_player": np.asarray(self.g["rank_by_player"], u8).reshape(-1, 4),
            "g_dan": np.asarray(self.g["dan"], u8).reshape(-1, 4),
            "g_rate": np.asarray(self.g["rate"], np.float32).reshape(-1, 4),
            "g_go_type": np.asarray(self.g["go_type"], i32),
            "g_lobby": np.asarray(self.g["lobby"], i32),
            "g_is_val": np.asarray(self.g["is_val"], np.bool_),
        }
        dec_dtypes = {"game": u32, "player": u8, "event_row": u32, "action": u8,
                      "mask": np.uint64, "kan_select": np.bool_, "kyoku": u8, "at_turn": u8}
        del ev
        for k, dt in dec_dtypes.items():
            chunks = self.dec[k]
            self.dec[k] = []
            out[f"dec_{k}"] = np.concatenate(chunks).astype(dt, copy=False) if chunks else np.zeros(0, dt)
            del chunks
        return out


# ----------------------------------------------------------------------------
# Decoder (shard -> mjai events)
# ----------------------------------------------------------------------------
def decode_game(sh, g: int) -> list:
    """Reconstruct the exact mjai event list (as produced by mjlog2json) of game g.

    `sh` is any mapping with the shard arrays (dict, NpzFile, or Shard.arrays).
    """
    e0, e1 = int(sh["g_ev_off"][g]), int(sh["g_ev_off"][g + 1])
    k0, o0 = int(sh["g_ky_off"][g]), int(sh["g_oc_off"][g])
    et = sh["ev_type"][e0:e1].tolist(); ea = sh["ev_actor"][e0:e1].tolist()
    eg = sh["ev_target"][e0:e1].tolist(); ep = sh["ev_pai"][e0:e1].tolist()
    ec = sh["ev_consumed"][e0:e1].tolist(); ef = sh["ev_flags"][e0:e1].tolist()
    ky_scores, ky_tehais = sh["ky_scores"], sh["ky_tehais"]
    oc_deltas, oc_ura = sh["oc_deltas"], sh["oc_ura_markers"]
    ki, oi = k0, o0
    out = []
    for t, a, tg, p, c, f in zip(et, ea, eg, ep, ec, ef):
        name = EV_TYPES[t]
        if t == T_START_GAME:
            e = {"type": name,
                 "names": [n.decode("utf-8") for n in sh["g_names"][g]],
                 "kyoku_first": int(sh["g_kyoku_first"][g]),
                 "aka_flag": bool(sh["g_aka_flag"][g])}
        elif t == T_START_KYOKU:
            e = {"type": name,
                 "bakaze": BAKAZE[sh["ky_bakaze"][ki]],
                 "dora_marker": TILES[sh["ky_dora_marker"][ki]],
                 "kyoku": int(sh["ky_kyoku"][ki]), "honba": int(sh["ky_honba"][ki]),
                 "kyotaku": int(sh["ky_kyotaku"][ki]), "oya": int(sh["ky_oya"][ki]),
                 "scores": ky_scores[ki].tolist(),
                 "tehais": [[TILES[x] for x in h] for h in ky_tehais[ki].tolist()]}
            ki += 1
        elif t in (T_TSUMO,):
            e = {"type": name, "actor": a, "pai": TILES[p]}
        elif t == T_DAHAI:
            e = {"type": name, "actor": a, "pai": TILES[p], "tsumogiri": bool(f & 1)}
        elif t in (T_CHI, T_PON, T_DAIMINKAN):
            e = {"type": name, "actor": a, "target": tg, "pai": TILES[p],
                 "consumed": [TILES[x] for x in c if x != NONE]}
        elif t == T_KAKAN:
            e = {"type": name, "actor": a, "pai": TILES[p],
                 "consumed": [TILES[x] for x in c if x != NONE]}
        elif t == T_ANKAN:
            e = {"type": name, "actor": a, "consumed": [TILES[x] for x in c if x != NONE]}
        elif t == T_DORA:
            e = {"type": name, "dora_marker": TILES[p]}
        elif t in (T_REACH, T_REACH_ACC):
            e = {"type": name, "actor": a}
        elif t == T_HORA:
            e = {"type": name, "actor": a, "target": tg, "deltas": oc_deltas[oi].tolist(),
                 "ura_markers": [TILES[x] for x in oc_ura[oi].tolist() if x != NONE]}
            oi += 1
        elif t == T_RYUKYOKU:
            e = {"type": name, "deltas": oc_deltas[oi].tolist()}
            oi += 1
        else:  # end_kyoku / end_game
            e = {"type": name}
        out.append(e)
    return out


# ----------------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------------
_LOADER = None


class _LazyNpz:
    """dict-like view of an NpzFile that decompresses each array once, on first use."""

    def __init__(self, z):
        self.z, self.c = z, {}

    def __getitem__(self, k):
        if k not in self.c:
            self.c[k] = self.z[k]
        return self.c[k]


def _init_worker():
    global _LOADER
    os.environ.setdefault("RAYON_NUM_THREADS", "1")  # avoid oversubscription across processes
    import riichi  # noqa: F401  (import after env var)
    _LOADER = riichi.dataset.GameplayLoader(4, oracle=False, skip_obs=True)


def _shard_path(out: Path, first_id: int) -> Path:
    return out / f"{SHARD_PREFIX}{first_id:08d}.npz"


def process_shard(task):
    db, out, id_lo, id_hi, verify_n = task
    import mjlog2json
    if _LOADER is None:
        _init_worker()
    out = Path(out)
    path = _shard_path(out, id_lo)
    if path.exists() and path.with_suffix(".json").exists():
        return json.loads(path.with_suffix(".json").read_text())
    t0 = time.perf_counter()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    sb = ShardBuilder()
    fails = Counter()
    failed = []
    verify_src = []
    n_rows = 0
    for db_id, log_id, blob in con.execute(
            "SELECT id, log_id, log_content FROM logs WHERE id >= ? AND id < ? ORDER BY id",
            (id_lo, id_hi)):
        n_rows += 1
        stage = "gunzip"
        try:
            xml = gzip.decompress(blob).decode("utf-8")
            stage = "mjlog2json"
            mjai = mjlog2json.convert_xml_to_mjai(xml)
            stage = "json"
            events = json.loads(mjai)
            stage = "libriichi"
            gps = _LOADER.load_json_log(mjai)
            stage = "encode"
            sb.add_game(db_id, log_id, xml, events, gps)
            if len(verify_src) < verify_n:
                verify_src.append((sb.n_games - 1, events))
        except Exception as ex:  # noqa: BLE001
            reason = f"{stage}: {str(ex).splitlines()[0][:100] if str(ex) else type(ex).__name__}"
            fails[reason] += 1
            failed.append((db_id, log_id, reason))
    con.close()
    n_games, n_dec = sb.n_games, sb.n_dec
    arrs = sb.arrays()
    del sb
    n_events = int(len(arrs["ev_type"]))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    del arrs
    # verify round trip from the written file (only the arrays decode_game touches are loaded)
    n_verified = 0
    if verify_src:
        z = np.load(tmp)
        sh = _LazyNpz(z)
        for gi, events in verify_src:
            dec = decode_game(sh, gi)
            if dec != events:
                for i, (a, b) in enumerate(zip(dec, events)):
                    if a != b:
                        raise AssertionError(f"round trip mismatch shard {path.name} game {gi} "
                                             f"event {i}: {a} != {b}")
                raise AssertionError(f"round trip length mismatch {len(dec)} != {len(events)}")
            n_verified += 1
        del sh
        z.close()
    os.replace(tmp, path)
    stats = {
        "shard": path.name, "id_lo": id_lo, "id_hi": id_hi, "rows": n_rows,
        "games": n_games, "events": n_events, "decisions": n_dec,
        "fail_counts": dict(fails), "failed": failed, "verified": n_verified,
        "bytes": path.stat().st_size, "seconds": time.perf_counter() - t0,
    }
    path.with_suffix(".json").write_text(json.dumps(stats))
    return stats


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(Path(__file__).resolve().parents[1] / "db" / "all_games_clean.db"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="max db ids to process (0 = all)")
    ap.add_argument("--start-id", type=int, default=1, help="first db id")
    ap.add_argument("--games-per-shard", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--verify-per-shard", type=int, default=50,
                    help="games per shard whose decoded events are checked against mjlog2json")
    args = ap.parse_args(argv)

    db = str(Path(args.db).resolve())
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    max_id = con.execute("SELECT MAX(id) FROM logs").fetchone()[0]
    con.close()
    end = max_id + 1 if not args.limit else min(max_id + 1, args.start_id + args.limit)
    gps = args.games_per_shard
    tasks = [(db, str(out), lo, min(lo + gps, end), args.verify_per_shard)
             for lo in range(args.start_id, end, gps)]
    print(f"{len(tasks)} shards, ids [{args.start_id}, {end}), {args.workers} workers -> {out}",
          flush=True)

    t0 = time.perf_counter()
    results = []
    if args.workers <= 1:
        _init_worker()
        it = map(process_shard, tasks)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.workers, initializer=_init_worker,
                                            maxtasksperchild=50)
        it = pool.imap_unordered(process_shard, tasks)
    try:
        for st in it:
            results.append(st)
            done_games = sum(r["games"] for r in results)
            el = time.perf_counter() - t0
            print(f"[{len(results)}/{len(tasks)}] {st['shard']}: {st['games']} games, "
                  f"{sum(st['fail_counts'].values())} failed, {st['bytes'] / 1e6:.1f} MB, "
                  f"{st['seconds']:.0f}s | total {done_games} games, {el:.0f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    el = time.perf_counter() - t0
    fails = Counter()
    for r in results:
        fails.update(r["fail_counts"])
    games = sum(r["games"] for r in results)
    rows = sum(r["rows"] for r in results)
    nbytes = sum(r["bytes"] for r in results)
    manifest = {
        "db": db, "start_id": args.start_id, "end_id": end, "rows": rows, "games": games,
        "events": sum(r["events"] for r in results),
        "decisions": sum(r["decisions"] for r in results),
        "fail_counts": dict(fails.most_common()), "bytes": nbytes,
        "verified": sum(r["verified"] for r in results),
        "wall_seconds_this_run": el,
        "shards": sorted(r["shard"] for r in results),
        "tiles": TILES, "event_types": EV_TYPES, "actions": ACTION_NAMES,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items()
                      if k not in ("shards", "tiles", "event_types", "actions")},
                     indent=1, ensure_ascii=False))
    if games:
        print(f"{games / el:.0f} games/s, {nbytes / games:.0f} bytes/game")


if __name__ == "__main__":
    main()
