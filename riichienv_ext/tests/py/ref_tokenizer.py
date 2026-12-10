# SPDX-License-Identifier: Apache-2.0
"""Slow pure-Python reference of the tokenizer (docs/plans/tokenizer_plan.md v4), used ONLY for equality tests.

Deliberately structured differently from the Rust streaming implementation: it works round by round with full
look-ahead (a pre-pass records the private state after every event; tokens are then generated per event, merging
opponent draw+discard by peeking at the next rows, and our action tokens are built from the decision rows by
searching forward for the matching own event row), instead of a streaming state machine with buffering/patching.

`ref_tokenize(game, seat=None, omniscient=False, aux=False, rule_flags=0)` -> dict of numpy arrays with the same
keys / dtypes as `riichienv_ext.tokenize_game` (without truncation / augmentation).
"""
from __future__ import annotations

import numpy as np

(START_GAME, START_KYOKU, TSUMO, DAHAI, CHI, PON, DAIMINKAN, KAKAN, ANKAN, DORA, REACH, REACH_ACC, HORA, RYUKYOKU,
 END_KYOKU, END_GAME) = range(16)
CALLS = (CHI, PON, DAIMINKAN, KAKAN, ANKAN)
KANS = (DAIMINKAN, KAKAN, ANKAN)

(K_GAME_START, K_ROUND_START, K_DORA, K_ROUND_END, K_REVEAL, K_URA, K_GAME_END, K_SELF_DRAW, K_OPP_TURN, K_OPP_DRAW,
 K_OPP_CALL, K_RIICHI_ACC, K_ACT_DISCARD, K_ACT_RIICHI, K_ACT_CHI, K_ACT_PON, K_ACT_KAN, K_ACT_KAN_SELECT,
 K_ACT_AGARI, K_ACT_RYUKYOKU, K_ACT_PASS, K_SEAT) = range(22)

F_TSUMOGIRI, F_RIICHI, F_RINSHAN, F_LAST, F_CHANKAN, F_TRUNC, F_AFTER_CALL, F_OMNI = 1, 2, 4, 8, 16, 32, 64, 128
F_WINNER = 1 << 12
F_UPDATE = 1 << 13
CAT_N = 10
GREEN = (19, 20, 21, 23, 25, 32)  # 2s 3s 4s 6s 8s, green dragon
O_TSUMO, O_RON, O_EXH, O_NAGASHI, O_KYUUSHU, O_SUUFON, O_SUUCHA, O_SUUKAIKAN, O_SANCHAHOU = range(9)
NUM_F = 28
NONE = 255


def ty_of(t):
    return {34: 4, 35: 13, 36: 22}.get(t, t)


def sort_key(t):
    return ty_of(t) * 2 if t >= 34 else t * 2 + 1


def sorted4(tiles):
    v = sorted((t for t in tiles if t != NONE), key=sort_key)
    return v + [NONE] * (4 - len(v))


def add_tile(h, t):
    if t == NONE:
        return
    h[ty_of(t)] += 1
    if t >= 34:
        h[t] += 1


def remove_tile(h, t):
    ty = ty_of(t)
    if t >= 34:
        assert h[t] > 0
        h[t] -= 1
        h[ty] -= 1
    else:
        red = {4: 34, 13: 35, 22: 36}.get(t)
        assert h[ty] - (h[red] if red else 0) > 0, (t, h)
        h[ty] -= 1


def dora_of(ind):
    t = ty_of(ind)
    if t < 27:
        return t // 9 * 9 + (t % 9 + 1) % 9
    if t < 31:
        return 27 + (t - 27 + 1) % 4
    return 31 + (t - 31 + 1) % 3


# ------------------------------------------------------------------------------------------ shanten (reference)
def shanten_ref(counts, n_melds=0):
    """Independent re-implementation: recursive block decomposition with memoisation on the count tuple."""
    c = list(counts[:34])
    best = [8]

    def regular():
        res = [99]

        def rec(i, sets, taatsu, pair, cc):
            while i < 34 and cc[i] == 0:
                i += 1
            if i >= 34:
                s = sets + n_melds
                t = min(taatsu, 4 - s)
                res[0] = min(res[0], 8 - 2 * s - t - pair)
                return
            suit = i < 27
            if cc[i] >= 3:
                cc[i] -= 3
                rec(i, sets + 1, taatsu, pair, cc)
                cc[i] += 3
            if suit and i % 9 < 7 and cc[i + 1] and cc[i + 2]:
                cc[i] -= 1; cc[i + 1] -= 1; cc[i + 2] -= 1
                rec(i, sets + 1, taatsu, pair, cc)
                cc[i] += 1; cc[i + 1] += 1; cc[i + 2] += 1
            if cc[i] >= 2 and not pair:
                cc[i] -= 2
                rec(i, sets, taatsu, 1, cc)
                cc[i] += 2
            if cc[i] >= 2:
                cc[i] -= 2
                rec(i, sets, taatsu + 1, pair, cc)
                cc[i] += 2
            if suit and i % 9 < 8 and cc[i + 1]:
                cc[i] -= 1; cc[i + 1] -= 1
                rec(i, sets, taatsu + 1, pair, cc)
                cc[i] += 1; cc[i + 1] += 1
            if suit and i % 9 < 7 and cc[i + 2]:
                cc[i] -= 1; cc[i + 2] -= 1
                rec(i, sets, taatsu + 1, pair, cc)
                cc[i] += 1; cc[i + 2] += 1
            cc[i] -= 1  # isolated tile
            rec(i, sets, taatsu, pair, cc)
            cc[i] += 1

        rec(0, 0, 0, 0, c)
        return res[0]

    best[0] = regular()
    if n_melds == 0:
        pairs = sum(1 for x in c if x >= 2)
        kinds = sum(1 for x in c if x >= 1)
        best[0] = min(best[0], 6 - pairs + max(0, 7 - kinds))
        orph = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        k = sum(1 for i in orph if c[i] >= 1)
        p = any(c[i] >= 2 for i in orph)
        best[0] = min(best[0], 13 - k - (1 if p else 0))
    return best[0]


def waits_ref(counts, n_melds=0):
    c = list(counts[:34])
    if shanten_ref(c, n_melds) != 0:
        return 0
    m = 0
    for t in range(34):
        if c[t] >= 4:
            continue
        c[t] += 1
        if shanten_ref(c, n_melds) == -1:
            m |= 1 << t
        c[t] -= 1
    return m


# ------------------------------------------------------------------------------------------ ladder (reference)
LADDER_BASE = [30 * 2 ** (han + 2) for han in (1, 2, 3, 4)] + [2000, 3000, 4000, 6000, 8000]


def up100(x):
    return -(-x // 100) * 100


def win_payments(base, winner, dealer, honba, kyotaku, case, loser):
    """{seat: score change} of a win. case: 'ron' (loser pays) or 'tsumo'."""
    ch = {s: 0 for s in range(4)}
    if case == "ron":
        pay = up100(base * (6 if winner == dealer else 4)) + 300 * honba
        ch[loser] -= pay
        ch[winner] += pay
    else:
        for s in range(4):
            if s == winner:
                continue
            m = 2 if (winner == dealer or s == dealer) else 1
            pay = up100(base * m) + 100 * honba
            ch[s] -= pay
            ch[winner] += pay
    ch[winner] += 1000 * kyotaku
    return ch


def ladder_ref(scores, dealer, first_dealer, honba, kyotaku, winner, victim, case):
    """case 0 = ron off the victim, 1 = ron off another player, 2 = tsumo. Returns 0..10."""
    def ahead(sc, a, b):
        return (sc[a], -((a - first_dealer) % 4)) > (sc[b], -((b - first_dealer) % 4))

    if ahead(scores, winner, victim):
        return 0
    loser = victim if case == 0 else next(s for s in range(4) if s not in (winner, victim))
    for cls, base in enumerate(LADDER_BASE, start=1):
        ch = win_payments(base, winner, dealer, honba, kyotaku, "tsumo" if case == 2 else "ron", loser)
        if ahead([scores[s] + ch[s] for s in range(4)], winner, victim):
            return cls
    return 10


def f16(x):
    return np.float32(x).astype(np.float16)


class Ref:
    def __init__(self, game, seat, omni, aux, rule_flags=0, fmt="game", tonpuusen=False):
        e = game["events"]
        self.n = len(e["type"])
        self.E = [(int(e["type"][i]), int(e["actor"][i]), int(e["target"][i]), int(e["pai"][i]), int(e["flags"][i]),
                   [int(x) for x in e["consumed"][i] if x != NONE]) for i in range(self.n)]
        ky, oc = game["kyoku"], game["outcome"]
        self.ky = {int(r): k for k, r in enumerate(ky["event_row"])}
        self.kyd = ky
        self.oc = {int(r): k for k, r in enumerate(oc["event_row"])}
        self.ocd = oc
        d = game.get("decisions")
        self.decs = {}
        self.has_decs = d is not None and len(d["action"]) > 0
        if d is not None:
            for k in range(len(d["action"])):
                self.decs.setdefault(int(d["event_row"][k]), []).append(
                    (int(d["player"][k]), int(d["action"][k]), int(d["mask"][k]), bool(d["kan_select"][k]), k))
        self.legal43 = {}
        for i, lst in self.decs.items():
            for (p, act, mask, ks, k_) in lst:
                if not ks and (mask >> 43) & 1 and self.E[i][0] != TSUMO:
                    self.legal43.setdefault(i, set()).add(p)
        self.seat, self.omni, self.aux = seat, omni, aux and not omni
        self.rule_flags = rule_flags
        self.round_fmt = fmt == "round"
        assert fmt in ("game", "round")
        assert not (self.round_fmt and omni), "no omniscient round format"
        self.tonpuusen = tonpuusen
        self.ryuuiisou = []
        self.round_start_idx = []
        self.toks = []
        self.dec_out = []
        self.round_starts = []
        self.scores = [0] * 4
        self.kyotaku = 0

    # --------------------------------------------------------------------------------------------
    def rel(self, s):
        if s == NONE or self.omni:
            return s
        return (s - self.seat) % 4

    def abs_of(self, i):
        return i if self.omni else (self.seat + i) % 4

    def ranks(self, sc):
        return [sum(1 for j in range(4) if sc[j] > sc[i] or (sc[j] == sc[i] and j < i)) for i in range(4)]

    # --------------------------------------------------------------------------------------------
    def run(self):
        E = self.E
        if not self.round_fmt:
            self.toks.append(self.mk(K_GAME_START, actor=NONE if self.omni else self.seat,
                                     flags=(F_OMNI if self.omni else 0) | (self.rule_flags & 0xE000), hand=None,
                                     rnd=0, turn=0))
        i = 1
        while i < self.n:
            ty = E[i][0]
            if ty == START_KYOKU:
                j = i
                while E[j][0] != END_KYOKU:
                    j += 1
                self.do_round(i, j)
                i = j + 1
            elif ty == END_GAME:
                if not self.round_fmt:
                    self.do_end_game()
                i += 1
            else:
                raise AssertionError(f"unexpected event {ty} at {i}")
        return self.arrays()

    def mk(self, kind, actor=NONE, target=NONE, tile=NONE, tile2=NONE, sub=NONE, meld=None, flags=0, hand=None,
           reveal=None, numeric=None, rnd=None, turn=None, hands4=None, cat=None):
        return dict(kind=kind, actor=actor, target=target, tile=tile, tile2=tile2, sub=sub,
                    meld=list(meld) if meld is not None else [NONE] * 4, flags=flags,
                    hand=hand, reveal=reveal, numeric=numeric, round_idx=rnd, turn=turn, hands4=hands4,
                    cat=list(cat) if cat is not None else [NONE] * CAT_N)

    # --------------------------------------------------------------------------------------------
    def do_round(self, r0, r1):
        E = self.E
        kr = self.kyd
        k = self.ky[r0]
        bakaze, kyoku, honba, kyotaku, oya = (int(kr[x][k]) for x in ("bakaze", "kyoku", "honba", "kyotaku", "oya"))
        self.rnd = min(bakaze * 4 + kyoku - 1, 15)
        self.honba, self.bakaze, self.kyoku = honba, bakaze, kyoku
        self.oya = oya
        scores = [int(x) for x in kr["scores"][k]]
        # ---------------- pre-pass: private state after every event (index i - r0)
        hands = [[0] * 37 for _ in range(4)]
        melds = [[] for _ in range(4)]
        for s in range(4):
            for t in kr["tehais"][k][s]:
                add_tile(hands[s], int(t))
        dora = [int(kr["dora_marker"][k])]
        draws = 0
        own_draws = [0] * 4
        H, M, D, DR, OD, DORA_N = {}, {}, {}, {}, {}, {}
        snap = lambda: ([h[:] for h in hands], [[(m[0], list(m[1])) for m in ms] for ms in melds])
        H[r0], M[r0] = snap()
        DR[r0] = 0
        OD[r0] = [0] * 4
        D[r0] = list(dora)
        for i in range(r0 + 1, r1 + 1):
            ty, a, tg, pai, fl, cons = E[i]
            if ty == TSUMO:
                draws += 1
                own_draws[a] += 1
                add_tile(hands[a], pai)
            elif ty == DAHAI:
                remove_tile(hands[a], pai)
            elif ty in (CHI, PON, DAIMINKAN):
                for c in cons:
                    remove_tile(hands[a], c)
                kind = {CHI: 0, PON: 1, DAIMINKAN: 2}[ty]
                melds[a].append((kind, sorted4(cons + [pai])))
            elif ty == KAKAN:
                remove_tile(hands[a], pai)
                idx = [j for j, m in enumerate(melds[a]) if m[0] == 1 and ty_of(m[1][0]) == ty_of(pai)]
                new = (3, sorted4(cons + [pai]))
                if idx:
                    melds[a][idx[0]] = new
                else:
                    melds[a].append(new)
            elif ty == ANKAN:
                for c in cons:
                    remove_tile(hands[a], c)
                melds[a].append((4, sorted4(cons)))
            elif ty == DORA:
                dora.append(pai)
            H[i], M[i] = snap()
            DR[i] = draws
            OD[i] = list(own_draws)
            D[i] = list(dora)
        self.H, self.M, self.DR, self.OD, self.D = H, M, DR, OD, D
        self.r0, self.r1 = r0, r1
        self.round_scores = scores
        self.scores = list(scores)
        self.kyotaku = kyotaku
        # ---------------- tokens
        self.round_starts.append(len(self.toks))
        self.ryuuiisou.append(False)
        self.first_dealer = (oya - (kyoku - 1)) % 4
        if self.round_fmt:
            self.round_header(r0, int(kr["dora_marker"][k]))
        else:
            self.emit(K_ROUND_START, r0, actor=self.rel(oya), tile=int(kr["dora_marker"][k]),
                      target=NONE if self.omni else (self.seat - oya) % 4, num="start", honba=honba, kyotaku=kyotaku)
        self.outcomes = []
        self.reveals = []
        dec_start = len(self.dec_out)
        self.declared = set()
        n_acc = 0
        kans_before = [0] * 4
        for i in range(r0 + 1, r1 + 1):
            ty, a, tg, pai, fl, cons = E[i]
            if ty == TSUMO:
                self.ev_tsumo(i)
            elif ty == DAHAI:
                self.ev_dahai(i)
            elif ty == REACH:
                self.declared.add(a)
                if not self.omni and a == self.seat and not self.has_decs:
                    self.emit(K_ACT_RIICHI, i)
            elif ty == REACH_ACC:
                n_acc += 1
                self.scores[a] -= 1000
                self.kyotaku += 1
                if self.round_fmt:
                    # our call of this riichi discard follows as the next event row, but its ACT_CHI / ACT_PON token
                    # (decision-driven streams) is already in the sequence: the hand is the one after the call
                    nxt = E[i + 1] if i + 1 <= r1 else None
                    called = (self.has_decs and nxt is not None and nxt[0] in CALLS and nxt[1] == self.seat
                              and not self.omni)
                    self.emit(K_RIICHI_ACC, i, hand_at=i + 1 if called else None, actor=self.rel(a),
                              cat=[min(self.kyotaku, 8)] + [NONE] * (CAT_N - 1))
                    self.seat_tokens(i, update=True)
                else:
                    self.emit(K_RIICHI_ACC, i, actor=self.rel(a), num="riichi_acc")
            elif ty in CALLS:
                self.ev_call(i)
            elif ty == DORA:
                self.emit(K_DORA, i, tile=pai)
            elif ty == HORA:
                self.ev_hora(i)
            elif ty == RYUKYOKU:
                self.ev_ryukyoku(i)
            elif ty == END_KYOKU:
                pass
            # decisions keyed at this event
            for (p, act, mask, ks, k_) in self.decs.get(i, []):
                if not self.omni and p == self.seat:
                    self.ev_decision(i, p, act, mask, ks, k_)
        # end_kyoku: reveals
        for rv in self.reveals:
            seat_, hand_, winner, ura = rv
            self.emit(K_REVEAL, r1, actor=self.rel(seat_), reveal=hand_, flags=F_WINNER if winner else 0,
                      num="none")
            if winner and ura[0] != NONE:
                self.emit(K_URA, r1, tile=ura[0], meld=list(ura[1:5]), num="none")
        if not self.omni:
            cls = self.outcome_class()
            for d in self.dec_out[dec_start:]:
                d["outcome"] = cls
        self.last_round_kyotaku = self.kyotaku

    # --------------------------------------------------------------------------------------------
    def ranks_fd(self, sc):
        fd = self.first_dealer
        return [sum(1 for j in range(4) if (sc[j], -((j - fd) % 4)) > (sc[i], -((i - fd) % 4))) for i in range(4)]

    def round_header(self, i, dora_marker):
        """round format: ROUND_START, SEAT x4, DORA"""
        rnd = self.rnd
        last_wind = 0 if self.tonpuusen else 1
        if self.bakaze < last_wind or (self.bakaze == last_wind and self.kyoku < 4):
            cond = 0
        elif self.bakaze == last_wind:
            cond = 1
        elif self.bakaze == last_wind + 1 and self.kyoku < 4:
            cond = 2
        else:
            cond = 3
        rk = self.ranks_fd(self.scores)
        leading = int(cond == 1 and rk[self.oya] == 0)
        cat = [min(self.honba, 8), min(self.kyotaku, 8), cond, leading, int(self.tonpuusen), 1] + [NONE] * 4
        self.emit(K_ROUND_START, i, num="none", nohand=True, cat=cat)
        self.seat_tokens(i, update=False)
        self.emit(K_DORA, i, tile=dora_marker)

    def seat_tokens(self, i, update):
        sc, me = self.scores, self.seat
        rk = self.ranks_fd(sc)
        for q in range(4):
            o = (me + q) % 4
            cat = [(o - self.oya) % 4, int(o == self.oya), int(o == self.first_dealer), rk[o]] + [NONE] * 6
            if q:
                for c in range(3):
                    cat[4 + c] = ladder_ref(sc, self.oya, self.first_dealer, self.honba, self.kyotaku, me, o, c)
                    cat[7 + c] = ladder_ref(sc, self.oya, self.first_dealer, self.honba, self.kyotaku, o, me, c)
            n = np.zeros(NUM_F, np.float32)
            n[25] = np.float32(sc[o]) / np.float32(1e5)
            n[26] = np.float32(sc[o] - sc[me]) / np.float32(1e5)
            self.emit(K_SEAT, i, actor=q, flags=F_UPDATE if update else 0, num="given", numeric_given=n,
                      nohand=True, cat=cat)

    def state_num(self, i, kind, honba=None, kyotaku=None, deltas=None):
        n = np.zeros(NUM_F, np.float32)
        f = np.float32
        sc = self.scores
        if kind in ("start", "riichi_acc", "round_end", "game_end"):
            for j in range(4):
                n[j] = f(sc[self.abs_of(j)]) / f(1e5)
            rk = self.ranks(sc)
            for j in range(4):
                n[21 + j] = f(rk[self.abs_of(j)]) / f(3.0)
            if not self.omni:
                s = self.seat
                for j in range(1, 4):
                    n[4 + j - 1] = f(sc[s] - sc[self.abs_of(j)]) / f(1e5)
                n[7 + rk[s]] = 1.0
        if kind in ("start", "round_end"):
            n[11] = f(self.honba) / f(10.0)
        if kind in ("start", "riichi_acc", "round_end"):
            n[12] = f(self.kyotaku) / f(10.0)
        if kind == "round_end":
            for j in range(4):
                n[15 + j] = f(deltas[self.abs_of(j)]) / f(1e5)
        if kind in ("start", "riichi_acc", "inround"):
            n[13] = f(70 - self.DR[i]) / f(70.0)
            n[14] = f(self.turn(i)) / f(18.0)
            if not self.omni:
                d, a = self.dora_counts(i, self.seat)
                n[19] = d
                n[20] = a
        return n

    def turn(self, i):
        if self.omni:
            return min(self.DR[i] // 4, 25)
        return min(self.OD[i][self.seat], 25)

    def dora_counts(self, i, s):
        h = self.H[i][s]
        d = 0
        for ind in self.D[i]:
            t = dora_of(ind)
            d += h[t]
            for m in self.M[i][s]:
                d += sum(1 for x in m[1] if x != NONE and ty_of(x) == t)
        a = h[34] + h[35] + h[36] + sum(1 for m in self.M[i][s] for x in m[1] if x != NONE and x >= 34)
        return d, a

    def emit(self, kind, i, num="inround", hand_at=None, **kw):
        honba = kw.pop("honba", None)
        kyotaku = kw.pop("kyotaku", None)
        deltas = kw.pop("deltas", None)
        nohand = kw.pop("nohand", False)
        given = kw.pop("numeric_given", None)
        if num == "none":
            numeric = np.zeros(NUM_F, np.float32)
        elif num == "given":
            numeric = given
        else:
            numeric = self.state_num(i, num if num != "start" else "start", honba, kyotaku, deltas)
        hi = i if hand_at is None else hand_at
        hands4 = None
        hand = None
        if self.omni:
            hands4 = [h[:] for h in self.H[hi]]
        elif not nohand:
            hand = self.H[hi][self.seat][:]
        t = self.mk(kind, hand=hand, hands4=hands4, numeric=numeric, rnd=self.rnd, turn=self.turn(i) if kind != K_GAME_END else 0, **kw)
        self.toks.append(t)
        return t

    # --------------------------------------------------------------------------------------------
    def merges(self, i):
        """tsumo at i is merged with the following discard of the same actor"""
        E = self.E
        a = E[i][1]
        if i + 1 <= self.r1 and E[i + 1][0] == DAHAI and E[i + 1][1] == a:
            return True
        if i + 2 <= self.r1 and E[i + 1][0] == REACH and E[i + 1][1] == a and E[i + 2][0] == DAHAI and E[i + 2][1] == a:
            return True
        return False

    def prev_kan(self, i):
        """is the tsumo at i a rinshan draw (previous non-dora event is a kan of the same actor)"""
        j = i - 1
        while j > self.r0 and self.E[j][0] == DORA:
            j -= 1
        return self.E[j][0] in KANS and self.E[j][1] == self.E[i][1]

    def ev_tsumo(self, i):
        ty, a, tg, pai, fl, cons = self.E[i]
        fl_ = (F_RINSHAN if self.prev_kan(i) else 0) | (F_LAST if self.DR[i] == 70 else 0)
        if not self.omni and a == self.seat:
            self.emit(K_SELF_DRAW, i, tile=pai, flags=fl_)
        elif not self.merges(i):
            self.emit(K_OPP_DRAW, i, actor=self.rel(a), tile=pai if self.omni else NONE, flags=fl_)

    def ev_dahai(self, i):
        ty, a, tg, pai, fl, cons = self.E[i]
        E = self.E
        j = i - 1
        riichi = E[j][0] == REACH and E[j][1] == a
        if riichi:
            j -= 1
        if not self.omni and a == self.seat:
            if not self.has_decs:
                self.emit(K_ACT_DISCARD, i, tile=pai,
                          flags=(F_TSUMOGIRI if fl & 1 else 0) | (F_RIICHI if riichi else 0) | (F_LAST if self.DR[i] == 70 else 0))
            return
        merged = E[j][0] == TSUMO and E[j][1] == a and self.merges(j)
        f = (F_TSUMOGIRI if fl & 1 else 0) | (F_RIICHI if riichi else 0)
        tile2 = NONE
        if merged:
            tile2 = E[j][3] if self.omni else NONE
            if self.prev_kan(j):
                f |= F_RINSHAN
        elif E[i - 1][0] in (CHI, PON) and E[i - 1][1] == a:
            f |= F_AFTER_CALL
        if self.DR[i] == 70:
            f |= F_LAST
        self.emit(K_OPP_TURN, i, actor=self.rel(a), tile=pai, tile2=tile2, flags=f)

    def ev_call(self, i):
        ty, a, tg, pai, fl, cons = self.E[i]
        if not self.omni and a == self.seat:
            if not self.has_decs:
                if ty in (CHI, PON):
                    self.emit(K_ACT_CHI if ty == CHI else K_ACT_PON, i, tile=pai, meld=sorted4(cons),
                              sub=self.chi_type(pai, cons) if ty == CHI else NONE)
                else:
                    self.emit(K_ACT_KAN, i)
                    self.emit(K_ACT_KAN_SELECT, i, tile=ty_of(pai) if ty != ANKAN else ty_of(cons[0]),
                              meld=sorted4(cons), sub=self.call_sub(ty))
            return
        self.emit(K_OPP_CALL, i, actor=self.rel(a), target=self.rel(tg) if ty in (CHI, PON, DAIMINKAN) else NONE,
                  tile=ty_of(cons[0]) if ty == ANKAN else pai, sub=self.call_sub(ty), meld=sorted4(cons))

    @staticmethod
    def call_sub(ty):
        return {CHI: 0, PON: 1, DAIMINKAN: 2, KAKAN: 3, ANKAN: 4}[ty]

    @staticmethod
    def chi_type(pai, cons):
        lo = sum(1 for c in cons if ty_of(c) < ty_of(pai))
        return 0 if lo == 0 else (1 if lo == 1 else 2)

    # --------------------------------------------------------------------------------------------
    def ev_hora(self, i):
        ty, a, tg, pai, fl, cons = self.E[i]
        E = self.E
        tsumo = tg == a
        # chankan: this hora is part of a run of hora rows right after a kakan / ankan
        j = i
        while E[j][0] == HORA:
            j -= 1
        chankan = (not tsumo) and E[j][0] in (KAKAN, ANKAN)
        if not self.omni and a == self.seat and not self.has_decs:
            self.emit(K_ACT_AGARI, i, flags=F_CHANKAN if chankan else 0)
        oc = self.ocd
        k = self.oc[i]
        deltas = [int(x) for x in oc["deltas"][k]]
        ura = [int(x) for x in oc["ura_markers"][k]]
        hand = self.H[i][a][:]
        if not tsumo:
            w = E[j]
            wt = w[3] if w[0] == DAHAI else (w[3] if w[0] == KAKAN else ty_of(w[5][0]))
            add_tile(hand, wt)
        if all(hand[t] == 0 or t in GREEN for t in range(34)) and \
                all(x == NONE or ty_of(x) in GREEN for m in self.M[i][a] for x in m[1]):
            self.ryuuiisou[-1] = True
        for x in range(4):
            self.scores[x] += deltas[x]
        self.kyotaku = 0
        self.outcomes.append((O_TSUMO if tsumo else O_RON, a, tg, 0, 0))
        if self.round_fmt:
            return
        self.reveals.append((a, hand, True, ura))
        self.emit(K_ROUND_END, i, actor=self.rel(a), target=self.rel(tg), sub=O_TSUMO if tsumo else O_RON,
                  flags=F_CHANKAN if chankan else 0, num="round_end", deltas=deltas)

    def ev_ryukyoku(self, i):
        E = self.E
        oc = self.ocd
        k = self.oc[i]
        deltas = [int(x) for x in oc["deltas"][k]]
        r0 = self.r0
        ev_range = range(r0 + 1, i)
        core = i - 1
        while E[core][0] == REACH_ACC:
            core -= 1
        discards = [(e, E[e]) for e in ev_range if E[e][0] == DAHAI]
        n_acc = sum(1 for e in ev_range if E[e][0] == REACH_ACC)
        kans = [sum(1 for e in ev_range if E[e][0] in KANS and E[e][1] == s) for s in range(4)]
        any_call = any(E[e][0] in CALLS for e in ev_range)
        actor = NONE
        if E[core][0] == TSUMO:
            sub, actor = O_KYUUSHU, E[core][1]
        elif E[i - 1][0] == REACH_ACC and n_acc == 4:
            sub = O_SUUCHA
        elif E[core][0] == DAHAI:
            legal = self.legal43.get(core, set())
            riichi_decl = E[core - 1][0] == REACH and E[core - 1][1] == E[core][1]
            first4 = [d[1][3] for d in discards[:4]]
            all_tenpai = all(self.tenpai_now(i, s) for s in range(4))
            legal3_exh = self.DR[i] == 70 and (any(deltas) or all_tenpai)
            if riichi_decl and n_acc == 3:
                sub = O_SUUCHA
            elif len(discards) == 4 and not any_call and len(set(first4)) == 1 and 27 <= first4[0] <= 30:
                sub = O_SUUFON
            elif sum(kans) == 4 and sum(1 for x in kans if x) >= 2:
                sub = O_SUUKAIKAN
            elif len(legal) == 3 and not legal3_exh:
                sub = O_SANCHAHOU
            elif self.DR[i] == 70:
                sub = O_EXH
            else:
                raise AssertionError("unclassifiable ryukyoku")
        else:
            raise AssertionError("unclassifiable ryukyoku (prev)")
        nag = 0
        tenpai = 0
        if sub == O_EXH:
            for s in range(4):
                mine = [d[1][3] for d in discards if d[1][1] == s]
                called = any(E[e][0] in (CHI, PON, DAIMINKAN) and E[e][2] == s for e in ev_range)
                if mine and all(ty_of(t) >= 27 or ty_of(t) % 9 in (0, 8) for t in mine) and not called:
                    nag |= 1 << s
            if nag:
                sub = O_NAGASHI
            else:
                if any(deltas):
                    tenpai = sum(1 << s for s in range(4) if deltas[s] > 0)
                else:
                    ok = [self.tenpai_now(i, s) for s in range(4)]
                    tenpai = 15 if all(ok) else 0
        if sub == O_SANCHAHOU:
            # our own pass on a ron-capable window is rewritten into an agari (see ev_decision)
            self.sancha_events = getattr(self, "sancha_events", set()) | {core}
        for x in range(4):
            self.scores[x] += deltas[x]
        self.outcomes.append((sub, actor, NONE, tenpai, nag))
        if not self.omni and sub == O_KYUUSHU and actor == self.seat and not self.has_decs:
            self.emit(K_ACT_RYUKYOKU, i)
        fl = 0
        for s in range(4):
            if nag >> s & 1:
                fl |= 1 << (8 + self.rel(s))
        if self.round_fmt:
            return
        self.emit(K_ROUND_END, i, actor=self.rel(actor), sub=sub, flags=fl, num="round_end", deltas=deltas)
        if sub == O_KYUUSHU:
            self.reveals.append((actor, self.H[i][actor][:], False, [NONE] * 5))
        for q in range(4):
            s = self.abs_of(q)
            if tenpai >> s & 1:
                self.reveals.append((s, self.H[i][s][:], False, [NONE] * 5))

    def tenpai_now(self, i, s):
        h = self.H[i][s]
        n = sum(h[:34])
        return n % 3 == 1 and shanten_ref(h[:34], len(self.M[i][s])) == 0

    def outcome_class(self):
        s = self.seat
        for (sub, a, t, tp, ng) in self.outcomes:
            if sub == O_TSUMO and a == s:
                return 0
            if sub == O_RON and a == s:
                return 1
        for (sub, a, t, tp, ng) in self.outcomes:
            if sub == O_RON and t == s:
                return 2
        for (sub, a, t, tp, ng) in self.outcomes:
            if sub == O_TSUMO:
                return 3
            if sub == O_RON:
                return 4
            if sub == O_EXH:
                return 5 if tp >> s & 1 else 6
            if sub == O_NAGASHI:
                return 8 if ng >> s & 1 else 9
            return 7
        return 7

    # --------------------------------------------------------------------------------------------
    def next_own(self, i, types, seat):
        for j in range(i + 1, self.r1 + 1):
            e = self.E[j]
            if e[0] in types and e[1] == seat:
                return j
        raise AssertionError(f"no matching own event after {i}")

    def ev_decision(self, i, p, act, mask, ks, k_):
        E = self.E
        legal = bool(mask >> 43 & 1)
        # record the decision (position = last token so far)
        pos = len(self.toks) - 1
        last_wind = 0 if self.tonpuusen else 1
        all_last = self.bakaze > last_wind or (self.bakaze == last_wind and self.kyoku >= 4)
        forced = bin(mask).count("1") == 1
        discard = not ks and mask & ((1 << 37) - 1) and p not in self.declared
        response = E[i][0] == DAHAI and E[i][1] != p
        h = self.H[i]
        shanten = shanten_ref(h[p][:34], len(self.M[i][p])) if self.aux or discard else 0
        classes = (forced, all_last, not ks and response and mask & (31 << 38),
                   not ks and mask & (1 << 37), discard and self.declared - {p},
                   discard and shanten <= 1)
        bits = sum(1 << bit for bit, applies in enumerate(classes) if applies)
        w = 0 if forced else (2 if bits else 1)
        d = dict(pos=pos, target=act, mask=mask, kan_select=ks, weight=w, dec_class=bits,
                 opp_tenpai=[0] * 3, waits=[0] * 3, shanten=shanten, outcome=0, row=k_)
        if self.aux:
            for q in range(1, 4):
                o = (p + q) % 4
                if sum(h[o][:34]) % 3 == 1:
                    wm = waits_ref(h[o][:34], len(self.M[i][o]))
                    if wm:
                        d["opp_tenpai"][q - 1] = 1
                        d["waits"][q - 1] = wm
        self.dec_out.append(d)
        chankan = E[i][0] in (KAKAN, ANKAN)
        if ks:
            j = self.next_own(i, KANS, p)
            ty, a, tg, pai, fl, cons = E[j]
            self.emit(K_ACT_KAN_SELECT, i, hand_at=j, tile=ty_of(cons[0]) if ty == ANKAN else ty_of(pai),
                      meld=sorted4(cons), sub=self.call_sub(ty))
        elif act <= 36:
            j = self.next_own(i, (DAHAI,), p)
            riichi = E[j - 1][0] == REACH and E[j - 1][1] == p
            fl = (F_TSUMOGIRI if E[j][4] & 1 else 0) | (F_RIICHI if riichi else 0) | (F_LAST if self.DR[j] == 70 else 0)
            self.emit(K_ACT_DISCARD, i, hand_at=j, tile=act, flags=fl)
        elif act == 37:
            self.emit(K_ACT_RIICHI, i)
        elif 38 <= act <= 40:
            j = self.next_own(i, (CHI,), p)
            ty, a, tg, pai, fl, cons = E[j]
            self.emit(K_ACT_CHI, i, hand_at=j, tile=pai, meld=sorted4(cons), sub=self.chi_type(pai, cons))
        elif act == 41:
            j = self.next_own(i, (PON,), p)
            ty, a, tg, pai, fl, cons = E[j]
            self.emit(K_ACT_PON, i, hand_at=j, tile=pai, meld=sorted4(cons))
        elif act == 42:
            self.emit(K_ACT_KAN, i)
        elif act == 43:
            self.emit(K_ACT_AGARI, i, flags=F_CHANKAN if chankan else 0)
        elif act == 44:
            self.emit(K_ACT_RYUKYOKU, i)
        elif act == 45:
            t = self.emit(K_ACT_PASS, i, flags=F_CHANKAN if chankan else 0)
            if legal and E[i][0] == DAHAI:
                # the shard labels a sanchahou window's ron choices as pass; patched afterwards
                t["_win_pass"] = (i, len(self.dec_out) - 1)

    def do_end_game(self):
        sc = self.scores
        if self.last_round_kyotaku > 0:
            rk = self.ranks(sc)
            top = rk.index(0)
            sc[top] += 1000 * self.last_round_kyotaku
        self.final_scores = list(sc)
        self.kyotaku = 0
        self.DR = dict(self.DR)
        n = self.state_num(self.r1, "game_end")
        hands4 = [h[:] for h in self.H[self.r1]] if self.omni else None
        hand = None if self.omni else self.H[self.r1][self.seat][:]
        self.toks.append(self.mk(K_GAME_END, hand=hand, hands4=hands4, numeric=n, rnd=self.rnd, turn=0))

    # --------------------------------------------------------------------------------------------
    def arrays(self):
        # sanchahou rewrite of own passes
        sancha = getattr(self, "sancha_events", set())
        for t in self.toks:
            wp = t.pop("_win_pass", None)
            if wp and wp[0] in sancha:
                t["kind"] = K_ACT_AGARI
                self.dec_out[wp[1]]["target"] = 43
        L = len(self.toks)
        T = self.toks
        out = {}
        u8 = lambda k: np.array([t[k] for t in T], np.uint8)
        for k in ("kind", "actor", "target", "tile", "tile2", "sub", "round_idx", "turn"):
            out[k] = u8(k)
        out["flags"] = np.array([t["flags"] for t in T], np.uint16)
        out["meld"] = np.array([t["meld"] for t in T], np.uint8).reshape(L, 4)
        out["numeric"] = np.array([np.zeros(NUM_F, np.float32) if t["numeric"] is None else t["numeric"] for t in T],
                                  np.float32).astype(np.float16)
        out["hand"] = np.array([t["hand"] if t["hand"] is not None else [0] * 37 for t in T], np.uint8).reshape(L, 37)
        out["reveal"] = np.array([t["reveal"] if t["reveal"] is not None else [0] * 37 for t in T], np.uint8).reshape(L, 37)
        if self.omni:
            out["hands4"] = np.array([np.concatenate(t["hands4"]) if t["hands4"] is not None else np.zeros(148)
                                      for t in T], np.uint8).reshape(L, 4, 37)
        D = self.dec_out
        out["dec_pos"] = np.array([d["pos"] for d in D], np.uint16)
        out["dec_target"] = np.array([d["target"] for d in D], np.uint8)
        out["dec_mask"] = np.array([d["mask"] for d in D], np.uint64)
        out["dec_kan_select"] = np.array([d["kan_select"] for d in D], bool)
        out["dec_class"] = np.array([d["dec_class"] for d in D], np.uint8)
        out["dec_weight"] = np.array([d["weight"] for d in D], np.float16)
        if self.round_fmt:
            import bisect
            out["cat"] = np.array([t["cat"] for t in T], np.uint8).reshape(L, CAT_N)
            out["round_offsets"] = np.array(self.round_starts + [L], np.uint32)
            out["dec_round"] = np.array([bisect.bisect_right(self.round_starts, d["pos"]) - 1 for d in D], np.uint32)
            out["ryuuiisou"] = np.array(self.ryuuiisou, bool)
        if self.aux:
            out["aux_opp_tenpai"] = np.array([d["opp_tenpai"] for d in D], np.uint8).reshape(len(D), 3)
            out["aux_waits"] = np.array([[[w >> t & 1 for t in range(34)] for w in d["waits"]] for d in D],
                                        np.uint8).reshape(len(D), 3, 34)
            out["aux_shanten"] = np.array([d["shanten"] for d in D], np.int8)
            out["aux_outcome"] = np.array([d["outcome"] for d in D], np.uint8)
        return out


def ref_tokenize(game, seat=None, omniscient=False, aux=False, rule_flags=0, format="game", tonpuusen=False):
    r = Ref(game, seat, omniscient, aux, rule_flags, format, tonpuusen)
    return r.run()
