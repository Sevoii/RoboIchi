import bot
from riichienv import RiichiEnv, GameRule, Phase
from tqdm import tqdm

from mortal.model import load_model as load_model_mortal
from mortal_policy.model import load_model as load_model_mortal_policy

import scipy.stats as stats
import numpy as np

import random

# mortal_engine = load_model_mortal()
mortal_policy_engine = load_model_mortal_policy()

SUITS = ["m", "p", "s", "z"]


def wwyd_to_tid(s):
    return (int(s[0]) or 5) - 1 + SUITS.index(s[1]) * 9


def tid_to_wwyd(i):
    tile = i // 4

    suit = tile // 9
    num = tile % 9

    idx = i % 4

    if num == 4 and idx == 0:
        return f"0{SUITS[suit]}"
    return f"{num + 1}{SUITS[suit]}"


def wwyd_to_mjai(i):
    if i[0] == "0":
        return f"5{i[1]}r"
    elif i[1] == "z":
        return ["E", "S", "W", "N", "P", "F", "C"][int(i[0])]
    else:
        return i


def init_wall(p0_hand=None, p1_hand=None, p2_hand=None, p3_hand=None, dora_indicators=None, seed=None):
    if seed:
        random.seed(seed)

    tiles = {
        "0m": 1, "1m": 4, "2m": 4, "3m": 4, "4m": 4, "5m": 3, "6m": 4, "7m": 4, "8m": 4, "9m": 4,
        "0p": 1, "1p": 4, "2p": 4, "3p": 4, "4p": 4, "5p": 3, "6p": 4, "7p": 4, "8p": 4, "9p": 4,
        "0s": 1, "1s": 4, "2s": 4, "3s": 4, "4s": 4, "5s": 3, "6s": 4, "7s": 4, "8s": 4, "9s": 4,
        "1z": 4, "2z": 4, "3z": 4, "4z": 4, "5z": 4, "6z": 4, "7z": 4,
    }

    hands = [p0_hand, p1_hand, p2_hand, p3_hand, dora_indicators]

    for i in range(4):
        if hands[i] and len(hands[i]) != 14 and len(hands[i]) != 13:
            raise RuntimeError(f"Not enough tiles provided (p{i}, recv{len(hands[i])})")

    for hand in hands:
        if hand:
            for t in hand:
                tiles[t] -= 1
                if tiles[t] < 0:
                    raise RuntimeError(f"Too many {t} allocated")

    generated_wall = [wwyd_to_tid(i) * 4 + j + (i[0] == "5" and i[1] != "z") for i in tiles for j in range(tiles[i])]
    random.shuffle(generated_wall)

    for i, hand in enumerate(hands):
        if hand:
            temp = []
            for t in hand:
                temp.append(wwyd_to_tid(t) * 4 + (t[0] == "5" and t[1] != "z") + tiles[t])
                tiles[t] += 1

            hands[i] = temp
        else:
            hands[i] = generated_wall[0:13]
            generated_wall = generated_wall[13:]

    # 1-12 tiles
    for i in range(3):
        for p in range(3, -1, -1):
            generated_wall = hands[p][4 * i: 4 * i + 4] + generated_wall

    # 13th tile
    for p in range(3, -1, -1):
        generated_wall.insert(48, hands[p][12])

    # "drawn" 14th tile
    for p in range(4):
        if len(hands[p]) == 14:
            generated_wall.insert(52 + p, hands[p][13])

    for i, t in enumerate(hands[4]):
        generated_wall.insert(-4 + -2 * i, t)

    return generated_wall, hands


winds = ["E", "S", "W", "N"]


def simulate_round(seat_wind, round_wind, indicator, hand, draw, initial_discard, seed=None, num_tries=5):
    for _ in range(num_tries):
        hands = [None, None, None, None]
        hands[seat_wind] = hand + [draw]

        initial_wall, hands = init_wall(*hands, [indicator], seed)

        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
        obs_dict = env.reset(oya=0, round_wind=round_wind, wall=initial_wall)

        agents = {pid: bot.MortalAgent(mortal_policy_engine, pid) for pid in range(4)}

        while env.current_player != seat_wind and env.phase != Phase.WaitResponse:
            actions = {pid: agents[pid].act(obs) for pid, obs in obs_dict.items()}
            obs_dict = env.step(actions)

        if hands[seat_wind] == env.hands[seat_wind]:
            break
        elif seed:
            return None
    else:
        return None

    for pid, obs in obs_dict.items():
        agents[pid].act(obs, can_act=False)

    # Force bot to make this move
    action = {
        seat_wind: obs_dict[seat_wind].select_action_from_mjai({
            "type": "dahai",
            "pai": wwyd_to_mjai(initial_discard),
            "tsumogiri": tid_to_wwyd(env.drawn_tile) == initial_discard,
            "actor": seat_wind
        })
    }
    obs_dict = env.step(action)

    while env.kyoku_idx == 0 and env.honba == 0:
        actions = {pid: agents[pid].act(obs) for pid, obs in obs_dict.items()}
        obs_dict = env.step(actions)

    return env


def simulate_wwyd(seat_wind: int, round_wind: int, indicator: str, hand: list[str], draw: str,
                  simulated_discards: list[str], niter=100):
    scores = {}

    with tqdm() as pbar:
        for j, d in enumerate(simulated_discards):
            scores[d] = []

            for i in range(niter):
                pbar.set_description(f"Discard: {d} ({j + 1}/{len(simulated_discards)}), Game: {i + 1}/{niter}")
                pbar.update(1)

                env = simulate_round(seat_wind, round_wind, indicator, hand, draw, d)
                if env:
                    scores[d].append(env.scores())

    return scores


def parse_wwyd(wwyd, topn=3):
    return winds.index(wwyd["seat"]), winds.index(wwyd["round"]), wwyd["indicator"], wwyd["hand"], wwyd["draw"], [
        i["tile"] for i in sorted(wwyd["pystyle"], key=lambda x: x["value"])][:topn]


def simulate(wwyd, confidence=0.95, niter=100, topn=3):
    parsed = parse_wwyd(wwyd, topn=topn)
    res = simulate_wwyd(*parsed, niter=niter)

    to_return = {}

    for t in res:
        scores = [i[parsed[0]] for i in res[t]]

        ci = stats.t.interval(confidence, df=len(scores) - 1, loc=np.mean(scores),
                              scale=np.std(scores, ddof=1) / np.sqrt(len(scores)))

        to_return[t] = {
            "mean": round(np.mean(scores), 2),
            "ci": (round(ci[0]), round(ci[1])),
            "raw": res
        }

    return to_return


if __name__ == "__main__":
    raw_wwyd = {"source": "301-141", "seat": "E", "round": "E", "turn": "5", "indicator": "3z",
                "hand": ["2m", "4m", "6m", "8m", "8m", "2p", "4p", "6p", "6p", "2s", "2s", "6s", "7s"], "draw": "2s",
                "answer": "2p", "comment": ["To advance with 2 heads, the choice is between ", ["2m"], " and ", ["2p"],
                                            ". They both look good, but let’s compare them when drawing either ",
                                            ["8m"], " or ", ["6p"], " and making a triplet. If you cut ", ["2m"],
                                            ", you'll have one block too much. This is easy to see when knowing the 3-tiles weak-shapes theory: you have 5 manzu and 4 pinzu, so it is correct to leave only 3 pinzu."],
                "pystyle": [{"tile": "2m", "shanten": 2, "back": False, "wait_count": 28, "wait_unique": 8,
                             "wait_types": ["5m", "7m", "8m", "3p", "5p", "6p", "5s", "8s"], "value": 1906.9421,
                             "winning": 0.1982, "tenpai": 0.7385},
                            {"tile": "4m", "shanten": 2, "back": False, "wait_count": 20, "wait_unique": 6,
                             "wait_types": ["7m", "8m", "3p", "6p", "5s", "8s"], "value": 1693.3237, "winning": 0.1797,
                             "tenpai": 0.7146},
                            {"tile": "6m", "shanten": 2, "back": False, "wait_count": 24, "wait_unique": 7,
                             "wait_types": ["3m", "8m", "3p", "5p", "6p", "5s", "8s"], "value": 1678.1716,
                             "winning": 0.1771, "tenpai": 0.7002},
                            {"tile": "8m", "shanten": 2, "back": False, "wait_count": 24, "wait_unique": 6,
                             "wait_types": ["3m", "5m", "7m", "3p", "5s", "8s"], "value": 1628.7789, "winning": 0.1741,
                             "tenpai": 0.7232},
                            {"tile": "2p", "shanten": 2, "back": False, "wait_count": 28, "wait_unique": 8,
                             "wait_types": ["3m", "5m", "7m", "8m", "5p", "6p", "5s", "8s"], "value": 1940.2952,
                             "winning": 0.2034, "tenpai": 0.7489},
                            {"tile": "4p", "shanten": 2, "back": False, "wait_count": 24, "wait_unique": 7,
                             "wait_types": ["3m", "5m", "7m", "8m", "6p", "5s", "8s"], "value": 1794.5596,
                             "winning": 0.192, "tenpai": 0.7293},
                            {"tile": "6p", "shanten": 2, "back": False, "wait_count": 24, "wait_unique": 6,
                             "wait_types": ["3m", "5m", "3p", "5p", "5s", "8s"], "value": 1795.3768, "winning": 0.1834,
                             "tenpai": 0.7342},
                            {"tile": "2s", "shanten": 3, "back": True, "wait_count": 54, "wait_unique": 17,
                             "wait_types": ["2m", "3m", "4m", "5m", "6m", "7m", "8m", "2p", "3p", "4p", "5p", "6p",
                                            "2s", "5s", "6s", "7s", "8s"], "value": 776.9966, "winning": 0.0802,
                             "tenpai": 0.4932},
                            {"tile": "6s", "shanten": 2, "back": False, "wait_count": 20, "wait_unique": 6,
                             "wait_types": ["3m", "5m", "7m", "8m", "3p", "6p"], "value": 1360.7216, "winning": 0.1444,
                             "tenpai": 0.6869},
                            {"tile": "7s", "shanten": 2, "back": False, "wait_count": 20, "wait_unique": 6,
                             "wait_types": ["3m", "5m", "7m", "8m", "3p", "6p"], "value": 1414.2001, "winning": 0.1444,
                             "tenpai": 0.6869}]}

    res = simulate(raw_wwyd)

    for t in res:
        print(f"Discard: {t} - Mean: {res['mean']}, 95% CI: {res['ci']}")
