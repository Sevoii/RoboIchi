# SPDX-License-Identifier: Apache-2.0
"""Summarize archived MJAI arena games, keeping per-seat counts for cumulative analysis."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from riichienv_ext import waits_counts

OPEN_CALLS = {"chi", "pon", "daiminkan"}
WALL_DRAWS = {"exhaustive_draw", "nagashimangan"}
TILES = [f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)] + list("ESWNPFC")
TILE_INDEX = {tile: index for index, tile in enumerate(TILES)}
TILE_INDEX.update({f"5{suit}r": TILE_INDEX[f"5{suit}"] for suit in "mps"})
TILE_INDEX.update({f"0{suit}": TILE_INDEX[f"5{suit}"] for suit in "mps"})


def ratio(count, total):
    return count / total if total else None


def game_counts(events):
    """Return additive counts for four seats, from resolved events in an omniscient game log."""
    counters = [Counter() for _ in range(4)]
    start_count = finished_count = 0
    for event in events:
        kind = event["type"]
        if kind == "start_kyoku":
            if start_count != finished_count:
                raise ValueError("new hand started before prior hand ended")
            start_count += 1
            hands = [Counter(TILE_INDEX[tile] for tile in hand) for hand in event["tehais"]]
            melds, discards = [0] * 4, [0] * 4
            called, riichi, dealt_in = set(), set(), set()
            # A round may have multiple hora events (double ron).
            for counts in counters:
                counts["hands"] += 1
        elif kind == "tsumo":
            hands[event["actor"]][TILE_INDEX[event["pai"]]] += 1
        elif kind == "dahai":
            actor = event["actor"]
            hands[actor].subtract([TILE_INDEX[event["pai"]]])
            discards[actor] += 1
        elif kind in OPEN_CALLS or kind == "ankan":
            actor = event["actor"]
            hands[actor].subtract(TILE_INDEX[tile] for tile in event["consumed"])
            melds[actor] += 1
            if kind in OPEN_CALLS and actor not in called:
                counters[actor]["called_hands"] += 1
                called.add(actor)
        elif kind == "kakan":
            hands[event["actor"]].subtract([TILE_INDEX[event["pai"]]])
        elif kind == "reach_accepted":
            actor = event["actor"]
            if actor in riichi:
                raise ValueError("duplicate reach_accepted in one hand")
            counters[actor]["riichi_hands"] += 1
            riichi.add(actor)
        elif kind == "hora":
            actor, target = event["actor"], event["target"]
            counters[actor]["wins"] += 1
            counters[actor]["win_points"] += event["deltas"][actor]
            counters[actor]["win_turns"] += discards[actor] + 1
            if actor == target:
                counters[actor]["tsumo_wins"] += 1
            else:
                if target not in dealt_in:
                    counters[target]["deal_in_hands"] += 1
                    dealt_in.add(target)
                counters[target]["deal_in_points"] -= event["deltas"][target]
        elif kind == "ryukyoku" and event["reason"] in WALL_DRAWS:
            tenpai = []
            for seat, hand in enumerate(hands):
                tiles = [hand[i] for i in range(34)]
                if min(tiles) < 0 or sum(tiles) + 3 * melds[seat] != 13:
                    raise ValueError(f"invalid concealed hand at exhaustive draw for seat {seat}")
                tenpai.append(bool(waits_counts(tiles, melds[seat])))
            if event["reason"] == "exhaustive_draw" and any(event["deltas"]):
                if tenpai != [delta > 0 for delta in event["deltas"]]:
                    raise ValueError("reconstructed tenpai disagrees with noten payments")
            for counts, ready in zip(counters, tenpai, strict=True):
                counts["exhaustive_draws"] += 1
                counts["tenpai_at_draw"] += int(ready)
        elif kind == "end_kyoku":
            finished_count += 1
    if not start_count or finished_count != start_count:
        raise ValueError(f"incomplete MJAI game ({finished_count}/{start_count} hands finished)")
    return counters


def summarize(counts):
    return {
        "seats": counts["seats"],
        "hands": counts["hands"],
        "hand_win_rate": ratio(counts["wins"], counts["hands"]),
        "deal_in_rate": ratio(counts["deal_in_hands"], counts["hands"]),
        "open_call_rate": ratio(counts["called_hands"], counts["hands"]),
        "average_win_points": ratio(counts["win_points"], counts["wins"]),
        "average_deal_in_loss": ratio(counts["deal_in_points"], counts["deal_in_hands"]),
        "riichi_rate": ratio(counts["riichi_hands"], counts["hands"]),
        "exhaustive_draw_rate": ratio(counts["exhaustive_draws"], counts["hands"]),
        "tsumo_share_of_wins": ratio(counts["tsumo_wins"], counts["wins"]),
        "tenpai_at_exhaustive_draw_rate": ratio(counts["tenpai_at_draw"], counts["exhaustive_draws"]),
        "average_turns_to_win": ratio(counts["win_turns"], counts["wins"]),
        "first_place_rate": ratio(counts["firsts"], counts["seats"]),
        "average_rank": ratio(counts["rank_sum"], counts["seats"]),
    }


def read_run(report_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    names, seeds, seating = report["names"], report["seeds"], report["seating"]
    games = len(seeds) * len(seating)
    archive = report_path.parent / "mjai"
    if games != report["n_games"] or len(list(archive.glob("game_*.mjai.gz"))) != games:
        raise ValueError(f"{report_path.parent}: report and archive game counts differ")
    rows = []
    for wall, seed in enumerate(seeds):
        for rotation, owners in enumerate(seating):
            game_id = wall * len(seating) + rotation
            path = archive / f"game_{game_id:08d}_{seed:016x}.mjai.gz"
            try:
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    counts = game_counts(map(json.loads, stream))
            except (ValueError, KeyError) as error:
                raise ValueError(f"{path}: {error}") from error
            for seat, name_index in enumerate(owners):
                rank = report["ranks"][wall][rotation][seat]
                counts[seat].update(seats=1, rank_sum=rank, firsts=int(rank == 1))
                rows.append({"seed": seed, "rotation": rotation, "seat": seat, "agent": names[name_index],
                             "rank": rank, "final_score": report["scores"][wall][rotation][seat],
                             "counts": counts[seat]})
    return report, rows


def write_series(series):
    reports = sorted(series.glob("*/match.json"))
    if not reports:
        raise ValueError(f"no completed runs under {series}")
    seen, totals, runs = set(), {}, []
    settings = None
    for path in reports:
        report, rows = read_run(path)
        args = report["args"]
        current = (report["names"], report["seating"],
                   {key: args[key] for key in ("ours", "opponent", "format", "sample", "temperature", "max_len")})
        if settings is not None and settings != current:
            raise ValueError(f"different checkpoints or playing settings in {path}")
        settings = current
        seeds = set(report["seeds"])
        if seen & seeds:
            raise ValueError(f"duplicate wall seeds in {path}")
        seen.update(seeds)
        run_totals = {name: Counter() for name in report["names"]}
        for row in rows:
            run_totals[row["agent"]].update(row["counts"])
        for name, counts in run_totals.items():
            totals.setdefault(name, Counter()).update(counts)
        with (path.parent / "game_stats.jsonl").open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row) + "\n")
        runs.append({"run": path.parent.name, "games": report["n_games"], "wall_seeds": report["seeds"],
                     "agents": {name: summarize(counts) for name, counts in run_totals.items()}})

    by_agent = {name: summarize(counts) for name, counts in totals.items()}
    summary = {"games": sum(run["games"] for run in runs), "walls": len(seen),
               "agents": by_agent, "totals": totals, "runs": runs}
    (series / "gameplay_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    labels = {
        "hand_win_rate": "Hand win rate", "deal_in_rate": "Deal-in rate", "open_call_rate": "Open call rate",
        "average_win_points": "Average win points", "average_deal_in_loss": "Average deal-in loss",
        "riichi_rate": "Accepted riichi rate", "exhaustive_draw_rate": "Exhaustive draw rate",
        "tsumo_share_of_wins": "Tsumo share of wins", "tenpai_at_exhaustive_draw_rate": "Tenpai at exhaustive draw",
        "average_turns_to_win": "Average turns to win", "first_place_rate": "First-place rate",
        "average_rank": "Average rank",
    }
    lines = ["# Arena gameplay statistics", "", f"{summary['games']} games across {summary['walls']} walls.", "",
             "| Metric | " + " | ".join(by_agent) + " |", "| --- |" + " ---: |" * len(by_agent)]
    for metric, label in labels.items():
        values = []
        for stats in by_agent.values():
            value = stats[metric]
            fmt = ".2%" if "rate" in metric or metric == "tsumo_share_of_wins" else ",.2f"
            values.append("—" if value is None else format(value, fmt))
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines += ["", "Win, deal-in, call, riichi, and exhaustive-draw rates use hands played as the denominator.",
              "Open call means at least one chi, pon, or daiminkan. Deal-ins are counted once per hand, including double ron.",
              "Exhaustive draws include nagashi mangan and exclude abortive draws. Tenpai is evaluated at those draws.",
              "Win points are the winner's positive MJAI settlement. Turns to win are the winner's prior discards plus one.",
              "First-place rate and average rank use game placements. Tsumo share uses hand wins.", ""]
    markdown = "\n".join(lines)
    (series / "gameplay_summary.md").write_text(markdown, encoding="utf-8")
    return markdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path, help="parent directory of completed arena runs with match.json and mjai/")
    print(write_series(parser.parse_args().series))


if __name__ == "__main__":
    main()

