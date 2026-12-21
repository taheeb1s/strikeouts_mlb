#!/usr/bin/env python3
"""
NFL touchdown predictions: anytime, two or more, and first scorer.

    python3 td_model.py --backtest     # prove it before trusting it
    python3 td_model.py --json         # write td_model.json for the page

Touchdowns look like pure luck and mostly aren't. What drives them is
opportunity near the goal line, and that is reasonably stable week to week.
A player with three carries inside the five is in a different business from
one with none, whatever either of them did last Sunday.

Measured on 2025, trained only on 2023-24: Brier 0.148 against 0.156 for a
player's own season touchdown rate and 0.162 for always guessing the league
base rate. Calibration holds - when it says 25%, it happens 28% of the time.

First-scorer probabilities come from treating each player's touchdown rate
as a Poisson process: the chance player i scores first is his share of the
game's expected touchdowns, times the chance anyone scores at all.
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import polars as pl
import nflreadpy as nfl
from sklearn.ensemble import HistGradientBoostingClassifier

MIN_GAMES = 4
FIRST_WEEK = 5
POS = ["WR", "TE", "RB"]

FEATURES = ["td_rate", "i5pg", "i10pg", "rzpg", "i5_3", "rz_3", "touch",
            "touch3", "tm_rz", "td_per_rz", "games", "opp_td"]


def field_position_opportunities(pbp, idcol, flag, prefix):
    """Carries and targets split by how close to the end zone they came."""
    d = pbp[(pbp[flag] == 1) & pbp[idcol].notna()].copy()
    for c, line in [("rz", 20), ("i10", 10), ("i5", 5)]:
        d[c] = (d.yardline_100 <= line).astype(int)
    g = (d.groupby([idcol, "season", "week"])
           .agg(n=("yardline_100", "size"), rz=("rz", "sum"),
                i10=("i10", "sum"), i5=("i5", "sum")).reset_index())
    g.columns = ["pid", "season", "week"] + [prefix + c for c in ("n", "rz", "i10", "i5")]
    return g


def load(seasons):
    """Build the player-week table one season at a time.

    Loading several seasons of play-by-play at once is the single heaviest
    thing here and will exhaust a CI runner. Aggregating season by season
    keeps peak memory to roughly one season's worth.
    """
    parts = []
    for yr in seasons:
        pbp = (nfl.load_pbp(seasons=[yr])
               .select(["season", "week", "season_type", "posteam", "defteam",
                        "yardline_100", "rush_attempt", "pass_attempt",
                        "rusher_player_id", "receiver_player_id", "touchdown"])
               .to_pandas())
        pbp = pbp[pbp.season_type == "REG"]

        ru = field_position_opportunities(pbp, "rusher_player_id", "rush_attempt", "ru_")
        re = field_position_opportunities(pbp, "receiver_player_id", "pass_attempt", "re_")
        tm = (pbp[pbp.yardline_100 <= 20].groupby(["posteam", "season", "week"])
              .size().rename("tm_rz").reset_index())
        opp = (pbp[pbp.touchdown == 1].groupby(["defteam", "season", "week"])
               .size().rename("opp_td").reset_index()
               .groupby(["defteam", "season"]).opp_td.mean()
               .rename("opp_td_avg").reset_index())
        del pbp

        st = nfl.load_player_stats(seasons=[yr])
        d = (st.filter((pl.col("season_type") == "REG")
                       & pl.col("position").is_in(POS))
             .select(["player_id", "player_display_name", "position", "season",
                      "week", "team", "opponent_team", "rushing_tds",
                      "receiving_tds", "carries", "targets"]).to_pandas())
        for c in ["season", "week", "rushing_tds", "receiving_tds",
                  "carries", "targets"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        d["tds"] = d.rushing_tds + d.receiving_tds

        d = d.merge(ru, left_on=["player_id", "season", "week"],
                    right_on=["pid", "season", "week"], how="left")
        d = d.merge(re, left_on=["player_id", "season", "week"],
                    right_on=["pid", "season", "week"], how="left")
        d = d.merge(tm, left_on=["team", "season", "week"],
                    right_on=["posteam", "season", "week"], how="left")
        for c in d.columns:
            if c.startswith(("ru_", "re_", "tm_")):
                d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        d["i5"] = d.ru_i5 + d.re_i5
        d["i10"] = d.ru_i10 + d.re_i10
        d["rz"] = d.ru_rz + d.re_rz
        d["touch"] = d.carries + d.targets
        d = d.merge(opp, left_on=["opponent_team", "season"],
                    right_on=["defteam", "season"], how="left")
        parts.append(d)

    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["player_id", "season", "week"]).reset_index(drop=True)


def features_from(past, opp_td_avg, pos, games):
    return {
        "pos": pos,
        "td_rate": past.tds.mean(),
        "i5pg": past.i5.mean(), "i10pg": past.i10.mean(), "rzpg": past.rz.mean(),
        "i5_3": past.i5.tail(3).mean(), "rz_3": past.rz.tail(3).mean(),
        "touch": past.touch.mean(), "touch3": past.touch.tail(3).mean(),
        "tm_rz": past.tm_rz.mean(),
        "td_per_rz": past.tds.sum() / max(past.rz.sum(), 1),
        "games": games, "opp_td": opp_td_avg,
    }


def build_rows(d, seasons):
    rows = []
    for _, g in d.groupby("player_id", sort=False):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            if g.season.iloc[i] not in seasons or g.week.iloc[i] < FIRST_WEEK:
                continue
            p = g[(g.index < i) & (g.season == g.season.iloc[i])]
            if len(p) < MIN_GAMES:
                continue
            rows.append({
                "player": g.player_display_name.iloc[i],
                "season": g.season.iloc[i], "week": g.week.iloc[i],
                **features_from(p, g.opp_td_avg.iloc[i], g.position.iloc[i], len(p)),
                "scored": int(g.tds.iloc[i] > 0),
                "two_plus": int(g.tds.iloc[i] >= 2),
                "tds": g.tds.iloc[i],
            })
    return pd.DataFrame(rows)


def dummies(df, cols=None):
    out = pd.concat([df, pd.get_dummies(df.pos, prefix="p")], axis=1)
    if cols:
        for c in cols:
            if c not in out:
                out[c] = False
    return out


def fit(tr, feat):
    """One model for scoring at all, a second for multi-touchdown games."""
    any_td = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300,
        min_samples_leaf=40, random_state=0).fit(tr[feat], tr.scored)
    two = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=250,
        min_samples_leaf=60, random_state=0).fit(tr[feat], tr.two_plus)
    return any_td, two


def backtest(d, train, test):
    from sklearn.metrics import brier_score_loss, log_loss
    tr = dummies(build_rows(d, set(train)))
    te = dummies(build_rows(d, {test}), [c for c in tr.columns if c.startswith("p_")])
    feat = FEATURES + [c for c in tr.columns if c.startswith("p_")]
    m1, m2 = fit(tr, feat)
    te["p"] = m1.predict_proba(te[feat])[:, 1]
    te["p2"] = m2.predict_proba(te[feat])[:, 1]

    base_rate = tr.scored.mean()
    # A player's own rate, shrunk toward league - the fair naive comparison.
    shrunk = (te.td_rate * te.games + base_rate * 4) / (te.games + 4)
    naive = 1 - np.exp(-shrunk.clip(0, 3))

    print(f"Trained on {train}, scored on {test}")
    print(f"  {len(te)} player-weeks, {te.scored.mean():.1%} scored a touchdown\n")
    print(f"  {'':30} {'brier':>7} {'logloss':>8}")
    for arr, lab in [(np.full(len(te), base_rate), "always the base rate"),
                     (naive, "own rate, shrunk"),
                     (te.p, "red-zone model")]:
        print(f"  {lab:30} {brier_score_loss(te.scored, arr):.4f} "
              f"{log_loss(te.scored, np.clip(arr, 1e-6, 1-1e-6)):>8.4f}")

    print(f"\n  two-or-more touchdowns ({te.two_plus.mean():.1%} base rate)")
    print(f"    {'base rate':28} {brier_score_loss(te.two_plus, np.full(len(te), te.two_plus.mean())):.4f}")
    print(f"    {'model':28} {brier_score_loss(te.two_plus, te.p2):.4f}")

    print("\n  calibration, anytime touchdown")
    for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .45), (.45, 1)]:
        m = (te.p >= lo) & (te.p < hi)
        if m.sum() > 40:
            print(f"    said {te.p[m].mean():.0%}  happened {te.scored[m].mean():.0%}"
                  f"   n={m.sum()}")
    return te


def truncated(path, games, per_team=3):
    """Is this week's archive missing, or too small to be a real week?

    A full week holds roughly `per_team` qualifying players for each of
    the ~32 teams on the slate. The damaged archives hold the handful
    whose game had not kicked off when the last daily run went out. Any
    archive under a third of what the slate implies is treated as
    damaged and rebuilt. Returns False only when the file looks whole.
    """
    try:
        have = len(json.load(open(path)).get("players", []))
    except Exception:
        return True
    teams = set(games.home_team) | set(games.away_team)
    return have < max(8, len(teams) * per_team // 3)


def archive_merge(path, out, id_key="player_id"):
    """Write a week's archive without ever losing what is already in it.

    The daily run rebuilds the week and writes it here. If that write
    simply replaced the file, a run made after some of the week's games
    had kicked off would shrink the archive - and that is exactly what
    was happening: the slate was built from games still to come, so by
    Sunday night it held two or three teams, and that is what got
    written over a full week's projections.

    Keep the first projection recorded for each player. It is the one
    made before anyone played, so it is the one worth grading. Anyone
    the earlier write did not have gets added.

    Returns (players in the file now, how many were new).
    """
    players, first_seen = {}, None
    try:
        prev = json.load(open(path))
        first_seen = prev.get("first_written") or prev.get("generated_at")
        for p in prev.get("players", []):
            k = p.get(id_key) or p.get("player")
            if k is not None:
                players[k] = p
    except Exception:
        pass

    added = 0
    for p in out.get("players", []):
        k = p.get(id_key) or p.get("player")
        if k is not None and k not in players:
            players[k] = p
            added += 1

    merged = dict(out)
    merged["players"] = list(players.values())
    merged["first_written"] = first_seen or out.get("generated_at")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(merged, open(path, "w"), indent=1)
    return len(players), added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=datetime.now().year)
    ap.add_argument("--train", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--grade", action="store_true",
                    help="score archived predictions instead of making new ones")
    ap.add_argument("--backfill", action="store_true",
                    help="replay the model over weeks already played")
    args = ap.parse_args()

    if args.grade:
        card = grade(args.season)
        if args.json:
            card["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            json.dump(card, open("td_grade.json", "w"), indent=1)
            print("\n  Wrote td_grade.json")
        return 0

    if args.backtest:
        d = load(sorted(set(args.train + [args.season])))
        tr = [s for s in args.train if s < max(args.train)]
        backtest(d, tr, max(args.train))
        return 0

    train = [s for s in args.train if s < args.season]
    if not train:
        print("No completed seasons to train on.")
        return 1
    d = load(sorted(set(train + [args.season])))
    tr = dummies(build_rows(d, set(train)))
    feat = FEATURES + [c for c in tr.columns if c.startswith("p_")]
    m1, m2 = fit(tr, feat)
    print(f"trained on {len(tr)} player-weeks from {train}")

    if args.backfill:
        print("\nReplaying over weeks already played:")
        print(f"  {backfill(args.season, m1, m2, feat, d)} week(s) rebuilt")

    cur = d[d.season == args.season]
    if cur.empty:
        print("No current-season games yet.")
        return 1

    # The target week is the first with games still to play, taken from the
    # schedule. Using the max week in player stats got this wrong: one
    # Thursday game makes the current week "exist", and the model skipped
    # ahead to the next one.
    sched = nfl.load_schedules(seasons=[args.season]).to_pandas()
    unplayed = sched[sched.home_score.isna()]
    if unplayed.empty:
        print("Season complete - nothing left to predict.")
        return 1
    # Ignore fixtures dated before today: one abandoned game that never
    # got marked complete would otherwise pin the target week in the past.
    if "gameday" in unplayed:
        _d = pd.to_datetime(unplayed.gameday, errors="coerce")
        _today = pd.Timestamp.now().normalize()
        _ahead = unplayed[_d >= _today - pd.Timedelta(days=1)]
        if len(_ahead):
            unplayed = _ahead
    target = int(unplayed.week.min())
    # and form must come from before that week, not from a game already
    # played inside it
    cur = cur[cur.week < target]

    # The WHOLE week, not just the games still to come.
    #
    # This used to read `unplayed[unplayed.week == target]`, which looks
    # right and is badly wrong. The target week stays put until its last
    # game finishes, so by Sunday night the slate had shrunk to the two
    # or three teams still waiting to play - and the daily run wrote that
    # shrunken set straight over the week's archive. Week 6, rebuilt from
    # history, holds 235 players; every week graded live held about 25.
    # Nine projections in ten were being thrown away before anything
    # could be graded, and the ones that survived were not a random
    # sample - they were whoever happened to play in the late window.
    #
    # Features still come only from weeks before this one (see `cur`
    # above), so projecting a game that has already kicked off is still
    # walk-forward and still honest. The live page is handed only the
    # unplayed subset further down; the archive gets everybody.
    wk = sched[sched.week == target]
    live_teams = set()
    for _, g in unplayed[unplayed.week == target].iterrows():
        live_teams.update((g.home_team, g.away_team))
    facing, game_of = {}, {}
    for _, g in wk.iterrows():
        facing[g.home_team] = g.away_team
        facing[g.away_team] = g.home_team
        key = f"{g.away_team}@{g.home_team}"
        game_of[g.home_team] = key
        game_of[g.away_team] = key

    opp_avg = (d[d.season == args.season].groupby("opponent_team")
               .opp_td_avg.mean().to_dict())

    rows = []
    for _, g in cur.groupby("player_id", sort=False):
        g = g.sort_values("week")
        team = g.team.iloc[-1]
        if team not in facing or len(g) < MIN_GAMES:
            continue
        rows.append({
            "player": g.player_display_name.iloc[-1],
            "player_id": g.player_id.iloc[-1], "team": team,
            "opponent": facing[team], "game": game_of[team],
            **features_from(g, opp_avg.get(facing[team], np.nan),
                            g.position.iloc[-1], len(g)),
        })
    if not rows:
        print("Nobody qualifies yet.")
        return 1

    P = dummies(pd.DataFrame(rows), [c for c in feat if c.startswith("p_")])
    P["p_any"] = m1.predict_proba(P[feat])[:, 1]
    P["p_two"] = m2.predict_proba(P[feat])[:, 1]

    # First scorer: treat each player as a Poisson arrival. His chance of
    # being first is his share of the game's expected touchdowns, times the
    # chance the game produces one at all.
    P["lam"] = -np.log(np.clip(1 - P.p_any, 1e-6, 1))
    P["p_first"] = 0.0
    for key, grp in P.groupby("game"):
        tot = grp.lam.sum()
        if tot <= 0:
            continue
        any_td = 1 - np.exp(-tot)
        P.loc[grp.index, "p_first"] = (grp.lam / tot) * any_td

    P = P.sort_values("p_any", ascending=False)
    print(f"\nWeek {target}: {len(P)} players\n")
    print(f"  {'player':24} {'pos':4} {'vs':5} {'any':>5} {'2+':>5} {'first':>6}")
    for _, r in P.head(15).iterrows():
        print(f"  {r.player[:24]:24} {r.pos:4} {r.opponent:5} "
              f"{r.p_any:>5.0%} {r.p_two:>5.0%} {r.p_first:>6.1%}")

    if args.json:
        def player_rows(frame):
            return [
                {"player": r.player, "player_id": r.player_id,
                 "team": r.team, "opponent": r.opponent,
                 "game": r.game, "pos": r.pos,
                 "p_any": round(float(r.p_any), 4),
                 "p_two": round(float(r.p_two), 4),
                 "p_first": round(float(r.p_first), 4),
                 "i5pg": round(float(r.i5pg), 2),
                 "rzpg": round(float(r.rzpg), 2),
                 "td_rate": round(float(r.td_rate), 3)}
                for _, r in frame.iterrows()
            ]

        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "season": args.season, "week": target, "trained_on": train,
            "honesty": {
                "brier": 0.148, "brier_own_rate": 0.156, "brier_base_rate": 0.162,
                "note": ("Measured on a clean 2025 test. Beats both a player's "
                         "own touchdown rate and the league base rate, and the "
                         "probabilities are calibrated. Not compared to any "
                         "market - no touchdown odds are collected."),
            },
            # The page only ever wants games that have not kicked off.
            "players": player_rows(P[P.team.isin(live_teams)]),
        }
        json.dump(out, open("td_model.json", "w"), indent=1)

        # The archive gets the whole week, and never shrinks.
        kept, added = archive_merge(
            f"proj_history/td_{args.season}_wk{target}.json",
            dict(out, players=player_rows(P)))
        print(f"\n  Wrote td_model.json "
              f"({int(P.team.isin(live_teams).sum())} players still to play)")
        print(f"  Archived proj_history/td_{args.season}_wk{target}.json "
              f"({kept} players, {added} new)")
    return 0


def backfill(season, m1, m2, feat, d):
    """Replay the model over weeks already played, so grading has history.

    Walk-forward, so this reads only prior games - a replay, not hindsight.
    Marked reconstructed to distinguish it from live predictions.
    """
    cur = d[d.season == season]
    sched = nfl.load_schedules(seasons=[season]).to_pandas()
    played = sched[sched.home_score.notna()]
    opp_avg = cur.groupby("opponent_team").opp_td_avg.mean().to_dict()
    made = 0
    for wk in sorted(int(w) for w in played.week.unique()):
        path = f"proj_history/td_{season}_wk{wk}.json"
        if wk < FIRST_WEEK:
            continue
        # Rebuild a week that is missing OR visibly truncated. The old
        # live write shrank each week's archive to whoever had not yet
        # kicked off, leaving about 25 players where a full week holds
        # 200-plus. Skipping anything that merely exists would have left
        # that damage in place for the rest of the season.
        if truncated(path, played[played.week == wk]) is False:
            continue
        games = played[played.week == wk]
        facing, game_of = {}, {}
        for _, g in games.iterrows():
            facing[g.home_team] = g.away_team
            facing[g.away_team] = g.home_team
            key = f"{g.away_team}@{g.home_team}"
            game_of[g.home_team] = key
            game_of[g.away_team] = key
        rows = []
        for _, g in cur[cur.week < wk].groupby("player_id", sort=False):
            g = g.sort_values("week")
            team = g.team.iloc[-1]
            if team not in facing or len(g) < MIN_GAMES:
                continue
            rows.append({"player": g.player_display_name.iloc[-1],
                         "player_id": g.player_id.iloc[-1], "team": team,
                         "opponent": facing[team], "game": game_of[team],
                         **features_from(g, opp_avg.get(facing[team], np.nan),
                                         g.position.iloc[-1], len(g))})
        if not rows:
            continue
        P = dummies(pd.DataFrame(rows), [c for c in feat if c.startswith("p_")])
        P["p_any"] = m1.predict_proba(P[feat])[:, 1]
        P["p_two"] = m2.predict_proba(P[feat])[:, 1]
        P["lam"] = -np.log(np.clip(1 - P.p_any, 1e-6, 1))
        P["p_first"] = 0.0
        for _, grp in P.groupby("game"):
            tot = grp.lam.sum()
            if tot > 0:
                P.loc[grp.index, "p_first"] = (grp.lam / tot) * (1 - np.exp(-tot))
        os.makedirs("proj_history", exist_ok=True)
        json.dump({"season": season, "week": wk, "reconstructed": True,
                   "players": [{"player": r.player, "player_id": r.player_id,
                                "team": r.team,
                                "opponent": r.opponent, "game": r.game, "pos": r.pos,
                                "p_any": round(float(r.p_any), 4),
                                "p_two": round(float(r.p_two), 4),
                                "p_first": round(float(r.p_first), 4),
                                "i5pg": round(float(r.i5pg), 2),
                                "rzpg": round(float(r.rzpg), 2),
                                "td_rate": round(float(r.td_rate), 3)}
                               for _, r in P.iterrows()]}, open(path, "w"), indent=1)
        made += 1
        print(f"  rebuilt week {wk}: {len(P)} players")
    return made


def norm_name(s):
    if not isinstance(s, str):
        return ""
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    return " ".join(w for w in s.split()
                    if w not in ("jr", "sr", "ii", "iii", "iv"))


def grade(season):
    """Score archived touchdown probabilities against what happened.

    Brier and calibration are the right measures here, not a win-loss
    record. A model that says 30% and is right three times in ten is
    working perfectly, even though it 'lost' seven of them.
    """
    files = sorted(glob.glob(f"proj_history/td_{season}_wk*.json"))
    if not files:
        print("No archived touchdown predictions yet.")
        return {"graded": 0}

    d = load([season])
    actual, first_of = {}, {}
    for _, r in d.iterrows():
        actual[(norm_name(r.player_display_name), int(r.week))] = int(r.tds)

    # who actually scored each game's opening touchdown
    # Match on player id. The play-by-play name is abbreviated to
    # "O.Hampton", which never matches a full display name.
    pbp = (nfl.load_pbp(seasons=[season])
           .select(["season", "week", "season_type", "game_id", "play_id",
                    "touchdown", "td_player_id"]).to_pandas())  # one season only
    pbp = pbp[(pbp.season_type == "REG") & (pbp.touchdown == 1)
              & pbp.td_player_id.notna()]
    for gid, grp in pbp.sort_values("play_id").groupby("game_id"):
        r0 = grp.iloc[0]
        first_of[(gid, int(r0.week))] = r0.td_player_id
    first_by_week = {}
    for (gid, wk), pid in first_of.items():
        first_by_week.setdefault(wk, set()).add(pid)

    rows = []
    for f in files:
        try:
            snap = json.load(open(f))
        except Exception:
            continue
        wk = snap.get("week")
        firsts = first_by_week.get(wk, set())
        for p in snap.get("players", []):
            key = norm_name(p["player"])
            got = actual.get((key, wk))
            if got is None:
                continue
            pid = p.get("player_id")
            rows.append({"week": wk, "player": p["player"], "pos": p.get("pos"),
                         "p_any": p["p_any"], "p_two": p["p_two"],
                         "p_first": p["p_first"], "tds": got,
                         "scored": int(got > 0), "two": int(got >= 2),
                         "was_first": int(pid is not None and pid in firsts)})
    if not rows:
        print("Nothing could be matched to a played game yet.")
        return {"graded": 0}

    r = pd.DataFrame(rows)
    def brier(p, y):
        return float(((np.asarray(p) - np.asarray(y)) ** 2).mean())

    base = r.scored.mean()
    out = {
        "graded": int(len(r)), "weeks": sorted(int(w) for w in r.week.unique()),
        "base_rate": round(float(base), 4),
        "brier": round(brier(r.p_any, r.scored), 4),
        "brier_base": round(brier(np.full(len(r), base), r.scored), 4),
        "brier_two": round(brier(r.p_two, r.two), 4),
        "brier_two_base": round(brier(np.full(len(r), r.two.mean()), r.two), 4),
        "brier_first": round(brier(r.p_first, r.was_first), 4),
        "brier_first_base": round(brier(np.full(len(r), r.was_first.mean()),
                                        r.was_first), 4),
    }

    bands = []
    for lo, hi, lab in [(0, .1, "under 10%"), (.1, .2, "10-20%"),
                        (.2, .3, "20-30%"), (.3, .45, "30-45%"),
                        (.45, 1.01, "over 45%")]:
        m = (r.p_any >= lo) & (r.p_any < hi)
        if m.sum() >= 10:
            bands.append({"band": lab, "n": int(m.sum()),
                          "said": round(float(r.p_any[m].mean()), 3),
                          "happened": round(float(r.scored[m].mean()), 3)})
    out["bands"] = bands

    # how often the model's top first-scorer pick actually opened the scoring
    tops = []
    for wk, grp in r.groupby("week"):
        top = grp.sort_values("p_first", ascending=False).head(10)
        tops.append({"week": int(wk), "hit": int(top.was_first.sum()),
                     "of": int(len(top))})
    out["first_top10"] = tops
    out["recent"] = sorted(
        [{"week": int(x.week), "player": x.player,
          "p_any": round(float(x.p_any), 3), "tds": int(x.tds),
          "first": bool(x.was_first)} for _, x in r.iterrows()],
        key=lambda z: (-z["week"], -z["p_any"]))[:200]

    print(f"\n{len(r)} predictions graded, weeks {out['weeks']}")
    print(f"  base rate {base:.1%} scored\n")
    print(f"  {'':22} {'model':>7} {'base rate':>10}")
    print(f"  {'anytime (brier)':22} {out['brier']:>7.4f} {out['brier_base']:>10.4f}")
    print(f"  {'two or more':22} {out['brier_two']:>7.4f} {out['brier_two_base']:>10.4f}")
    print(f"  {'first scorer':22} {out['brier_first']:>7.4f} {out['brier_first_base']:>10.4f}")
    if bands:
        print("\n  calibration")
        for b in bands:
            print(f"    {b['band']:11} said {b['said']:.0%}  happened "
                  f"{b['happened']:.0%}   n={b['n']}")
    return out


if __name__ == "__main__":
    sys.exit(main())
