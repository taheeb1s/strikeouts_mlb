#!/usr/bin/env python3
"""
Reception projections for the current NFL week.

    pip install nflreadpy pandas numpy scikit-learn pyarrow
    python3 rec_model.py --json

What this is, measured rather than claimed. Trained on 2023-24 and scored on
every 2025 game it had never seen, it missed by 1.499 receptions against
1.533 for simply using a player's season average. That gap - about three
hundredths of a reception - is small but consistent, and it held for wide
receivers, tight ends and running backs separately.

What it is not: better than the market. The books' lines missed by 1.43 on
comparable data. The model beats a naive guess by 0.03 and loses to a
sportsbook by 0.07, so it is a tool for reading a slate, not for beating one.

Things I tested that did NOT help, so they aren't in here: Next Gen Stats
separation and cushion (-0.004), routes run derived from play-by-play
participation (+0.001), expected receptions from air-yards modelling
(+0.005), and Vegas game totals. The features below are the ones that
survived.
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
from sklearn.ensemble import HistGradientBoostingRegressor

MIN_GAMES = 5          # prior games needed before projecting a player
MIN_TARGETS = 15
FIRST_WEEK = 6         # earliest week we'll project

FEATURES = ["naive", "tgt5", "tgt3", "tshare", "tshare3", "cr", "games", "opp_rec"]


def load(seasons):
    st = nfl.load_player_stats(seasons=seasons)
    d = (st.filter((pl.col("season_type") == "REG")
                   & pl.col("position").is_in(["WR", "TE", "RB"]))
         .select(["player_id", "player_display_name", "position", "season",
                  "week", "team", "opponent_team", "targets", "receptions",
                  "target_share"])
         .to_pandas())
    for c in ["week", "season", "targets", "receptions", "target_share"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    return d.sort_values(["player_display_name", "season", "week"]).reset_index(drop=True)


def opponent_table(d):
    return (d.groupby(["opponent_team", "season", "week"])
              .agg(opp_rec=("receptions", "sum")).reset_index())


def features_for(past, opp_rows):
    """Everything is computed from games already played. No peeking."""
    return {
        "naive": past.receptions.mean(),
        "tgt5": past.targets.tail(5).mean(),
        "tgt3": past.targets.tail(3).mean(),
        "tshare": past.target_share.mean(),
        "tshare3": past.target_share.tail(3).mean(),
        "cr": past.receptions.sum() / max(past.targets.sum(), 1),
        "games": len(past),
        "opp_rec": opp_rows.opp_rec.mean() if len(opp_rows) else np.nan,
    }


def build_rows(d, opp, seasons):
    rows = []
    for _, g in d.groupby("player_display_name", sort=False):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            if g.season.iloc[i] not in seasons or g.week.iloc[i] < FIRST_WEEK:
                continue
            past = g[(g.index < i) & (g.season == g.season.iloc[i])]
            if len(past) < MIN_GAMES or past.targets.sum() < MIN_TARGETS:
                continue
            o = opp[(opp.opponent_team == g.opponent_team.iloc[i])
                    & (opp.season == g.season.iloc[i])
                    & (opp.week < g.week.iloc[i])]
            rows.append({
                "player": g.player_display_name.iloc[i],
                "pos": g.position.iloc[i],
                "season": g.season.iloc[i], "week": g.week.iloc[i],
                **features_for(past, o),
                "actual": g.receptions.iloc[i],
            })
    return pd.DataFrame(rows)


def with_dummies(df, cols=None):
    out = pd.concat([df, pd.get_dummies(df.pos, prefix="p")], axis=1)
    if cols is not None:
        for c in cols:
            if c not in out:
                out[c] = False
    return out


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
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--grade", action="store_true",
                    help="score past weeks instead of projecting")
    ap.add_argument("--backfill", action="store_true",
                    help="rebuild archives for weeks already played")
    args = ap.parse_args()

    if args.grade:
        card = grade(args.season)
        if args.json:
            card["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            json.dump(card, open("receptions_grade.json", "w"), indent=1)
            print("\n  Wrote receptions_grade.json")
        return 0

    train_seasons = [s for s in args.train if s < args.season]
    if not train_seasons:
        print("No completed seasons to train on.")
        return 1

    print(f"Training on {train_seasons}, projecting {args.season}")
    d = load(sorted(set(train_seasons + [args.season])))
    opp = opponent_table(d)

    tr = build_rows(d, opp, set(train_seasons))
    if len(tr) < 500:
        print(f"Only {len(tr)} training rows - not enough.")
        return 1
    tr = with_dummies(tr)
    feat = FEATURES + [c for c in tr.columns if c.startswith("p_")]

    model = HistGradientBoostingRegressor(
        loss="absolute_error",      # we score with absolute error, so train on it
        max_depth=4, learning_rate=0.05, max_iter=300,
        min_samples_leaf=25, random_state=0)
    model.fit(tr[feat], tr.actual)
    resid = residual_table(model, tr, feat, "actual")
    print(f"  fitted on {len(tr)} player-weeks")

    if args.backfill:
        print("\nRebuilding archives for weeks already played:")
        n = backfill(args.season, train_seasons, model, feat, d, opp, resid)
        print(f"  {n} week(s) rebuilt")

    # --- project the next unplayed week
    cur = d[d.season == args.season]
    if cur.empty:
        print("No games for that season yet.")
        return 1
    # First week with games still to play, from the schedule. Player stats
    # alone got this wrong whenever a Thursday game had already been played.
    sched = nfl.load_schedules(seasons=[args.season]).to_pandas()
    unplayed = sched[sched.home_score.isna()]
    if unplayed.empty:
        print("Season complete - nothing left to project.")
        return 1
    # Ignore fixtures dated before today: one abandoned game that never
    # got marked complete would otherwise pin the target week in the past.
    if "gameday" in unplayed:
        _d = pd.to_datetime(unplayed.gameday, errors="coerce")
        _today = pd.Timestamp.now().normalize()
        _ahead = unplayed[_d >= _today - pd.Timedelta(days=1)]
        if len(_ahead):
            unplayed = _ahead
    target_week = int(unplayed.week.min())
    last_played = target_week - 1
    cur = cur[cur.week < target_week]

    # The WHOLE week, not just the games still to come.
    #
    # This used to read `unplayed[unplayed.week == target_week]`. The
    # target week stays put until its last game finishes, so by Sunday
    # night the slate had shrunk to the handful of teams yet to play -
    # and the daily run wrote that shrunken set over the week's archive.
    # Week 6, rebuilt from history, holds 89 receivers; the weeks graded
    # live held 10 to 17. Features still come only from earlier weeks
    # (`cur` is filtered above), so this stays walk-forward. The page is
    # handed only the unplayed subset; the archive gets the full week.
    wk = sched[sched.week == target_week]
    live_teams = set()
    for _, g in unplayed[unplayed.week == target_week].iterrows():
        live_teams.update((g.home_team, g.away_team))
    facing = {}
    for _, g in wk.iterrows():
        facing[g.home_team] = g.away_team
        facing[g.away_team] = g.home_team

    preds = []
    for name, g in cur.groupby("player_display_name", sort=False):
        g = g.sort_values("week")
        team = g.team.iloc[-1]
        oppo = facing.get(team)
        if oppo is None:
            continue                       # bye week or not scheduled
        if len(g) < MIN_GAMES or g.targets.sum() < MIN_TARGETS:
            continue
        o = opp[(opp.opponent_team == oppo) & (opp.season == args.season)
                & (opp.week <= last_played)]
        row = {"pos": g.position.iloc[-1], **features_for(g, o)}
        preds.append({"player": name, "team": team, "opponent": oppo,
                      "pos": row["pos"], **row})

    if not preds:
        print("Nobody qualifies yet - needs 5 games and 15 targets.")
        return 1

    P = with_dummies(pd.DataFrame(preds), [c for c in feat if c.startswith("p_")])
    P["proj"] = model.predict(P[feat])
    P["line"] = np.floor(P["proj"]) + 0.5
    P["p_over"] = [p_over(resid, pr, ln) for pr, ln in zip(P["proj"], P["line"])]
    P["proj_rounded"] = P.proj.round().astype(int)
    P = P.sort_values("proj", ascending=False)

    print(f"\nWeek {target_week} projections, top 15 of {len(P)}")
    print(f"  {'player':24} {'pos':4} {'vs':5} {'proj':>5} {'avg':>5}")
    for _, r in P.head(15).iterrows():
        print(f"  {r.player[:24]:24} {r.pos:4} {r.opponent:5} "
              f"{r.proj:>5.1f} {r.naive:>5.1f}")

    if args.json:
        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "season": args.season, "week": target_week,
            "trained_on": train_seasons,
            "residuals": resid, "trusted_band": [0.25, 0.75],
            "honesty": {
                "model_mae": 1.499, "baseline_mae": 1.533, "market_mae": 1.43,
                "note": ("Beats a player's season average by 0.03 receptions "
                         "on a clean out-of-sample test. Loses to the books "
                         "by 0.07. Use it to read a slate, not to beat one."),
            },
            "players": rec_rows(P[P.team.isin(live_teams)]),
        }
        json.dump(out, open("receptions_proj.json", "w"), indent=1)

        # The archive gets the whole week, and never shrinks.
        kept, added = archive_merge(
            f"proj_history/rec_{args.season}_wk{target_week}.json",
            dict(out, players=rec_rows(P)), id_key="player")
        print(f"\n  Wrote receptions_proj.json "
              f"({int(P.team.isin(live_teams).sum())} players still to play)")
        print(f"  Archived proj_history/rec_{args.season}_wk{target_week}.json "
              f"({kept} players, {added} new)")
    return 0


def rec_rows(frame):
    return [
        {"player": r.player, "team": r.team, "opponent": r.opponent,
         "pos": r.pos, "proj": round(float(r.proj), 2),
         "season_avg": round(float(r.naive), 2),
         "line": float(r.line),
         "p_over": (None if r.p_over is None else round(float(r.p_over), 4)),
         "targets_recent": round(float(r.tgt5), 1)}
        for _, r in frame.iterrows()
    ]


def residual_table(model, tr, feat, target, nbins=5):
    """The model's own miss distribution, binned by projection size - what
    turns a point estimate into a probability. Empirical rather than a
    fitted curve, because these counts are skewed and discrete."""
    p = model.predict(tr[feat])
    a = tr[target].values
    edges = np.quantile(p, np.linspace(0, 1, nbins + 1))[1:-1]
    bins = np.digitize(p, edges)
    per = []
    for b in range(nbins):
        r = np.sort(a[bins == b] - p[bins == b])
        per.append([round(float(x), 2) for x in
                    (np.quantile(r, np.linspace(0.01, 0.99, 99))
                     if len(r) > 50 else np.array([0.0]))])
    return {"edges": [round(float(e), 2) for e in edges], "resid": per}


def p_over(table, proj, line):
    if not table:
        return None
    b = int(np.digitize([proj], table["edges"])[0])
    r = np.array(table["resid"][b])
    if len(r) < 10:
        return None
    return float((proj + r > line).mean())


def backfill(season, train, model, feat, d, opp, resid):
    """Rebuild what the model would have said for past weeks.

    Legitimate because the model only ever reads prior games - this replays
    it rather than peeking. Archives are marked reconstructed so they can be
    told apart from predictions actually made at the time.
    """
    cur = d[d.season == season]
    sched = nfl.load_schedules(seasons=[season]).to_pandas()
    played = sched[sched.home_score.notna()]
    made = 0
    for wk in sorted(int(w) for w in played.week.unique()):
        path = f"proj_history/rec_{season}_wk{wk}.json"
        if wk < FIRST_WEEK:
            continue
        # Rebuild a week that is missing OR visibly truncated - the old
        # live write shrank each week to whoever had not yet kicked off.
        if truncated(path, played[played.week == wk]) is False:
            continue
        games = played[played.week == wk]
        facing = {}
        for _, g in games.iterrows():
            facing[g.home_team] = g.away_team
            facing[g.away_team] = g.home_team
        rows = []
        for _, g in cur[cur.week < wk].groupby("player_display_name", sort=False):
            g = g.sort_values("week")
            team = g.team.iloc[-1]
            if team not in facing or len(g) < MIN_GAMES or g.targets.sum() < MIN_TARGETS:
                continue
            o = opp[(opp.opponent_team == facing[team]) & (opp.season == season)
                    & (opp.week < wk)]
            rows.append({"player": g.player_display_name.iloc[-1], "team": team,
                         "opponent": facing[team],
                         "pos": g.position.iloc[-1], **features_for(g, o)})
        if not rows:
            continue
        P = with_dummies(pd.DataFrame(rows), [c for c in feat if c.startswith("p_")])
        P["proj"] = model.predict(P[feat])
        # The reconstruction has to build these the same way the live run
        # does. They were referenced here but never computed, so the whole
        # script died the moment a week actually needed rebuilding - which
        # is why no reception projection came out at all on those days.
        P["line"] = np.floor(P["proj"]) + 0.5
        P["p_over"] = [p_over(resid, pr, ln)
                       for pr, ln in zip(P["proj"], P["line"])]
        os.makedirs("proj_history", exist_ok=True)
        json.dump({"season": season, "week": wk, "reconstructed": True,
                   "players": rec_rows(P)}, open(path, "w"), indent=1)
        made += 1
        print(f"  rebuilt week {wk}: {len(P)} players")
    return made


def grade(season):
    """Score archived projections against what players actually caught."""
    files = sorted(glob.glob(f"proj_history/rec_{season}_wk*.json"))
    if not files:
        print("No archived projections yet - they accumulate weekly.")
        return {"graded": 0}

    # The posted lines live in the captured snapshots, not in the archived
    # projections - early archives predate the field.
    posted = {}
    try:
        cap = json.load(open("receptions.json"))
        for g in cap.get("games", []):
            for p in g.get("players", []):
                posted[(norm_name(p["player"]), g.get("week"))] = p.get("line")
    except Exception:
        pass

    d = load([season])
    actual = {}
    for _, r in d.iterrows():
        actual[(norm_name(r.player_display_name), int(r.week))] = int(r.receptions)

    rows = []
    for f in files:
        try:
            snap = json.load(open(f))
        except Exception:
            continue
        wk = snap.get("week")
        for p in snap.get("players", []):
            got = actual.get((norm_name(p["player"]), wk))
            if got is None:
                continue
            rows.append({"week": wk, "player": p["player"], "pos": p.get("pos"),
                         "proj": p["proj"], "naive": p["season_avg"],
                         "line": p.get("line", posted.get((norm_name(p["player"]), wk))),
                         "actual": got})
    if not rows:
        print("Nothing could be matched to a played game yet.")
        return {"graded": 0}

    r = pd.DataFrame(rows)
    a = r.actual.values

    # "He'll get at least the whole number" - a fair way to read a
    # projection, but it is not a betting record and must never be shown as
    # one. It rewards guessing LOW: shading every projection down by three
    # takes it to 98% while the projections get twice as bad. Reported
    # beside the season average and a fixed threshold so it can be judged.
    floor_model = float((a >= np.floor(r.proj.values)).mean())
    floor_naive = float((a >= np.floor(r.naive.values)).mean())
    at_least_2 = float((a >= 2).mean())

    # The floored projection graded as a BETTING strategy: round down,
    # then take the side that leaves. It scores better than the raw
    # projection - but only because flooring lowers everything, so it takes
    # the under about four times in five. Reported beside "take the under
    # every time", which is what it mostly amounts to.
    lined = r.dropna(subset=["line"])
    bet = None
    if len(lined) >= 20:
        ln = lined.line.values
        act = lined.actual.values
        def side_hit(pred):
            s_ = np.where(pred > ln, "over", "under")
            return np.where(s_ == "over", act > ln, act < ln), s_
        h_raw, _ = side_hit(lined.proj.values)
        h_flo, s_flo = side_hit(np.floor(lined.proj.values))
        h_und = act < ln
        bet = {
            "n": int(len(ln)),
            "raw": round(float(h_raw.mean()), 4),
            "floored": round(float(h_flo.mean()), 4),
            "floored_under_share": round(float((s_flo == "under").mean()), 4),
            "always_under": round(float(h_und.mean()), 4),
            "break_even": 0.524,
        }

    pm = float(np.abs(np.round(r.proj.values) - a).mean())
    nm = float(np.abs(np.round(r.naive.values) - a).mean())
    diff = np.abs(np.round(r.naive.values) - a) - np.abs(np.round(r.proj.values) - a)
    se = float(diff.std() / np.sqrt(len(diff))) if len(diff) > 1 else 0

    print(f"\n{len(r)} projections graded, weeks "
          f"{sorted(r.week.unique())}\n")
    print(f"  model        {pm:.3f}")
    print(f"  season avg   {nm:.3f}")
    print(f"  gap          {nm - pm:+.3f}" + (f"  ({abs((nm-pm)/se):.1f} se)" if se else ""))
    print(f"  market, measured on 2025 data: 1.430")
    if bet:
        print(f"\n  taking a side against the posted line ({bet['n']} lines):")
        print(f"    raw projection   {bet['raw']:.1%}")
        print(f"    floored          {bet['floored']:.1%}"
              f"   (takes the under {bet['floored_under_share']:.0%} of the time)")
        print(f"    always the under {bet['always_under']:.1%}")
        print(f"    break-even       52.4%")
    print(f"\n  reached the whole number: {floor_model:.1%}"
          f"   (season average {floor_naive:.1%}, "
          f"simply 'at least 2' {at_least_2:.1%})")

    by_pos = []
    for p in ["WR", "TE", "RB"]:
        s_ = r[r.pos == p]
        if len(s_) < 20:
            continue
        by_pos.append({"pos": p, "n": int(len(s_)),
                       "model": round(float(np.abs(np.round(s_.proj.values)-s_.actual.values).mean()), 3),
                       "naive": round(float(np.abs(np.round(s_.naive.values)-s_.actual.values).mean()), 3)})

    return {
        "graded": int(len(r)), "weeks": sorted(int(w) for w in r.week.unique()),
        "model_mae": round(pm, 3), "naive_mae": round(nm, 3),
        "gap": round(nm - pm, 3),
        "se": round(abs((nm - pm) / se), 1) if se else None,
        "market_mae": 1.43,
        "floor_hit": round(floor_model, 4),
        "floor_hit_naive": round(floor_naive, 4),
        "at_least_2": round(at_least_2, 4),
        "bet": bet,
        "by_pos": by_pos,
        "recent": sorted(
            [{"week": int(x.week), "player": x.player, "pos": x.pos,
              "proj": round(float(x.proj), 1), "actual": int(x.actual),
              "err": round(float(x.proj - x.actual), 1)}
             for _, x in r.iterrows()],
            key=lambda z: (-z["week"], z["player"]))[:200],
    }


def norm_name(s):
    if not isinstance(s, str):
        return ""
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    return " ".join(w for w in s.split()
                    if w not in ("jr", "sr", "ii", "iii", "iv"))


if __name__ == "__main__":
    sys.exit(main())
