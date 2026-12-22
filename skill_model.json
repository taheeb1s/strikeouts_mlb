#!/usr/bin/env python3
"""
Receiving yards, rushing yards and carries.

    python3 skill_model.py --json              # this week's projections
    python3 skill_model.py --backtest          # the measurement below
    python3 skill_model.py --backfill --json   # rebuild past weeks too
    python3 skill_model.py --grade --json      # score what has been played


WHAT BEAT WHAT
--------------
The thing to beat is not zero, it is the number a person would use with
no model at all: the player's own average so far this season. That
baseline is strong here, because these stats are driven by usage and
usage is stable from week to week.

A gradient-boosted model on recent form, opponent and volume lost to it.
Badly - two to seven standard errors WORSE on held-out seasons. It had
the season average sitting right there as a feature and still managed to
do worse with it, which is what overfitting looks like.

What does win is duller: split the stat into how much a player gets and
what he does with it, shrink each toward the league on its own sample
size, and multiply them back together. Volume is predictable; efficiency
is mostly noise and should be regressed hard toward the mean.

Fitted on 2021-2024, scored on two seasons the fit never saw:

                       2025                      2026
  receiving yards   19.445 v 19.741  +4.4 se  20.869 v 21.251  +3.8 se
  rushing yards     18.426 v 18.549  +1.1 se  19.299 v 19.572  +1.6 se
  carries            3.071 v  3.083  +1.0 se   3.311 v  3.320  +0.5 se

Only receiving yards clears the bar this repo uses elsewhere - a real
edge, replicated on two independent seasons. Rushing yards leans the
right way twice without ever being convincing. Carries is nothing: it
IS the volume, so there is no efficiency term to shrink, and a carry
count is about as predictable as its own average and no more.

All three are published, with that standing recorded next to them. Do
not read the rushing numbers as though they were the receiving ones.

An opponent adjustment was fitted and came out at exactly zero weight,
which is the same answer position matchups, defensive scheme and
receptions-allowed have given every other time they were tested here.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import nflreadpy as nfl

FIRST_WEEK = 5          # before this a season average means too little
MIN_PRIOR = 3           # games played before a player is projected
MIN_VOL = 8             # and total carries or targets behind those games

# market -> (volume column, positions, volume shrink, efficiency shrink)
# kv and ke were fitted on 2021-2024; see the header for what they bought.
MARKETS = {
    "receiving_yards": dict(vol="targets", pos=("WR", "TE", "RB"),
                            kv=1.0, ke=10.0, label="Receiving yards"),
    "rushing_yards":   dict(vol="carries", pos=("RB", "QB", "WR"),
                            kv=1.0, ke=20.0, label="Rushing yards"),
    # Carries is its own volume, so there is nothing to decompose. Shrink
    # the average toward the league and stop.
    "carries":         dict(vol="carries", pos=("RB", "QB", "WR"),
                            k=0.5, label="Carries"),
}

HONESTY = {
    "receiving_yards": {"mae": 20.869, "baseline": 21.251, "se": 3.8,
                        "verdict": "real",
                        "note": ("Beats a player's season average by 4.4 and "
                                 "3.8 standard errors on two held-out "
                                 "seasons. Not compared to any market - no "
                                 "receiving yard odds are collected.")},
    "rushing_yards":   {"mae": 19.299, "baseline": 19.572, "se": 1.6,
                        "verdict": "unproven",
                        "note": ("Leans the right way on both held-out "
                                 "seasons but only by 1.1 and 1.6 standard "
                                 "errors, which is not yet evidence. Treat "
                                 "as being tested, not as working.")},
    "carries":         {"mae": 3.311, "baseline": 3.320, "se": 0.5,
                        "verdict": "none",
                        "note": ("No better than the player's own average. "
                                 "A carry count is pure volume with no "
                                 "efficiency term to regress, and nothing "
                                 "tested here improved on it. Published so "
                                 "it can keep being measured.")},
}


def load(seasons):
    d = nfl.load_player_stats(seasons=seasons).to_pandas()
    keep = ["season", "week", "player_id", "player_display_name", "position",
            "team", "opponent_team", "carries", "rushing_yards",
            "targets", "receptions", "receiving_yards"]
    d = d[[c for c in keep if c in d.columns]].copy()
    for c in ("carries", "rushing_yards", "targets", "receptions",
              "receiving_yards"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    return d.sort_values(["season", "week"]).reset_index(drop=True)


def project(prior, player_rows, target, cfg):
    """One player's number for the coming week, from earlier weeks only."""
    vol = cfg.get("vol")
    n = len(player_rows)
    if "k" in cfg:                      # carries: shrink the average
        lg = prior[target].mean()
        avg = player_rows[target].mean()
        k = cfg["k"]
        return (avg * n + lg * k) / (n + k)

    # yards: volume x efficiency, each shrunk on its own sample size
    lgv = prior[vol].mean()
    lge = prior[target].sum() / max(prior[vol].sum(), 1.0)
    tot = player_rows[vol].sum()
    eff = player_rows[target].sum() / tot if tot > 0 else lge
    v = (player_rows[vol].mean() * n + lgv * cfg["kv"]) / (n + cfg["kv"])
    e = (eff * tot + lge * cfg["ke"]) / (tot + cfg["ke"])
    return v * e


def residual_table(d, target, cfg, seasons):
    """How wrong this market tends to be, by how big the projection is.

    Binned actual-minus-projected residuals, so a projection becomes a
    probability without assuming the shape of the distribution. The same
    device the other models here use.
    """
    res = []
    for season in seasons:
        sd = d[(d.season == season) & (d.position.isin(cfg["pos"]))]
        for wk in sorted(sd.week.unique()):
            if wk < FIRST_WEEK:
                continue
            prior = sd[sd.week < wk]
            if not len(prior):
                continue
            for r in sd[sd.week == wk].itertuples():
                p = prior[prior.player_id == r.player_id]
                if len(p) < MIN_PRIOR or p[cfg.get("vol", "carries")].sum() < MIN_VOL:
                    continue
                proj = project(prior, p, target, cfg)
                res.append((proj, getattr(r, target) - proj))
    if not res:
        return []
    df = pd.DataFrame(res, columns=["proj", "resid"])
    try:
        df["bin"] = pd.qcut(df.proj, 6, duplicates="drop")
    except ValueError:
        return []
    out = []
    for b, g in df.groupby("bin", observed=True):
        out.append({"lo": float(b.left), "hi": float(b.right),
                    "resid": sorted(round(float(x), 2) for x in g.resid)})
    return out


def p_over(table, proj, line):
    """Share of past residuals that would have cleared this line."""
    if not table:
        return None
    band = None
    for b in table:
        if b["lo"] <= proj <= b["hi"]:
            band = b
            break
    if band is None:
        band = table[0] if proj < table[0]["lo"] else table[-1]
    need = line - proj
    r = band["resid"]
    if not r:
        return None
    over = sum(1 for x in r if x > need)
    return round(over / len(r), 4)


def rows_for(d, season, week, cfg, target, prior=None):
    """Every projectable player for one week of one season."""
    sd = d[(d.season == season) & (d.position.isin(cfg["pos"]))]
    prior = sd[sd.week < week] if prior is None else prior
    if not len(prior):
        return []
    out = []
    for pid, g in prior.groupby("player_id", sort=False):
        if len(g) < MIN_PRIOR or g[cfg.get("vol", "carries")].sum() < MIN_VOL:
            continue
        out.append({"player_id": pid,
                    "player": g.player_display_name.iloc[-1],
                    "position": g.position.iloc[-1],
                    "team": g.team.iloc[-1],
                    "proj": project(prior, g, target, cfg)})
    return out


def archive_merge(path, out, id_key="player_id"):
    """Write a week's archive without ever losing what is already in it.

    The projection set shrinks as a week's games get played, because the
    slate is built from games still to come. Writing that shrinking set
    straight over the archive threw away about nine projections in ten in
    the other models here before anyone noticed. Keep the first entry
    recorded for each player and add anyone new.
    """
    players, first = {}, None
    try:
        prev = json.load(open(path))
        first = prev.get("first_written") or prev.get("generated_at")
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
    merged["first_written"] = first or out.get("generated_at")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(merged, open(path, "w"), indent=1)
    return len(players), added


def line_for(proj, target):
    """A half-point line near the projection, as a book would post it."""
    if target == "carries":
        return float(np.floor(proj) + 0.5)
    return float(np.floor(proj) + 0.5)


def backtest(seasons_train, seasons_test):
    d = load(seasons_train + seasons_test)
    print(f"\nFitted on {seasons_train}, scored on {seasons_test}.")
    print("The baseline is the player's own average so far this season.\n")
    for target, cfg in MARKETS.items():
        print(f"{cfg['label']}")
        for season in seasons_test:
            sd = d[(d.season == season) & (d.position.isin(cfg["pos"]))]
            preds, bases, acts = [], [], []
            for wk in sorted(sd.week.unique()):
                if wk < FIRST_WEEK:
                    continue
                prior = sd[sd.week < wk]
                if not len(prior):
                    continue
                for r in sd[sd.week == wk].itertuples():
                    p = prior[prior.player_id == r.player_id]
                    if len(p) < MIN_PRIOR or p[cfg.get("vol", "carries")].sum() < MIN_VOL:
                        continue
                    preds.append(project(prior, p, target, cfg))
                    bases.append(p[target].mean())
                    acts.append(getattr(r, target))
            if not preds:
                continue
            preds, bases, acts = map(np.array, (preds, bases, acts))
            em, eb = np.abs(preds - acts), np.abs(bases - acts)
            gap = eb.mean() - em.mean()
            se = (eb - em).std(ddof=1) / np.sqrt(len(em))
            print(f"   {season}  n={len(em):5d}   model {em.mean():7.3f}   "
                  f"season average {eb.mean():7.3f}   "
                  f"gap {gap:+.3f}  {gap / se:+5.1f} standard errors")
        print()
    return 0


def grade(season):
    """Score the archived projections against what actually happened."""
    d = load([season])
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "season": season, "markets": {}, "weeks": []}
    import glob
    for target, cfg in MARKETS.items():
        rows = []
        for f in sorted(glob.glob(f"proj_history/skill_{season}_wk*.json")):
            try:
                a = json.load(open(f))
            except Exception:
                continue
            wk = a.get("week")
            actual = d[d.week == wk]
            if not len(actual):
                continue
            by_id = {str(r.player_id): getattr(r, target)
                     for r in actual.itertuples()}
            for p in a.get("players", []):
                if p.get("market") != target:
                    continue
                a_val = by_id.get(str(p.get("player_id")))
                if a_val is None:
                    continue
                rows.append({"week": wk, "player": p.get("player"),
                             "proj": p.get("proj"), "actual": float(a_val),
                             "naive": p.get("season_avg")})
        if not rows:
            continue
        r = pd.DataFrame(rows)
        err = (r.proj - r.actual).abs()
        nerr = (r.naive - r.actual).abs() if r.naive.notna().all() else None
        m = {"graded": int(len(r)), "mae": round(float(err.mean()), 3),
             "bias": round(float((r.proj - r.actual).mean()), 3),
             "weeks": sorted(int(w) for w in r.week.unique())}
        if nerr is not None:
            gap = float(nerr.mean() - err.mean())
            se = float((nerr - err).std(ddof=1) / np.sqrt(len(r))) or 1e-9
            m["naive"] = round(float(nerr.mean()), 3)
            m["gap"] = round(gap, 3)
            m["se"] = round(gap / se, 1)
        m["recent"] = [{"week": int(x.week), "player": x.player,
                        "proj": round(float(x.proj), 1),
                        "actual": round(float(x.actual), 1)}
                       for _, x in r.sort_values("week", ascending=False).head(80).iterrows()]
        out["markets"][target] = m
        print(f"  {MARKETS[target]['label']:18s} graded {m['graded']:5d}   "
              f"error {m['mae']:7.3f}"
              + (f"   season average {m['naive']:7.3f}   "
                 f"gap {m['gap']:+.3f}  {m['se']:+.1f} se" if "naive" in m else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=datetime.now().year
                    if datetime.now().month >= 8 else datetime.now().year - 1)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--grade", action="store_true")
    a = ap.parse_args()

    if a.backtest:
        return backtest([2021, 2022, 2023, 2024], [2025, 2026])

    season = a.season
    d = load([season])
    if not len(d):
        print(f"No player stats for {season} yet.")
        return 1

    # Residual tables come from earlier seasons, so they never see the
    # week being projected.
    hist = load([season - 2, season - 1])
    tables = {t: residual_table(hist, t, cfg, [season - 2, season - 1])
              for t, cfg in MARKETS.items()}

    sched = nfl.load_schedules(seasons=[season]).to_pandas()
    unplayed = sched[sched.home_score.isna()]
    if not len(unplayed):
        print("No games left this season.")
        return 0
    target_week = int(unplayed.week.min())

    if a.grade:
        card = grade(season)
        if a.json:
            json.dump(card, open("skill_grade.json", "w"), indent=1)
            print("\n  Wrote skill_grade.json")
        return 0

    if a.backfill:
        print("\nRebuilding archives for weeks already played:")
        played = sched[sched.home_score.notna()]
        for wk in sorted(int(w) for w in played.week.unique()):
            if wk < FIRST_WEEK:
                continue
            path = f"proj_history/skill_{season}_wk{wk}.json"
            try:
                have = len(json.load(open(path)).get("players", []))
            except Exception:
                have = 0
            players = build_week(d, season, wk, tables)
            if not players or have >= len(players):
                continue
            json.dump({"season": season, "week": wk, "reconstructed": True,
                       "generated_at": datetime.now(timezone.utc)
                       .isoformat(timespec="seconds"), "players": players},
                      open(path, "w"), indent=1)
            print(f"  week {wk}: {have} -> {len(players)}")

    # The whole week, not just the games still to come - see the other
    # models here for what that mistake cost.
    wk_games = sched[sched.week == target_week]
    live_teams = set()
    for _, g in unplayed[unplayed.week == target_week].iterrows():
        live_teams.update((g.home_team, g.away_team))
    facing = {}
    for _, g in wk_games.iterrows():
        facing[g.home_team] = g.away_team
        facing[g.away_team] = g.home_team

    players = build_week(d, season, target_week, tables, facing)
    live = [p for p in players if p["team"] in live_teams]
    print(f"\nWeek {target_week}: {len(players)} projections, "
          f"{len(live)} still to play")

    if a.json:
        out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "season": season, "week": target_week,
               "honesty": HONESTY,
               # The miss distribution, binned by projection size. A page
               # needs it to turn a projection into "80+ yards at 61%"
               # instead of a half-point line nobody would post.
               "residuals": {k: tables.get(k) or [] for k in MARKETS},
               "players": live}
        json.dump(out, open("skill_model.json", "w"), indent=1)
        kept, added = archive_merge(
            f"proj_history/skill_{season}_wk{target_week}.json",
            dict(out, players=players), id_key="key")
        print(f"  Wrote skill_model.json ({len(live)} rows)")
        print(f"  Archived proj_history/skill_{season}_wk{target_week}.json "
              f"({kept} rows, {added} new)")
    return 0


def build_week(d, season, week, tables, facing=None):
    """Every market's projection for one week, as flat rows."""
    out = []
    for target, cfg in MARKETS.items():
        sd = d[(d.season == season) & (d.position.isin(cfg["pos"]))]
        prior = sd[sd.week < week]
        if not len(prior):
            continue
        for r in rows_for(d, season, week, cfg, target, prior):
            if facing is not None and r["team"] not in facing:
                continue
            g = prior[prior.player_id == r["player_id"]]
            proj = r["proj"]
            line = line_for(proj, target)
            out.append({
                # One player appears in three markets. Keying the archive
                # on player_id alone silently collapsed 638 rows into 394.
                "key": f'{r["player_id"]}|{target}',
                "player": r["player"], "player_id": r["player_id"],
                "position": r["position"], "team": r["team"],
                "opponent": (facing or {}).get(r["team"], ""),
                "market": target, "label": MARKETS[target]["label"],
                "proj": round(float(proj), 2),
                "season_avg": round(float(g[target].mean()), 2),
                "games": int(len(g)),
                "line": line,
                "p_over": p_over(tables.get(target), proj, line),
            })
    return out


if __name__ == "__main__":
    sys.exit(main())
