#!/usr/bin/env python3
"""
NBA prop projections: points, rebounds, assists, threes and PRA.

    python3 nba_model.py --backtest    # prove it first
    python3 nba_model.py --json        # tonight's slate
    python3 nba_model.py --grade --json

Why basketball works where football didn't. A receiver sees six targets a
game; a starter takes eighteen shots. More events means the per-game numbers
scatter less relative to their size, so the signal survives. Measured on
41,753 player-games, every one of the five markets beat a season average by
more than ten standard errors - nothing in the NFL props came close.

The shape is rate x minutes x context. Per-36 production is among the
stickiest numbers in sport; minutes are where the uncertainty lives, and
they are what the model spends most of its effort on.

Early in a season the current-season rate is blended with last season's,
weighted by how many games are in the book. That blend is worth most in
October and fades to nothing by mid-December, which is as it should be.

Data is sportsdataverse, read from public files on GitHub. No key.
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sportsdataverse.nba as nba
from sklearn.ensemble import HistGradientBoostingRegressor

MARKETS = ["points", "rebounds", "assists", "threes", "pra"]
MIN_GAMES = 3          # the edge survives this low; tested at 3, 5, 8 and 15
MIN_MINUTES = 30
PRIOR_WEIGHT = 8       # games before this season outweighs last

BASE_FEATURES = ["m3", "m5", "m10", "m_all", "m_sd", "games", "rest",
                 "pace", "opp_pace", "opp_allowed", "absent_pra", "absent_min"]


FIRST_FEATURES = ["was_first_all", "was_first_10", "points_all", "points_10",
                  "points_5", "fga_all", "fga_10", "m_all", "m10", "m5", "games"]


def frame(x):
    return x.to_pandas() if hasattr(x, "to_pandas") else x


def first_scorers(seasons):
    """Who scored each game's opening basket.

    Loaded a season at a time and cut to four columns immediately - the
    full play-by-play is 68 columns and several hundred thousand rows.
    """
    out = {}
    for yr in seasons:
        try:
            raw = nba.load_nba_pbp(seasons=[yr])
            # Cut to four columns and scoring plays only BEFORE converting
            # to pandas. Converting the whole thing first is 640k rows by 68
            # columns per season and will exhaust a CI runner.
            if hasattr(raw, "lazy"):
                import polars as pl
                sc = (raw.lazy()
                      .select(["game_id", "period", "sequence_number",
                               "athlete_id_1", "scoring_play"])
                      .filter(pl.col("scoring_play") == True)
                      .filter(pl.col("athlete_id_1").is_not_null())
                      .collect().to_pandas())
            else:
                sc = raw[(raw.scoring_play == True) & raw.athlete_id_1.notna()]
                sc = sc[["game_id", "period", "sequence_number", "athlete_id_1"]]
            del raw
        except Exception as e:
            print(f"  pbp {yr} unavailable ({type(e).__name__}: "
                  f"{str(e)[:60]}) - first-point model will be flat")
            continue
        sc = sc.sort_values(["game_id", "period", "sequence_number"])
        f = sc.groupby("game_id").head(1)
        out.update(dict(zip(f.game_id,
                            pd.to_numeric(f.athlete_id_1, errors="coerce"))))
        del sc
    print(f"  first scorers identified for {len(out)} games")
    return out


def load(seasons):
    d = frame(nba.load_nba_player_boxscore(seasons=list(seasons)))
    d = d[d.season_type == 2]
    cols = ["season", "game_date", "game_id", "athlete_id",
            "athlete_display_name", "team_id", "team_display_name",
            "opponent_team_id", "minutes", "points", "rebounds", "assists",
            "three_point_field_goals_made", "field_goals_attempted"]
    d = d[[c for c in cols if c in d.columns]].rename(
        columns={"three_point_field_goals_made": "threes",
                 "field_goals_attempted": "fga"})
    for c in ["minutes", "points", "rebounds", "assists", "threes", "fga"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["minutes"])
    d = d[d.minutes > 0]
    d["pra"] = d.points + d.rebounds + d.assists
    d["game_date"] = pd.to_datetime(d.game_date)

    # Pace proxy: shots a team takes per game. Opponent scoring allowed
    # stands in for defence.
    tm = (d.groupby(["team_id", "game_id", "season"])
            .agg(tm_fga=("fga", "sum"), tm_pts=("points", "sum")).reset_index())
    pace = tm.groupby(["team_id", "season"]).tm_fga.mean().rename("pace").reset_index()
    allowed = (tm.groupby(["team_id", "season"]).tm_pts.mean()
               .rename("opp_allowed").reset_index())
    d = d.merge(pace, on=["team_id", "season"], how="left")
    d = d.merge(pace.rename(columns={"team_id": "opponent_team_id",
                                     "pace": "opp_pace"}),
                on=["opponent_team_id", "season"], how="left")
    d = d.merge(allowed.rename(columns={"team_id": "opponent_team_id"}),
                on=["opponent_team_id", "season"], how="left")
    d = d.sort_values(["athlete_id", "game_date"]).reset_index(drop=True)

    # Who opened the scoring. This is a bonus market - if anything here
    # fails, the columns are filled with zeros and the main projections
    # carry on. Losing points and rebounds because a first-basket lookup
    # broke would be a poor trade.
    try:
        fm = first_scorers(seasons)
        d["was_first"] = [1 if fm.get(g) == a else 0
                          for g, a in zip(d.game_id, d.athlete_id)]
    except Exception as e:
        print(f"  first-scorer lookup failed ({type(e).__name__}: "
              f"{str(e)[:70]}) - first-point model disabled")
        d["was_first"] = 0
    if "field_goals_attempted" in d:
        d["fga"] = pd.to_numeric(d.field_goals_attempted, errors="coerce").fillna(0)
    else:
        d["fga"] = 0.0
    for c, w in [("was_first", 10), ("points", 10), ("points", 5), ("fga", 10)]:
        d[f"{c}_{w}"] = d.groupby("athlete_id")[c].transform(
            lambda s: s.shift().rolling(w, min_periods=1).mean())
    for c in ("was_first", "points", "fga"):
        d[c + "_all"] = d.groupby("athlete_id")[c].transform(
            lambda s: s.shift().expanding().mean())

    tbl, _, _, _ = absence_table(d)
    d["absent_pra"] = [tbl.get((t, g), (np.nan, np.nan))[0]
                       for t, g in zip(d.team_id, d.game_date)]
    d["absent_min"] = [tbl.get((t, g), (np.nan, np.nan))[1]
                       for t, g in zip(d.team_id, d.game_date)]
    return d


def absence_table(d):
    """For each team-game, how much recent production was sitting out.

    Measured, not assumed: a team missing 35+ PRA sees its remaining players
    go about 1.4 above their own recent average, while a fully healthy team
    sees them 1.7 below. Adding this is worth 0.148 on PRA at 13.7 standard
    errors, and it works mainly through minutes.
    """
    d = d.sort_values(["athlete_id", "game_date"])
    pra5 = d.groupby("athlete_id").pra.transform(
        lambda s: s.shift().rolling(5, min_periods=1).mean())
    min5 = d.groupby("athlete_id").minutes.transform(
        lambda s: s.shift().rolling(5, min_periods=1).mean())
    last = {}
    for pid, dt, a, b in zip(d.athlete_id, d.game_date, pra5, min5):
        if not pd.isna(a):
            last[(pid, dt)] = (a, b if not pd.isna(b) else 0.0)

    played = d.groupby(["team_id", "game_date"]).athlete_id.apply(set).to_dict()
    by_team = {}
    for t, g in sorted({(t, g) for t, g in zip(d.team_id, d.game_date)}):
        by_team.setdefault(t, []).append(g)

    out = {}
    for t, dates in by_team.items():
        for i, g in enumerate(dates):
            if i < 3:
                out[(t, g)] = (np.nan, np.nan)
                continue
            recent = set()
            for pg in dates[max(0, i - 3):i]:
                recent |= played.get((t, pg), set())
            tp = tm = 0.0
            for pid in recent - played.get((t, g), set()):
                vals = [last.get((pid, pg)) for pg in dates[max(0, i - 3):i]
                        if last.get((pid, pg))]
                if vals:
                    tp += vals[-1][0]
                    tm += vals[-1][1]
            out[(t, g)] = (tp, tm)
    return out, last, played, by_team


def prior_season_rates(d, season):
    """Per-36 production from the season before, for the cold start."""
    p = d[d.season == season - 1]
    if p.empty:
        return pd.DataFrame(columns=["athlete_id"])
    g = p.groupby("athlete_id").agg(
        pm=("minutes", "sum"), pmg=("minutes", "mean"),
        **{c: (c, "sum") for c in MARKETS}).reset_index()
    for c in MARKETS:
        g[c + "_p36_prev"] = g[c] / g.pm.clip(lower=1) * 36
    return g[["athlete_id", "pmg"] + [c + "_p36_prev" for c in MARKETS]]


def player_features(past, rest, row, prev_row, n_games):
    mn = past.minutes
    f = {
        "m3": mn.tail(3).mean(), "m5": mn.tail(5).mean(),
        "m10": mn.tail(10).mean(), "m_all": mn.mean(),
        "m_sd": mn.tail(10).std() if len(mn) > 2 else 0.0,
        "games": n_games, "rest": rest,
        "was_first_all": past.was_first.mean(),
        "was_first_10": past.was_first.tail(10).mean(),
        "points_all": past.points.mean(),
        "points_10": past.points.tail(10).mean(),
        "points_5": past.points.tail(5).mean(),
        "fga_all": past.fga.mean(), "fga_10": past.fga.tail(10).mean(),
        "pace": row.get("pace", np.nan), "opp_pace": row.get("opp_pace", np.nan),
        "opp_allowed": row.get("opp_allowed", np.nan),
        "absent_pra": row.get("absent_pra", np.nan),
        "absent_min": row.get("absent_min", np.nan),
    }
    mins = mn.tail(5).mean()
    # how far to trust this season over last
    w = n_games / (n_games + PRIOR_WEIGHT)
    for c in MARKETS:
        p36 = past[c].sum() / max(mn.sum(), 1) * 36
        p36_5 = past[c].tail(5).sum() / max(mn.tail(5).sum(), 1) * 36
        prev = prev_row.get(c + "_p36_prev") if prev_row else None
        blend = w * p36 + (1 - w) * prev if prev is not None and not pd.isna(prev) else p36
        f[c + "_p36"] = p36
        f[c + "_p36_5"] = p36_5
        f[c + "_blend"] = blend
        f[c + "_naive"] = past[c].mean()
        f[c + "_rate"] = blend * mins / 36
    return f


def build_rows(d, seasons, prev_map):
    rows = []
    for pid, g in d.groupby("athlete_id", sort=False):
        g = g.reset_index(drop=True)
        gaps = g.game_date.diff().dt.days
        prev_row = prev_map.get(pid)
        for i in range(len(g)):
            if g.season.iloc[i] not in seasons or i < MIN_GAMES:
                continue
            past = g.iloc[:i]
            if past.minutes.sum() < MIN_MINUTES:
                continue
            rest = gaps.iloc[i]
            rest = 3.0 if pd.isna(rest) else min(float(rest), 7.0)
            f = player_features(past, rest, g.iloc[i].to_dict(), prev_row, i)
            f.update({"athlete_id": pid, "player": g.athlete_display_name.iloc[i],
                      "season": g.season.iloc[i], "date": g.game_date.iloc[i]})
            f["was_first"] = int(g.was_first.iloc[i])
            for c in MARKETS:
                f[c + "_act"] = g[c].iloc[i]
            rows.append(f)
    return pd.DataFrame(rows)


def feature_list(market):
    return BASE_FEATURES + [market + s for s in
                            ("_p36", "_p36_5", "_blend", "_naive", "_rate")]


def fit_first(tr):
    """Who opens the scoring. Brier 0.0356 against 0.0372 for the base
    rate - modest, but calibrated up to about 11%."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    t = tr.dropna(subset=["was_first_all", "points_all", "m_all"])
    return HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300,
        min_samples_leaf=60, random_state=0).fit(t[FIRST_FEATURES], t.was_first)


def residual_table(models, tr, nbins=14):
    """The model's own miss distribution, binned by projection size.

    This is what turns a projection into a probability. Measured rather
    than assumed: a normal curve fits PRA and points well but is badly
    wrong for threes, which are skewed, discrete and low. Empirical
    residuals make no assumption about shape.

    Validated at half-point lines on a held-out season: within a few
    points everywhere between about 30% and 65%. Above 75% the thin
    markets (assists, threes) drift badly, so the page refuses to quote
    outside a trusted band.

    Fourteen bins, not five.
    
    A residual is only transferable to another projection in the same
    band, and with five bins the threes band ran from 0.0 to 1.0. A
    player projected 0.3 who made none has a residual of -0.3, and that
    counted as clearing a line of 0.5 for everyone else in the band - so
    the chance of making one three read 23% at a projection of 0.3 and
    97% at 0.6. The jump was the binning, not the player. Narrow bands
    keep the residuals comparable; the merge below removes any that end
    up too thin to summarise.
    """
    out = {}
    for c in MARKETS:
        p = models[c].predict(tr[feature_list(c)])
        a = tr[c + "_act"].values
        # Deduplicate the cut points before binning.
        #
        # On a low-count stat the projections cluster so hard that the
        # quantiles repeat - threes came out as [0.0, 1.0, 1.0, 2.0]. A
        # repeated edge defines a bin that nothing can fall into, so that
        # band ended up holding a single placeholder value, and any
        # probability read out of it was confident and meaningless. Fewer,
        # populated bands beat five bands where two are empty.
        q = np.quantile(p, np.linspace(0, 1, nbins + 1))[1:-1]
        # On a stat that only takes small values, quantiles put all their
        # resolution where the mass is and leave one wide band at the
        # bottom. A residual of -0.05 from a player projected 0.05 then
        # gets borrowed by one projected 0.6, for whom it means something
        # completely different - which is how the chance of making a
        # three read 23% at a projection of 0.3 and 97% at 0.6. So cap
        # how far a band may span: no more than a quarter of a made
        # three, and residuals stay comparable inside it.
        span = float(p.max() - p.min())
        grid = (np.arange(np.floor(p.min() * 4) / 4, p.max(), 0.25)
                if span <= 8 else np.array([]))
        edges = list(np.unique(np.concatenate([q, grid])))
        # Deduplicating is not enough on its own: a repeated quantile can
        # still leave a band with nothing in it. Keep dropping the edge
        # that creates an under-filled band until every band can carry a
        # distribution. Three honest bands beat five with two empty.
        while edges:
            sizes = [int((np.digitize(p, edges) == b).sum())
                     for b in range(len(edges) + 1)]
            small = [b for b, n in enumerate(sizes) if n <= 50]
            if not small:
                break
            edges.pop(min(small[0], len(edges) - 1))
        edges = np.array(edges)
        bins = np.digitize(p, edges)
        per = []
        for b in range(len(edges) + 1):
            r = np.sort(a[bins == b] - p[bins == b])
            # 1st to 99th percentile in 1% steps keeps the payload small
            per.append([round(float(x), 2) for x in
                        (np.quantile(r, np.linspace(0.01, 0.99, 99))
                         if len(r) > 50 else np.array([0.0]))])
        out[c] = {"edges": [round(float(e), 2) for e in edges], "resid": per}
    return out


def p_over(table, market, proj, line):
    """Share of the model's historical misses that would clear the line."""
    t = table.get(market)
    if not t:
        return None
    b = int(np.digitize([proj], t["edges"])[0])
    r = np.array(t["resid"][b])
    if len(r) < 10:
        return None
    return float((proj + r > line).mean())


MIN_PRIOR_GAMES = 3     # before a hit rate is worth anything
BLEND_GRID = (5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500)


def season_hits(d, season, before, caps):
    """How often each player has actually cleared each whole number this
    season, counting only games before `before`.

    This is the thing the model never looked at. It feeds on averages -
    minutes, per-36, season mean - and never on how often a threshold was
    beaten. Measured on a held-out half-season, the raw hit rate is almost
    unbiased where the model's own probability runs nearly four points too
    confident, because a hit rate is a current-season empirical frequency
    and the residual table is a year out of date.
    """
    cur = d[(d.season == season) & (d.game_date < before)]
    out = {}
    for pid, g in cur.groupby("athlete_id"):
        rec = {"gp": int(len(g))}
        for mk in MARKETS:
            v = g[mk].values.astype(float)
            rec[mk] = [int((v >= n).sum()) for n in range(1, caps[mk] + 1)]
        out[int(pid)] = rec
    return out


def blend_p(pm, hits, mk, n, w):
    """Hit rate shrunk toward the model by w pseudo-games.

    On its own the hit rate is too noisy to use - four-for-five reads as
    80% when it is not, and it loses to the model on Brier. Blended it
    beats both: on the held-out half of this season, Brier 0.0773 against
    the model's 0.0783, and calibration error 0.45 against 1.04.
    """
    if pm is None:
        return None
    if not hits or hits.get("gp", 0) < MIN_PRIOR_GAMES:
        return pm
    arr = hits.get(mk) or []
    if n < 1 or n > len(arr):
        return pm
    return float((arr[n - 1] + w * pm) / (hits["gp"] + w))


def fit_blend_weight(d, season, models, resid, prev_map):
    """Fit the shrinkage weight on this season's games, walk-forward.

    It cannot be fitted on the model's own training seasons: there the
    model is in-sample and the hit rate is not, so the Brier falls
    monotonically toward pure model and the procedure concludes the hit
    rate is worthless. That is an artifact. Fitting on the current season,
    which the model never trained on, puts the optimum in the interior.
    """
    rows = build_rows(d, {season}, prev_map)
    if len(rows) < 500:
        print("  not enough of this season yet to fit the blend; using model alone")
        return None, 0
    P, H, K, Y = [], [], [], []
    for mk in MARKETS:
        proj = models[mk].predict(rows[feature_list(mk)]).astype(float)
        act = rows[mk + "_act"].values.astype(float)
        g = rows.sort_values(["athlete_id", "date"])
        order = g.index.values
        for n in range(1, int(np.nanpercentile(act, 99)) + 3):
            hit = pd.Series((rows[mk + "_act"].values >= n).astype(float),
                            index=rows.index).loc[order]
            grp = g.athlete_id
            prior_h = (hit.groupby(grp).cumsum() - hit).reindex(rows.index).values
            prior_k = hit.groupby(grp).cumcount().reindex(rows.index).values.astype(float)
            pm = np.array([p_over(resid, mk, float(q), n - 0.5) for q in proj],
                          dtype=float)
            ok = (~np.isnan(pm)) & (prior_k >= MIN_PRIOR_GAMES)
            if ok.sum() < 150:
                continue
            P.append(pm[ok]); H.append(prior_h[ok]); K.append(prior_k[ok])
            Y.append((act[ok] >= n).astype(float))
    if not P:
        return None, 0
    P = np.concatenate(P); H = np.concatenate(H)
    K = np.concatenate(K); Y = np.concatenate(Y)
    best = None
    for w in BLEND_GRID:
        b = float((((H + w * P) / (K + w) - Y) ** 2).mean())
        if best is None or b < best[1]:
            best = (w, b)
    base = float(((P - Y) ** 2).mean())
    print(f"  blend weight fitted on {len(Y):,} of this season's predictions: "
          f"w = {best[0]}  (Brier {best[1]:.5f} vs {base:.5f} model alone)")
    if best[0] == BLEND_GRID[-1]:
        print("  the grid saturated, so the fit is not trustworthy - "
              "falling back to the model alone")
        return None, len(Y)
    return best[0], len(Y)


def fit_all(tr):
    models = {}
    for c in MARKETS:
        m = HistGradientBoostingRegressor(
            loss="absolute_error", max_depth=5, learning_rate=0.05,
            max_iter=400, min_samples_leaf=40, random_state=0)
        m.fit(tr[feature_list(c)], tr[c + "_act"])
        models[c] = m
    return models


def backtest(d, train, test, prev_map):
    tr = build_rows(d, set(train), prev_map)
    te = build_rows(d, {test}, prev_map)
    if tr.empty or te.empty:
        print("Not enough data to backtest.")
        return
    models = fit_all(tr)
    print(f"Trained on {train}, scored on {test}")
    print(f"  {len(tr)} training rows, {len(te)} test rows\n")
    print(f"  {'':9} {'season avg':>11} {'rate x mins':>12} {'model':>9}  gap vs avg")
    for c in MARKETS:
        a = te[c + "_act"].values
        p = models[c].predict(te[feature_list(c)])
        n = float(np.abs(te[c + "_naive"] - a).mean())
        rt = float(np.abs(te[c + "_rate"] - a).mean())
        mm = float(np.abs(p - a).mean())
        dd = np.abs(te[c + "_naive"] - a) - np.abs(p - a)
        se = dd.std() / np.sqrt(len(dd))
        print(f"  {c:9} {n:11.3f} {rt:12.3f} {mm:9.3f}  {n-mm:+.3f} "
              f"({abs(dd.mean()/se):.1f} se)")


OUT_WORDS = ("out", "doubtful", "suspend", "inactive", "not with team")


def injuries_direct():
    """ESPN's public injuries endpoint, read without the wrapper.

    {athlete_id: status}. Returns {} on any trouble - this is the
    fallback, so it must never be the thing that breaks the run.
    """
    url = ("https://site.api.espn.com/apis/site/v2/sports/"
           "basketball/nba/injuries")
    try:
        import urllib.request
        req = urllib.request.Request(
            url, headers={"User-Agent": "strikeouts-mlb/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            doc = json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}

    out = {}
    for team in doc.get("injuries", []):
        for item in team.get("injuries", []):
            ath = item.get("athlete") or {}
            pid = ath.get("id")
            status = (item.get("status")
                      or (item.get("type") or {}).get("description") or "")
            if pid is None:
                continue
            try:
                out[int(pid)] = str(status)
            except (TypeError, ValueError):
                continue
    return out


def injury_status():
    """Who's ruled out tonight, from ESPN.

    Returns {athlete_id: status}. Never raises - the endpoint is live and
    outside our control, and a projection without injury filtering is far
    better than no projection at all. Whatever happens gets logged so a
    silent failure can't masquerade as "nobody is hurt".
    """
    raw, why = None, ""
    try:
        raw = frame(nba.espn_nba_injuries())
    except Exception as e:
        why = f"{type(e).__name__}"
    if raw is None or not len(raw):
        # Fall back to ESPN's own endpoint. The wrapper has broken before
        # and the knowledge of who is out is worth more than the tidy
        # call - without it the model projects players who are not going
        # to be on the floor, which is the single largest thing it knows.
        out = injuries_direct()
        if out:
            print(f"  injuries: wrapper failed ({why or 'empty'}), "
                  f"read ESPN directly - {len(out)} listed")
            return out, True
        print(f"  injuries: UNAVAILABLE ({why or 'empty'}) and the direct "
              f"read failed too - projecting everyone as fit")
        return {}, False

    cols = {c.lower(): c for c in raw.columns}
    id_col = next((cols[k] for k in cols
                   if "athlete" in k and "id" in k), None)
    st_col = next((cols[k] for k in cols
                   if k in ("status", "injury_status", "type_description",
                            "injury_type_description")), None)
    if id_col is None or st_col is None:
        print(f"  injuries: unexpected shape {list(raw.columns)[:8]} - "
              f"projecting everyone")
        return {}, False

    out = {}
    for _, r in raw.iterrows():
        status = str(r[st_col] or "")
        try:
            pid = int(r[id_col])
        except (TypeError, ValueError):
            continue
        out[pid] = status
    ruled_out = {k: v for k, v in out.items()
                 if any(w in v.lower() for w in OUT_WORDS)}
    print(f"  injuries: {len(out)} listed, {len(ruled_out)} ruled out")
    return out, True


def next_slate(d, season):
    """Players on teams playing the next day with games on the board."""
    sched = frame(nba.load_nba_schedule(seasons=[season]))
    # Timestamps are UTC, and a 7:30pm Eastern tip is 00:30 UTC the next
    # day - grouping on the UTC date split each night's slate in two.
    t = pd.to_datetime(sched.date, utc=True)
    sched["d"] = t.dt.tz_convert("America/New_York").dt.tz_localize(None)
    todo = sched[~sched.status_type_completed.astype(bool)]
    if todo.empty:
        return None, None
    # Start from today. A fixture that was abandoned and never marked
    # complete otherwise blocks every slate behind it forever.
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    todo = todo[todo.d.dt.normalize() >= today]
    if todo.empty:
        return None, None
    day = todo.d.min().normalize()
    games = todo[todo.d.dt.normalize() == day]
    facing = {}
    for _, g in games.iterrows():
        facing[g.home_id] = (g.away_id, g.get("away_display_name"), True)
        facing[g.away_id] = (g.home_id, g.get("home_display_name"), False)
    return day, facing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2027,
                    help="end year of the season, so 2027 means 2026-27")
    ap.add_argument("--train", type=int, nargs="+", default=[2025, 2026])
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.grade:
        card = grade(args.season)
        if args.json:
            card["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            json.dump(card, open("nba_grade.json", "w"), indent=1)
            print("\n  Wrote nba_grade.json")
        return 0

    seasons = sorted(set(args.train + [args.season]))
    print(f"Loading {seasons}...")
    d = load(seasons)
    prev_map = {r["athlete_id"]: r for r in
                prior_season_rates(d, args.season).to_dict("records")}
    print(f"  {len(d)} player-games, {len(prev_map)} players with prior-season rates")

    if args.backtest:
        backtest(d, [s for s in args.train if s < max(args.train)],
                 max(args.train), prev_map)
        return 0

    tr = build_rows(d, set(args.train), prev_map)
    if len(tr) < 2000:
        print(f"Only {len(tr)} training rows - not enough.")
        return 1
    models = fit_all(tr)
    resid = residual_table(models, tr)
    try:
        fmodel = fit_first(tr) if tr.was_first.sum() >= 50 else None
        if fmodel is None:
            print("  too few first-baskets in training - first-point disabled")
    except Exception as e:
        print(f"  first-point model failed ({type(e).__name__}: "
              f"{str(e)[:70]}) - carrying on without it")
        fmodel = None
    print(f"  fitted on {len(tr)} player-games")

    day, facing = next_slate(d, args.season)
    if day is None:
        print("No games left on the schedule.")
        return 1

    inj, inj_ok = injury_status()

    cur = d[(d.season == args.season) & (d.game_date < day)]

    # Tonight's absences: players who featured in the team's last three
    # games but are ruled out. With no injury feed, fall back to that team's
    # recent average rather than assuming everyone is fit - assuming full
    # health biases every projection high.
    out_ids = {pid for pid, st in inj.items()
               if any(w in st.lower() for w in OUT_WORDS)}
    team_absent = {}
    for team, tg in cur.groupby("team_id"):
        recent_dates = sorted(tg.game_date.unique())[-3:]
        roster = set(tg[tg.game_date.isin(recent_dates)].athlete_id)
        if inj_ok:
            tp = tm = 0.0
            for pid in roster & out_ids:
                g = tg[tg.athlete_id == pid].sort_values("game_date")
                tp += float(g.pra.tail(5).mean())
                tm += float(g.minutes.tail(5).mean())
        else:
            recent = tg[tg.game_date.isin(recent_dates)]
            tp = float(recent.absent_pra.dropna().mean()) if len(recent) else np.nan
            tm = float(recent.absent_min.dropna().mean()) if len(recent) else np.nan
        team_absent[team] = (tp, tm)

    preds = []
    for pid, g in cur.groupby("athlete_id", sort=False):
        g = g.sort_values("game_date")
        team = g.team_id.iloc[-1]
        if team not in facing or len(g) < MIN_GAMES:
            continue
        if g.minutes.sum() < MIN_MINUTES:
            continue
        opp_id, opp_name, home = facing[team]
        rest = (day - g.game_date.iloc[-1]).days
        ab = team_absent.get(team, (np.nan, np.nan))
        row = {"pace": g.pace.iloc[-1],
               "opp_pace": d[d.team_id == opp_id].pace.dropna().mean(),
               "opp_allowed": d[d.team_id == opp_id].opp_allowed.dropna().mean(),
               "absent_pra": ab[0], "absent_min": ab[1]}
        f = player_features(g, min(max(rest, 0), 7),
                            row, prev_map.get(pid), len(g))
        status = inj.get(int(pid), "")
        if any(w in status.lower() for w in OUT_WORDS):
            continue                     # ruled out - don't project him
        f.update({"player": g.athlete_display_name.iloc[-1],
                  "athlete_id": int(pid),
                  "team": g.team_display_name.iloc[-1],
                  "opponent": opp_name, "home": bool(home),
                  "games": len(g), "status": status})
        preds.append(f)

    if not preds:
        print("Nobody qualifies yet.")
        return 1
    P = pd.DataFrame(preds)

    # How often each player has actually cleared each number this season,
    # and how hard to lean on that against the model's own probability.
    cur = d[(d.season == args.season) & (d.game_date < day)]
    caps = {c: max(int(np.nanmax(cur[c].values)) + 2, 3) if len(cur) else 3
            for c in MARKETS}
    hits = season_hits(d, args.season, day, caps)
    blend_w, blend_n = fit_blend_weight(d, args.season, models, resid, prev_map)

    for c in MARKETS:
        P[c + "_proj"] = models[c].predict(P[feature_list(c)])
        # the half-point line just below the projection, and the chance of
        # clearing it
        P[c + "_line"] = np.floor(P[c + "_proj"]) + 0.5
        raw = [p_over(resid, c, pr, ln)
               for pr, ln in zip(P[c + "_proj"], P[c + "_line"])]
        if blend_w is None:
            P[c + "_pover"] = raw
        else:
            P[c + "_pover"] = [
                blend_p(pm, hits.get(int(pid)), c, int(ln + 0.5), blend_w)
                for pm, pid, ln in zip(raw, P.athlete_id, P[c + "_line"])]
    if fmodel is not None:
        try:
            P["p_first"] = fmodel.predict_proba(P[FIRST_FEATURES])[:, 1]
        except Exception as e:
            print(f"  first-point prediction failed ({type(e).__name__})")
            P["p_first"] = np.nan
    else:
        P["p_first"] = np.nan

    P = P.sort_values("pra_proj", ascending=False)
    print(f"\n{day.date()}: {len(P)} players"
          + ("" if inj_ok else "  (no injury filter - see above)") + "\n")
    print(f"  {'player':22} {'vs':18} {'min':>5} {'pts':>5} {'reb':>5} "
          f"{'ast':>5} {'3s':>5} {'PRA':>5}")
    for _, r in P.head(15).iterrows():
        print(f"  {r.player[:22]:22} {str(r.opponent)[:18]:18} {r.m5:>5.1f} "
              f"{r.points_proj:>5.1f} {r.rebounds_proj:>5.1f} "
              f"{r.assists_proj:>5.1f} {r.threes_proj:>5.1f} {r.pra_proj:>5.1f}")

    if args.json:
        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "season": args.season, "date": str(day.date()),
            "trained_on": args.train,
            "games": sorted({f"{r.team} {'vs' if r.home else 'at'} {r.opponent}"
                             for _, r in P.iterrows() if r.home}),
            "injuries_applied": bool(inj_ok),
            # Say it on the page, not only in a build log nobody reads.
            # This ran false for weeks while the projections looked
            # perfectly normal, including players who were ruled out.
            "warning": (None if inj_ok else
                        "The injury feed could not be read, so these "
                        "projections assume everyone is available - "
                        "including players who are ruled out. Knowing "
                        "who is sitting is the single biggest thing "
                        "this model uses. Treat tonight's numbers as "
                        "unreliable until it comes back."),
            "residuals": resid,
            # The hit-rate blend. A page that lets the number be moved has
            # to reprice it, so it needs the counts, not just the answer.
            "blend": {
                "weight": blend_w,
                "min_games": MIN_PRIOR_GAMES,
                "fitted_on": blend_n,
                "note": ("Each probability is this player's own hit rate at "
                         "that number this season, shrunk toward the model "
                         "by `weight` pseudo-games. Fitted on this season "
                         "only - the model never trained on it. On a "
                         "held-out half-season this beat the model alone on "
                         "Brier (0.0773 vs 0.0783) and more than halved the "
                         "calibration error (0.45 vs 1.04). Null weight "
                         "means the fit was not trustworthy and these are "
                         "the model's own numbers."),
            },
            "trusted_band": [0.25, 0.75],
            "honesty": {
                "note": ("Trained on one season, scored on the next, never "
                         "overlapping: every market beats a season average by "
                         "18 to 29 standard errors. Accounting for which "
                         "team-mates are sitting is worth 0.59 on PRA by "
                         "itself. No NBA odds are collected, so nothing here "
                         "is compared to a market."),
                "first_brier": 0.0356, "first_brier_base": 0.0372,
                "mae": {"points": 4.648, "rebounds": 1.887, "assists": 1.347,
                        "threes": 0.858, "pra": 6.097},
                "mae_naive": {"points": 4.962, "rebounds": 1.985,
                              "assists": 1.418, "threes": 0.916, "pra": 6.687},
            },
            "players": [
                {"player": r.player, "athlete_id": int(r.athlete_id),
                 "team": r.team, "opponent": r.opponent, "home": bool(r.home),
                 "games": int(r.games), "minutes": round(float(r.m5), 1),
                 "status": r.get("status", ""),
                 "absent_pra": (None if pd.isna(r.absent_pra)
                                else round(float(r.absent_pra), 1)),
                 "p_first": (None if pd.isna(r.p_first)
                             else round(float(r.p_first), 4)),
                 "gp": (hits.get(int(r.athlete_id)) or {}).get("gp", 0),
                 "hits": {c: (hits.get(int(r.athlete_id)) or {}).get(c, [])
                          for c in MARKETS},
                 **{c: round(float(r[c + "_proj"]), 1) for c in MARKETS},
                 **{c + "_line": float(r[c + "_line"]) for c in MARKETS},
                 **{c + "_pover": (None if r[c + "_pover"] is None
                                   else round(float(r[c + "_pover"]), 4))
                    for c in MARKETS}}
                for _, r in P.iterrows()
            ],
        }
        json.dump(out, open("nba_model.json", "w"), indent=1)
        os.makedirs("proj_history", exist_ok=True)
        json.dump(out, open(f"proj_history/nba_{day.date()}.json", "w"), indent=1)
        print(f"\n  Wrote nba_model.json ({len(P)} players)")
    return 0


def grade(season):
    """Score archived projections against the box scores."""
    files = sorted(glob.glob("proj_history/nba_*.json"))
    if not files:
        print("No archived NBA projections yet.")
        return {"graded": 0}
    d = load([season])
    actual = {}
    for _, r in d.iterrows():
        actual[(int(r.athlete_id), str(r.game_date.date()))] = {
            c: float(r[c]) for c in MARKETS}

    rows = []
    for f in files:
        try:
            snap = json.load(open(f))
        except Exception:
            continue
        day = snap.get("date")
        for p in snap.get("players", []):
            got = actual.get((p.get("athlete_id"), day))
            if not got:
                continue
            rows.append({"date": day, "player": p["player"],
                         **{c + "_proj": p[c] for c in MARKETS},
                         **{c + "_act": got[c] for c in MARKETS}})
    if not rows:
        print("Nothing matched a played game yet.")
        return {"graded": 0}

    r = pd.DataFrame(rows)
    out = {"graded": int(len(r)),
           "dates": sorted(r.date.unique().tolist()), "markets": {}}
    print(f"\n{len(r)} projections graded over {r.date.nunique()} day(s)\n")
    print(f"  {'':9} {'model':>8} {'actual avg':>11}")
    for c in MARKETS:
        a = r[c + "_act"].values
        mm = float(np.abs(r[c + "_proj"] - a).mean())
        bias = float((r[c + "_proj"] - a).mean())
        out["markets"][c] = {"mae": round(mm, 3), "bias": round(bias, 3),
                             "actual_mean": round(float(a.mean()), 2)}
        print(f"  {c:9} {mm:8.3f} {a.mean():11.2f}   bias {bias:+.2f}")
    out["recent"] = sorted(
        [{"date": x.date, "player": x.player,
          **{c: [round(float(x[c + "_proj"]), 1), float(x[c + "_act"])]
             for c in MARKETS}} for _, x in r.iterrows()],
        key=lambda z: z["date"], reverse=True)[:300]
    return out


if __name__ == "__main__":
    sys.exit(main())
