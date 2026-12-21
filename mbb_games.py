#!/usr/bin/env python3
"""
Men's college basketball game predictions. Elo, backtested before use.

    python3 mbb_games.py --backtest
    python3 mbb_games.py --tune
    python3 mbb_games.py --json

College basketball is a different shape from the football models. Around
360 Division I teams play 30-odd games each, so there is far more data per
season than football's twelve - but also an enormous spread in quality,
and a lot of early-season games against teams outside D1.

Neutral-site games are common here and get no home edge, which the football
models never had to handle.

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
import sportsdataverse.mbb as mbb

START = 1500.0
NON_D1 = 950.0          # a generic team from outside Division I
# Was 1150, which was a guess and too generous. Teams from outside
# Division I lose these games by 38 points on average, and the model was
# predicting about 17 - a 20-point miss on every one of them. Fitted by
# sweeping the value and scoring a held-out season: 950 gives the lowest
# margin error and the smallest bias, and straight-up accuracy edges up
# rather than down (0.7785 -> 0.7797 on 2027, 0.7351 -> 0.7355 across
# 2023-2027). These games are only about 2% of a slate, so the overall
# numbers barely move - but they are the 2% the model was worst at.

# Tuned on 25,247 games. Carry-over is high (0.8) because college
# basketball rosters turn over less violently than football's, and the
# home edge is large - home sides win 67% of the time here against 59% in
# college football, which is why the baseline is so hard to beat.
K = 26.0
HOME_EDGE = 100.0
CARRYOVER = 0.8
PTS_PER_ELO = 21.0
# Kept only so older archives still read back the same way. Margins now
# come from MARGIN_FIT below; nothing live divides by this any more.

# How an Elo gap becomes a points margin, and it is not one number.
#
# A single constant was fitted once on 26,567 games and looked fine on
# the season as a whole. Checked against captured market lines it was
# not fine at all: on games the market made a 20-point mismatch the
# model came in nearly eight points short, while matching the market on
# close ones. The first guess was that the Elo-to-points curve bends.
# It does not. Splitting the error by how far into the season a game
# falls showed the same -7 points in the opening weeks of all five
# seasons and roughly zero after Christmas, which is a different fault
# entirely: early-season ratings have not spread out yet, and a team
# nobody has seen play is carrying a placeholder rating rather than a
# real one.
#
# So the mapping is fitted against how many games the two sides have
# actually played this season - the thing that decides how much the
# ratings can be trusted - with two corrections that fall out of the
# same fit:
#
#   slope  how many Elo points make a point of margin, which is steep
#          early (24 Elo/pt) and flat once ratings are mature (28)
#   home   the ordinary home edge, worth 14 points in a team's first
#          games and nothing at all by February - early home games are
#          overwhelmingly bought cupcake fixtures, not neutral tests
#   newer  which side has played fewer games; the unrated visitor in a
#          November buy game is the single biggest source of the miss
#
# Fitted on 37,920 played games, 2021-2027, by least squares. Checked by
# holding out a season the fit never saw: on 2027 the margin error
# falls from 14.58 points to 12.55 (11.7 standard errors) and the bias
# from -6.60 to -0.75, while the worst band - games predicted 20-plus -
# goes from fifteen points short to under two. Straight-up accuracy
# does not suffer for it (0.7785 -> 0.7843), so this corrects the
# number without disturbing the pick.
#
# Re-derive with:  python3 mbb_games.py --fit-margin
MARGIN_FIT = [
    # played, under, elo->pts,   home,  newer
    (     0,     3, 0.045616, 12.278, 11.064),   # n=  6702  21.9 elo/pt
    (     3,     6, 0.049769,  3.150,  1.204),   # n=  3905  20.1 elo/pt
    (     6,    10, 0.050132, -0.162, -0.171),   # n=  4834  19.9 elo/pt
    (    10,    16, 0.045260, -0.517, -0.340),   # n=  6486  22.1 elo/pt
    (    16,  9999, 0.034725, -0.748,  0.276),   # n= 15993  28.8 elo/pt
]


def fit_margin(games, holdout=None):
    """Re-derive MARGIN_FIT, and check it on a season the fit never saw.

    Run this rather than trusting the numbers above. It prints a block
    ready to paste over the constant, and the held-out comparison that
    says whether it is worth pasting.
    """
    d, _, _, _, _ = run(games)
    d = d[d.margin.notna()].sort_values("date").reset_index(drop=True)
    seasons = sorted(d.season.unique())
    holdout = holdout or seasons[-1]

    # Rebuild games-played the same way run() counts it.
    cnt, he, ae, ex, cur = {}, [], [], [], None
    for r in d.itertuples():
        if r.season != cur:
            cnt, cur = {}, r.season
        h, a = cnt.get(r.home_id, 0), cnt.get(r.away_id, 0)
        he.append(h)
        ae.append(a)
        ex.append(min(h, a))
        cnt[r.home_id] = h + 1
        cnt[r.away_id] = a + 1
    d["hexp"], d["aexp"], d["exp"] = he, ae, ex
    d["elo_gap"] = [margin_inverse(m, p, n, hh, aa) for m, p, n, hh, aa
                    in zip(d.pred_margin, d["exp"], d.neutral, d.hexp, d.aexp)]

    def design(x):
        return np.c_[x.elo_gap.values,
                     (~x.neutral.values).astype(float),
                     np.sign(x.hexp.values - x.aexp.values).astype(float)]

    def fit_on(frame):
        out = []
        for lo, hi, *_ in MARGIN_FIT:
            m = (frame["exp"].values >= lo) & (frame["exp"].values < hi)
            if m.sum() < 200:
                out.append(None)
                continue
            c = np.linalg.lstsq(design(frame)[m], frame.margin.values[m],
                                rcond=None)[0]
            out.append((lo, hi, c[0], c[1], c[2], int(m.sum())))
        return out

    def predict(co, frame):
        D, ex_ = design(frame), frame["exp"].values
        out = np.zeros(len(frame))
        for row in co:
            if row is None:
                continue
            lo, hi, s, hc, nc = row[:5]
            m = (ex_ >= lo) & (ex_ < hi)
            out[m] = D[m] @ np.array([s, hc, nc])
        return out

    tr, te = d[d.season < holdout], d[d.season == holdout]
    if len(tr) > 500 and len(te) > 200:
        co = fit_on(tr)
        new, old = predict(co, te), te.elo_gap.values / PTS_PER_ELO
        print(f"\nHeld out {holdout} ({len(te)} games), fitted on the rest:")
        for nm, p in (("one constant", old), ("fitted", new)):
            print(f"  {nm:14} error {np.abs(p - te.margin).mean():7.3f} "
                  f"points   bias {(p - te.margin).mean():+6.3f}   "
                  f"straight up {((p > 0) == (te.margin > 0)).mean():.4f}")
        g = np.abs(old - te.margin) - np.abs(new - te.margin)
        print(f"  improvement {g.mean():+.3f} points, "
              f"{g.mean() / (g.std(ddof=1) / np.sqrt(len(g))):.1f} standard errors")

    print(f"\nFitted on all {len(d)} games, {seasons[0]}-{seasons[-1]}:\n")
    print("MARGIN_FIT = [")
    print("    # played, under, elo->pts,   home,  newer")
    for row in fit_on(d):
        if row is None:
            continue
        lo, hi, s, hc, nc, n = row
        print(f"    ({lo:6d}, {hi:5d}, {s:.6f}, {hc:6.3f}, {nc:6.3f}),"
              f"   # n={n:6d}  {1/s:.1f} elo/pt")
    print("]")
    return 0


def margin_inverse(m, played, neutral, home_exp, away_exp):
    """Recover the Elo gap from a predicted margin - fitting needs the
    gap, and run() only hands back the margin."""
    for lo, hi, slope, home_c, new_c in MARGIN_FIT:
        if lo <= played < hi:
            if not neutral:
                m -= home_c
            if home_exp != away_exp:
                m -= new_c * (1.0 if home_exp > away_exp else -1.0)
            return m / slope
    return m * PTS_PER_ELO


def margin_from(diff, played, neutral, home_exp, away_exp):
    """Elo gap -> points, given how much the ratings can be trusted."""
    for lo, hi, slope, home_c, new_c in MARGIN_FIT:
        if lo <= played < hi:
            m = diff * slope
            if not neutral:
                m += home_c
            if home_exp != away_exp:
                m += new_c * (1.0 if home_exp > away_exp else -1.0)
            return m
    return diff / PTS_PER_ELO
LG_PTS = 72.0           # points per team per game, Division I
OD_K = 0.06             # how fast scoring ratings chase recent form
TOTAL_TRUST = 1.0
# Tuned on 25,000 games: totals land at 13.55 points of error against
# 15.15 for a flat league average. Unlike football, trusting the ratings
# fully beats blending them - Division I tempo varies enough that the
# signal is strong rather than noisy.


def frame(x):
    return x.to_pandas() if hasattr(x, "to_pandas") else x


def win_prob(diff):
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def mov_multiplier(margin, elo_diff_winner):
    return np.log(abs(margin) + 1.0) * (2.2 / (elo_diff_winner * 0.001 + 2.2))


def load(seasons):
    frames = []
    for s in seasons:
        try:
            frames.append(frame(mbb.load_mbb_schedule(seasons=[s])))
        except Exception as e:
            print(f"  {s} unavailable ({type(e).__name__})")
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)

    keep = ["season", "season_type", "date", "neutral_site",
            "home_id", "home_location", "home_short_display_name",
            "home_abbreviation", "home_score",
            "away_id", "away_location", "away_short_display_name",
            "away_abbreviation", "away_score",
            "status_type_completed", "home_conference_id", "away_conference_id"]
    d = d[[c for c in keep if c in d.columns]].copy()
    d["d"] = pd.to_datetime(d.date, errors="coerce", utc=True)
    d = d.dropna(subset=["d"]).sort_values("d").reset_index(drop=True)
    for c in ("home_score", "away_score"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # Scheduled games carry 0-0 rather than a null, so a score is no
    # evidence a game happened - every future fixture looked played.
    # The status flag is the only reliable signal.
    if "status_type_completed" in d:
        d["played"] = d.status_type_completed.astype(bool)
    else:
        d["played"] = (d.home_score.notna() & d.away_score.notna()
                       & ((d.home_score > 0) | (d.away_score > 0)))
    d["neutral"] = d.get("neutral_site", False).astype(bool) \
        if "neutral_site" in d else False
    return d


def latest_lines():
    """Today's captured spreads and totals, if any.

    The opening numbers are worth showing beside the model's own, whether
    or not there is enough history for closing line value yet - the gap
    between the two is the whole point.
    """
    files = sorted(glob.glob("snapshots/cbb/*_open.json")) \
        + sorted(glob.glob("snapshots/cbb/*_close.json"))
    if not files:
        return {}, None
    newest = max(files, key=os.path.getmtime)
    try:
        d = json.load(open(newest))
    except Exception:
        return {}, None

    def k(away, home):
        n = lambda t: "".join(c for c in str(t).lower() if c.isalnum())
        return f"{n(away)}@{n(home)}"

    return ({k(g["away"], g["home"]): g for g in d.get("games", [])},
            {"phase": d.get("phase"), "at": d.get("captured_at"),
             "games": len(d.get("games", []))})


def match_line(lines, away, home):
    """Find the captured line for a game.

    Books and the schedule name teams differently ("St. Thomas (MN)
    Tommies" against "St Thomas"), and they do not always agree on which
    side is at home - neutral-site games get listed either way round. So
    match on the longest word of each name, try both orders, and say when
    the sides were reversed so the spread can be flipped to suit.

    Returns (line, reversed) or (None, False).
    """
    n = lambda t: "".join(c for c in str(t).lower() if c.isalnum())

    def token(t):
        ws = [w for w in str(t).replace(".", " ").replace("-", " ").split()
              if len(w) > 3]
        return n(max(ws, key=len)) if ws else n(t)

    ka, kh = n(away), n(home)
    if lines.get(f"{ka}@{kh}"):
        return lines[f"{ka}@{kh}"], False
    if lines.get(f"{kh}@{ka}"):
        return lines[f"{kh}@{ka}"], True

    ta, th = token(away), token(home)
    if not ta or not th:
        return None, False
    for key, g in lines.items():
        a, h = key.split("@")
        if ta in a and th in h:
            return g, False
        if th in a and ta in h:
            return g, True
    return None, False


def team_name(row, side):
    for c in (f"{side}_short_display_name", f"{side}_location",
              f"{side}_abbreviation"):
        v = row.get(c)
        if isinstance(v, str) and v:
            return v
    return str(row.get(f"{side}_id", "?"))


def run(games, k=K, home=HOME_EDGE, carry=CARRYOVER, ppe=PTS_PER_ELO):
    """Walk forward: every game predicted from what came before it only.

    Teams outside Division I never appear in the schedule file as rated
    sides, so an unknown opponent is treated as a weak generic team rather
    than an average one. Without that, beating a non-D1 side would look
    like beating an average D1 team and inflate everyone's rating.
    """
    elo, rows, prev = {}, [], None
    seen = set()
    # How many games each side has played this season. The margin
    # mapping needs it: a rating built from two games is not the same
    # instrument as one built from twenty.
    played_n = {}
    # Opponent-adjusted scoring. Tempo varies enormously in college
    # basketball - a grinding defensive side and a run-and-gun one are
    # barely playing the same game - so a single league-average total
    # makes every predicted score look alike.
    off, dfn = {}, {}

    for _, g in games.iterrows():
        if g.season != prev:
            elo = {t: START + carry * (r - START) for t, r in elo.items()}
            off = {t: carry * v for t, v in off.items()}
            dfn = {t: carry * v for t, v in dfn.items()}
            played_n = {}
            prev = g.season

        h, a = g.home_id, g.away_id
        h_known, a_known = h in seen, a in seen
        eh = elo.get(h, START if h_known else NON_D1)
        ea = elo.get(a, START if a_known else NON_D1)

        oh, dh = off.get(h, 0.0), dfn.get(h, 0.0)
        oa, da = off.get(a, 0.0), dfn.get(a, 0.0)
        edge = 0.0 if bool(g.neutral) else home
        diff = eh - ea + edge
        p_home = win_prob(diff)
        hn, an = played_n.get(h, 0), played_n.get(a, 0)
        pred_margin = margin_from(diff, min(hn, an), bool(g.neutral), hn, an)
        raw_total = 2 * LG_PTS + oh + da + oa + dh
        pred_total = TOTAL_TRUST * raw_total + (1 - TOTAL_TRUST) * 2 * LG_PTS

        if g.played:
            margin = g.home_score - g.away_score
            rows.append({
                "season": int(g.season), "date": g.d,
                "home": team_name(g, "home"), "away": team_name(g, "away"),
                "home_id": h, "away_id": a, "neutral": bool(g.neutral),
                "p_home": p_home, "pred_margin": pred_margin,
                "margin": margin, "home_won": int(margin > 0),
                "total": g.home_score + g.away_score,
                "pred_total": pred_total,
            })
            actual = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
            wdiff = diff if margin > 0 else -diff
            mult = mov_multiplier(margin, wdiff) if margin != 0 else 1.0
            shift = k * mult * (actual - p_home)
            elo[h] = eh + shift
            elo[a] = ea - shift
            # move scoring ratings toward what happened, opponent removed
            off[h] = oh + OD_K * ((g.home_score - da - LG_PTS) - oh)
            dfn[h] = dh + OD_K * ((g.away_score - oa - LG_PTS) - dh)
            off[a] = oa + OD_K * ((g.away_score - dh - LG_PTS) - oa)
            dfn[a] = da + OD_K * ((g.home_score - oh - LG_PTS) - da)
            seen.add(h)
            seen.add(a)
            played_n[h] = hn + 1
            played_n[a] = an + 1

    return pd.DataFrame(rows), elo, off, dfn, played_n


def evaluate(df, first):
    d = df[(df.season >= first) & (df.margin != 0)]
    if not len(d):
        return None
    acc = ((d.p_home > 0.5) == (d.home_won == 1)).mean()
    ll = -(d.home_won * np.log(d.p_home.clip(1e-9))
           + (1 - d.home_won) * np.log((1 - d.p_home).clip(1e-9))).mean()
    return {"n": len(d), "acc": acc, "logloss": ll,
            "mae": np.abs(d.pred_margin - d.margin).mean(),
            "home_base": (d.home_won == 1).mean()}


def season_results(df, season):
    d = df[(df.season == season) & (df.margin != 0)]
    if not len(d):
        return {"graded": 0}
    picked_home = d.p_home > 0.5
    right = picked_home == (d.home_won == 1)
    conf = d.p_home.where(picked_home, 1 - d.p_home)
    bands = []
    for lo, hi, lab in [(0.5, 0.6, "50-60%"), (0.6, 0.7, "60-70%"),
                        (0.7, 0.8, "70-80%"), (0.8, 0.9, "80-90%"),
                        (0.9, 1.01, "over 90%")]:
        m = (conf >= lo) & (conf < hi)
        if m.sum() >= 3:
            bands.append({"band": lab, "n": int(m.sum()),
                          "won": int(right[m].sum()),
                          "said": round(float(conf[m].mean()), 3),
                          "happened": round(float(right[m].mean()), 3)})
    return {
        "graded": int(len(d)), "won": int(right.sum()),
        "lost": int((~right).sum()),
        "win_pct": round(float(right.mean()), 4),
        "home_baseline": round(float((d.home_won == 1).mean()), 4),
        "margin_mae": round(float(np.abs(d.pred_margin - d.margin).mean()), 2),
        "bands": bands,
        "recent": [
            {"date": str(r.date.date()), "away": r.away, "home": r.home,
             "pick": r.home if r.p_home > 0.5 else r.away,
             "conf": round(float(max(r.p_home, 1 - r.p_home)), 3),
             "pred_margin": round(float(r.pred_margin), 1),
             "margin": int(r.margin),
             "won": bool((r.p_home > 0.5) == (r.margin > 0))}
            for _, r in d.sort_values("date", ascending=False).head(80).iterrows()
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+",
                    default=[2021, 2022, 2023, 2024, 2025, 2026, 2027])
    ap.add_argument("--skip-first", type=int, default=2)
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--fit-margin", action="store_true",
                    help="re-derive MARGIN_FIT and check it on a held-out "
                         "season; prints a block to paste over the constant")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    print(f"Loading {args.seasons[0]}-{args.seasons[-1]}...")
    games = load(args.seasons)
    if games.empty:
        print("No schedule data.")
        return 1
    print(f"  {len(games)} games, {games.played.sum()} played")
    first = args.seasons[0] + args.skip_first

    if args.tune:
        best = None
        print("\nSearching.\n")
        for k in [20, 26, 32, 40]:
            for home in [70, 85, 100]:
                for carry in [0.5, 0.65, 0.8]:
                    df, _, _, _, _ = run(games, k, home, carry)
                    r = evaluate(df, first)
                    if r and (best is None or r["logloss"] < best[0]["logloss"]):
                        best = (r, k, home, carry)
                        print(f"  K={k:<3} home={home:<4} carry={carry:<5} "
                              f"acc {r['acc']:.4f}  logloss {r['logloss']:.4f}  <-")
        r, k, home, carry = best
        print(f"\nBest: K={k}, HOME_EDGE={home}, CARRYOVER={carry}")
        return 0

    if args.fit_margin:
        return fit_margin(games)

    df, final, off, dfn, gp = run(games)
    r = evaluate(df, first)
    if not r:
        print("Nothing to score.")
        return 1

    print(f"\n{r['n']} games scored, {first}-{args.seasons[-1]}\n")
    print(f"  Model accuracy         {r['acc']:.3f}")
    print(f"  Always the home team   {r['home_base']:.3f}")
    print(f"  Log loss               {r['logloss']:.4f}")
    print(f"  Margin error           {r['mae']:.2f} points")
    dd = df[(df.season >= first) & (df.margin != 0)]
    flat = dd.total.mean()
    tm = float(np.abs(dd.pred_total - dd.total).mean())
    tf = float(np.abs(flat - dd.total).mean())
    gg = np.abs(flat - dd.total) - np.abs(dd.pred_total - dd.total)
    se = gg.std() / np.sqrt(len(gg))
    print(f"  Game total error       {tm:.2f}   flat average {tf:.2f}"
          f"   ({abs(gg.mean()/se):.1f} se better)")
    d = df[(df.season >= first) & (df.margin != 0)]
    correct = ((d.p_home > 0.5) == (d.home_won == 1)).astype(float)
    gap = correct - (d.home_won == 1).astype(float)
    se = gap.std() / np.sqrt(len(gap))
    print(f"\n  Over the home-team baseline: {gap.mean():+.3f} "
          f"({abs(gap.mean()/se):.1f} standard errors)")

    print("\nTop 15 ratings")
    names = {}
    for _, g in games.iterrows():
        names[g.home_id] = team_name(g, "home")
        names[g.away_id] = team_name(g, "away")
    for t, v in sorted(final.items(), key=lambda x: -x[1])[:15]:
        print(f"  {names.get(t, t):26} {v:7.1f}")

    # next slate
    season = args.seasons[-1]
    # Start from today, not from the earliest unplayed fixture. A single
    # abandoned exhibition from two days ago was never marked complete and
    # blocked the whole slate behind it - the model reported one game.
    now_et = pd.Timestamp.now(tz="America/New_York").normalize()
    todo = games[(games.season == season) & (~games.played)].copy()
    todo["et"] = todo.d.dt.tz_convert("America/New_York")
    todo = todo[todo.et.dt.normalize() >= now_et]
    nxt = []
    if len(todo):
        day = todo.et.dt.normalize().min()
        same = todo[todo.et.dt.normalize() == day]
        avg_total = float(d.total.mean())
        lines, line_meta = latest_lines()
        for _, g in same.iterrows():
            eh = final.get(g.home_id, START)
            ea = final.get(g.away_id, START)
            edge = 0.0 if bool(g.neutral) else HOME_EDGE
            diff = eh - ea + edge
            p = win_prob(diff)
            hn, an = gp.get(g.home_id, 0), gp.get(g.away_id, 0)
            m = margin_from(diff, min(hn, an), bool(g.neutral), hn, an)
            raw = (2 * LG_PTS + off.get(g.home_id, 0.0) + dfn.get(g.away_id, 0.0)
                   + off.get(g.away_id, 0.0) + dfn.get(g.home_id, 0.0))
            tot = TOTAL_TRUST * raw + (1 - TOTAL_TRUST) * 2 * LG_PTS
            mk, flipped = match_line(lines, team_name(g, "away"),
                                     team_name(g, "home"))
            mkt_home = None
            if mk and mk.get("spread_home") is not None:
                sp = float(mk["spread_home"])
                # the books listed the sides the other way round
                mkt_home = round(sp if flipped else -sp, 1)
            nxt.append({
                "date": str(day.date()), "neutral": bool(g.neutral),
                # the market's own number, where it was captured. A spread
                # is quoted as a handicap, so flip it to the same footing
                # as the model's margin.
                "mkt_margin": mkt_home,
                "mkt_total": (None if not mk or mk.get("total") is None
                              else round(float(mk["total"]), 1)),
                "mkt_books": (mk or {}).get("books"),
                "home": team_name(g, "home"), "away": team_name(g, "away"),
                "p_home": round(float(p), 4),
                "pred_margin": round(float(m), 2),
                "score_home": round((tot + m) / 2, 1),
                "score_away": round((tot - m) / 2, 1),
                "pred_total": round(float(tot), 1),
                "pick": team_name(g, "home") if p >= 0.5 else team_name(g, "away"),
                "confidence": round(float(max(p, 1 - p)), 4),
            })
        print(f"\n{day.date()}: {len(nxt)} games. Ten most confident:")
        for g in sorted(nxt, key=lambda x: -x["confidence"])[:10]:
            print(f"  {g['away'][:18]+' at '+g['home'][:18]:40} "
                  f"{g['pick'][:18]:20} {g['confidence']:>4.0%} "
                  f"{g['pred_margin']:>+6.1f}")

    if args.json:
        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "season": season,
            "backtest": {"games": int(r["n"]), "accuracy": round(float(r["acc"]), 4),
                         "total_mae": round(float(np.abs(
                             df[(df.season >= first) & (df.margin != 0)].pred_total
                             - df[(df.season >= first) & (df.margin != 0)].total).mean()), 2),
                         "home_baseline": round(float(r["home_base"]), 4),
                         "margin_mae": round(float(r["mae"]), 2),
                         "seasons": f"{first}-{args.seasons[-1]}"},
            "ratings": {names.get(t, str(t)): round(float(v), 1) for t, v in
                        sorted(final.items(), key=lambda x: -x[1])[:40]},
            "results": season_results(df, season),
            "lines": line_meta,
            "games": nxt,
        }
        json.dump(out, open("mbb_games.json", "w"), indent=1)
        # Archive before tomorrow overwrites it, so each day's picks can be
        # compared against where the line opened and closed.
        if nxt:
            os.makedirs("proj_history", exist_ok=True)
            json.dump(out, open(f"proj_history/mbb_{nxt[0]['date']}.json",
                                "w"), indent=1)
        print(f"\n  Wrote mbb_games.json ({len(nxt)} games)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
