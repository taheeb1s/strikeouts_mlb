#!/usr/bin/env python3
"""
Feeds The Book - the paper betting ledger artifact.

    python3 book_sync.py --slate            -> writes slate.json
    python3 book_sync.py --grade open.json  -> writes settled.json

Two jobs, deliberately kept apart so one failing does not take the other
down with it.

--slate reads the model files from the repository and writes the list of
selections the ledger offers. Every selection carries a key saying how to
find it again in a box score: a dated fixture for a game, a player id and
a stat for a prop. Without that key a settled bet is only a sentence, and
nothing can grade it afterwards.

--grade takes the ledger's open bets, looks up what actually happened and
says won, lost or push for each. It reports what it could not settle just
as plainly as what it could, because a grader that quietly skips half the
book is worse than no grader at all.

Everything is read from the nflverse and sportsdataverse data releases on
GitHub rather than from a live scoreboard, so this runs anywhere that can
reach GitHub. Those releases lag live play by up to a day, which is why
this is built to run in the morning against the night before.
"""

import argparse
import io
import json
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone

REPO = "https://raw.githubusercontent.com/taheeb1s/strikeouts_mlb/main"

# A prop's stat name here maps to the column that carries it.
NBA_STAT = {
    "points": "points",
    "rebounds": "rebounds",
    "assists": "assists",
    "three_point_field_goals_made": "three_point_field_goals_made",
    "pra": None,            # summed below
}
NHL_STAT = {"shots": "shots_on_goal", "goals": "goals"}


def _norm_player(s):
    """A player name reduced to something two feeds can agree on."""
    s = str(s or "").lower().replace(".", "").replace("'", "").replace("-", " ")
    parts = [w for w in s.split()
             if w not in ("jr", "sr", "ii", "iii", "iv", "v")]
    return " ".join(parts)


def fetch(name):
    req = urllib.request.Request(f"{REPO}/{name}",
                                 headers={"User-Agent": "book-sync/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode("utf-8"))


def try_fetch(name):
    try:
        return fetch(name)
    except Exception as e:
        print(f"  {name}: unavailable ({type(e).__name__})")
        return None


# ---------------------------------------------------------------------------
# Building the slate
# ---------------------------------------------------------------------------
def source_age_hours(d):
    """How old the model files are, in hours. None if it cannot tell."""
    stamp = (d or {}).get("generated_at")
    if not stamp:
        return None
    try:
        t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - t).total_seconds() / 3600.0
    except Exception:
        return None


def build_slate(max_age_hours=20.0):
    """Build the slate, but refuse to build it from stale model files.

    The daily workflow and the job that calls this are on separate
    schedules, and the workflow's window is wide because GitHub drops
    runs. So this can easily be called before the morning rebuild has
    happened - and then it would quietly publish yesterday's games over
    a good slate, which is exactly what it did on 23 December. Check how
    old the source is and stop rather than go backwards.
    """
    out = {"built": date.today().isoformat(), "markets": [], "residuals": {}}

    def add(sport, market, label, sel, proj, prob, extra, key):
        out["markets"].append({
            "s": sport, "m": market, "l": label, "sel": sel,
            "p": round(proj, 2) if proj is not None else None,
            "q": round(prob, 4) if prob is not None else None,
            "x": extra, "k": key})

    # Both sides of a game, not just the one the model likes.
    #
    # The model's confidence in its pick implies the other team's chance
    # too, and that side is worth posting: an underdog the model gives 22%
    # is a bet at better than +355, and that is where a price is most
    # often wrong. The row says which side the model is actually on.
    def both_sides(sport, lg, g, extra, key_extra):
        pick, conf = g.get("pick"), g.get("confidence")
        if not pick or conf is None:
            return
        other = g["away"] if pick == g["home"] else g["home"]
        pm = g.get("pred_margin")
        for team, q in ((pick, conf), (other, 1.0 - conf)):
            # pred_margin is the home side's. Read it from whichever team
            # the row is for, so +6 always means "wins by about six".
            margin = (pm if pm is None or team == g["home"] else -pm)
            add(sport, "Moneyline", f"{g['away']} at {g['home']}", team,
                margin, q,
                (extra + " · " if extra else "")
                + ("model's pick" if team == pick else "against the model"),
                {"t": "game", "lg": lg, "home": g["home"], "away": g["away"],
                 "side": team, **key_extra})

    mb = try_fetch("mbb_games.json")
    age = source_age_hours(mb)
    if age is not None and age > max_age_hours:
        print(f"  The model files are {age:.1f} hours old, which is older "
              f"than the {max_age_hours:.0f} hour limit.")
        print(f"  Generated {mb.get('generated_at')}. The daily workflow has "
              f"not rebuilt them yet.")
        print("  Refusing to build: a stale slate published over a good one "
              "is worse than no refresh at all.")
        return 2
    if age is not None:
        print(f"  model files are {age:.1f} hours old")
    if mb:
        for g in mb.get("games", []):
            both_sides("CBB", "mbb", g,
                       f"market {g['mkt_margin']:+.1f}"
                       if g.get("mkt_margin") is not None else "",
                       {"date": g["date"]})

    for fname, sport, lg in (("nfl_games.json", "NFL", "nfl"),
                             ("cfb_games.json", "CFB", "cfb")):
        d = try_fetch(fname)
        if not d:
            continue
        for g in d.get("games", []):
            both_sides(sport, lg, g, "",
                       {"season": g.get("season"), "week": g.get("week")})

    # NBA props are projections, not overs and unders.
    #
    # The model used to post a line of its own - floor(projection) + 0.5 -
    # and a probability beside it. That probability measured where the
    # decimal fell, nothing more: three players as different as Anthony
    # Davis and a deep bench guard all came out at 67.7% on the same
    # market. What the model actually produces is a number. The line comes
    # from whatever your book is posting, and the ledger works out the
    # probability against that line from the residual table below.
    nb = try_fetch("nba_model.json")
    if nb:
        blend_w = (nb.get("blend") or {}).get("weight")
        if blend_w:
            out["blend_w"] = blend_w
        names = {"points": "Points", "rebounds": "Rebounds", "assists": "Assists",
                 "threes": "Threes", "pra": "P+R+A"}
        stat = {"points": "points", "rebounds": "rebounds", "assists": "assists",
                "threes": "three_point_field_goals_made", "pra": "pra"}
        floor = {"pra": 15, "points": 8, "rebounds": 3, "assists": 2, "threes": 1}
        if nb.get("residuals"):
            for k, nm in names.items():
                if nb["residuals"].get(k):
                    out["residuals"][f"nba:{k}"] = nb["residuals"][k]
        for p in nb.get("players", []):
            who = (f"{p['team']} "
                   f"{'vs' if p.get('home') else 'at'} {p['opponent']}")
            for k, nm in names.items():
                proj = p.get(k)
                # A book posts props on players who matter. Without a floor
                # this offered lines on deep bench minutes.
                if proj is None or proj < floor.get(k, 1):
                    continue
                tbl = (nb.get("residuals") or {}).get(k)
                hits = (p.get("hits") or {}).get(k) or []
                c = call_for(tbl, proj, 1, hits, p.get("gp", 0), blend_w)
                if c is None:
                    continue
                n, q = c
                add("NBA", nm, f"{p['player']} · {who}", f"{n}+", proj, q,
                    f"projection {proj:g}",
                    {"t": "prop", "lg": "nba", "date": nb.get("date"),
                     "pid": p.get("athlete_id"), "stat": stat[k],
                     "proj": proj, "resid": f"nba:{k}", "step": 1,
                     "hits": hits, "gp": p.get("gp", 0),
                     "line": n - 0.5, "side": "over"})
            if p.get("p_first"):
                add("NBA", "First point", who, "Yes", None, p["p_first"], "",
                    {"t": "first", "lg": "nba", "date": nb.get("date"),
                     "pid": p.get("athlete_id")})

    hk = try_fetch("nhl_model.json")
    if hk:
        if hk.get("residuals"):
            out["residuals"]["nhl:shots"] = hk["residuals"]
        for p in hk.get("players", []):
            who = (f"{p['team']} "
                   f"{'vs' if p.get('home') else 'at'} {p['opponent']}")
            # Same as the NBA markets: a projection, priced against the
            # line your book is posting rather than one the model made up.
            if p.get("proj") is not None:
                c = call_for(hk.get("residuals"), p["proj"])
                if c is None:
                    continue
                n, q = c
                add("NHL", "Shots on goal", f"{p['player']} · {who}", f"{n}+",
                    p.get("proj"), q, f"projection {p['proj']:g}",
                    {"t": "prop", "lg": "nhl", "date": hk.get("date"),
                     "pid": p.get("player_id"), "stat": "shots",
                     "proj": p["proj"], "resid": "nhl:shots", "step": 1,
                     "line": n - 0.5, "side": "over"})
            if p.get("p_goal"):
                add("NHL", "Anytime goal", who, "Yes", None, p["p_goal"], "",
                    {"t": "atleast", "lg": "nhl", "date": hk.get("date"),
                     "pid": p.get("player_id"), "stat": "goals", "line": 0.5})

    td = try_fetch("td_model.json")
    if td:
        for p in td.get("players", []):
            who = f"{p['player']} ({p['pos']}, {p['team']} vs {p['opponent']})"
            for prob, nm, line in ((p.get("p_any"), "Anytime TD", 0.5),
                                   (p.get("p_two"), "2+ TD", 1.5)):
                if prob:
                    add("NFL", nm, who, "Yes", None, prob, "",
                        {"t": "atleast", "lg": "nfl", "season": td.get("season"),
                         "week": td.get("week"), "pid": p.get("player_id"),
                         "stat": "tds", "line": line})

    sk = try_fetch("skill_model.json")
    if sk:
        for k, v in (sk.get("residuals") or {}).items():
            if v:
                out["residuals"][f"nfl:{k}"] = v
        for p in sk.get("players", []):
            who = (f"{p['player']} · {p.get('position','')} "
                   f"{p['team']} vs {p.get('opponent','')}")
            step = 1 if p["market"] == "carries" else 5
            c = call_for((sk.get("residuals") or {}).get(p["market"]),
                         p.get("proj"), step)
            if c is None:
                continue
            n, q = c
            add("NFL", p.get("label", p["market"]), who, f"{n}+",
                p.get("proj"), q,
                f"projection {p.get('proj'):g} · season avg {p.get('season_avg')}",
                {"t": "prop", "lg": "nfl", "season": sk.get("season"),
                 "week": sk.get("week"), "pid": p.get("player_id"),
                 "stat": p["market"], "proj": p.get("proj"),
                 "resid": f"nfl:{p['market']}", "step": step,
                 "line": n - 0.5, "side": "over"})

    rc = try_fetch("receptions_proj.json")
    if rc:
        if rc.get("residuals"):
            out["residuals"]["nfl:receptions"] = rc["residuals"]
        for p in rc.get("players", []):
            who = (f"{p['player']} · {p.get('pos','')} "
                   f"{p['team']} vs {p.get('opponent','')}")
            c = call_for(rc.get("residuals"), p.get("proj"))
            if c is None:
                continue
            n, q = c
            add("NFL", "Receptions", who, f"{n}+", p.get("proj"), q,
                f"projection {p.get('proj'):g} · season avg "
                f"{p.get('season_avg')}",
                {"t": "prop", "lg": "nfl", "season": rc.get("season"),
                 "week": rc.get("week"), "player": p.get("player"),
                 "stat": "receptions", "proj": p.get("proj"),
                 "resid": "nfl:receptions", "step": 1,
                 "line": n - 0.5, "side": "over"})

    qb = try_fetch("qb_model.json")
    if qb:
        trust = qb.get("trusted_band") or [0.0, 1.0]
        for k in (qb.get("residuals") or {}):
            out["residuals"][f"nfl:{k}"] = qb["residuals"][k]
            # Quarterbacks give about 700 training rows against tens of
            # thousands for the NBA markets, and the tails show it: on a
            # held-out season the 5-15% band came in at 20%. Carry the
            # range that survived the check so the book can say when a
            # price is standing on thin data.
            out.setdefault("trust", {})[f"nfl:{k}"] = trust
        for p in qb.get("players", []):
            who = f"{p['player']} ({p['team']} vs {p['opponent']})"
            for k, nm, step in (("completions", "Completions", 1),
                                ("passing_yards", "Passing yards", 25)):
                tbl = (qb.get("residuals") or {}).get(k)
                c = call_for(tbl, p[k], step)
                if c is None:
                    continue
                n, q = c
                add("NFL", nm, who, f"{n}+", p[k], q,
                    f"projection {p[k]:g}",
                    {"t": "prop", "lg": "nfl", "season": qb.get("season"),
                     "week": qb.get("week"), "pid": p.get("player_id"),
                     "stat": k, "proj": p[k], "resid": f"nfl:{k}",
                     "step": step, "line": n - 0.5, "side": "over"})

    json.dump(out, open("slate.json", "w"), separators=(",", ":"))
    n = len(out["markets"])
    print(f"\n  slate.json: {n} selections, every one with a grading key")
    return 0 if n else 1


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
def norm(name):
    """School names differ in punctuation between sources: Hawai'i and
    Hawaii, St. and St, N Orleans and New Orleans."""
    out = []
    for ch in str(name).lower():
        if ch.isalnum():
            out.append(ch)
    t = "".join(out)
    for a, b in (("saint", "st"), ("state", "st"), ("university", ""),
                 ("newor", "nor")):
        t = t.replace(a, b)
    return t


def _bands(table):
    """Residual tables come in two shapes. Normalise to [(lo, hi, resid)].

    The NBA and NHL models publish {"edges": [...], "resid": [[...], ...]},
    where the edges cut the projection range into one more band than there
    are edges. skill_model publishes a list of {"lo", "hi", "resid"}
    already. Both say the same thing.
    """
    if not table:
        return []
    if isinstance(table, dict) and "edges" in table:
        edges, resid = table.get("edges") or [], table.get("resid") or []
        out, lo = [], float("-inf")
        for i, r in enumerate(resid):
            hi = edges[i] if i < len(edges) else float("inf")
            out.append((lo, hi, r))
            lo = hi
        return out
    if isinstance(table, list):
        return [(b.get("lo", float("-inf")), b.get("hi", float("inf")),
                 b.get("resid") or []) for b in table if isinstance(b, dict)]
    return []


def blended(q, hits, gp, n, w):
    """The model's probability pulled toward what the player has done.

    The residual table is built on past seasons, so it is a year stale,
    and on a held-out half-season it ran nearly four points too confident.
    The player's own hit rate this season is almost unbiased but noisy.
    Shrinking one toward the other beats both.
    """
    if q is None or not w or not gp or gp < 3:
        return q
    if not hits or n < 1 or n > len(hits):
        return q
    return (hits[n - 1] + w * q) / (gp + w)


def call_for(table, proj, step=1, hits=None, gp=0, w=None):
    """The highest whole number the model still makes more likely than not.

    A counting stat reads as "3+", not as a half-point line and a decimal.
    The residual table says how wrong this market tends to be at this
    projection size, so the threshold and its probability are both
    measured rather than assumed.
    """
    bands = _bands(table)
    if not bands or proj is None:
        return None
    # A table whose bands collapsed cannot price anything. It happens on
    # low-count stats: threes projections cluster so hard that the quantile
    # cut produced duplicate edges and bands holding a single value. The
    # numbers that come out of such a table look confident and mean
    # nothing, so no call is offered at all.
    if any(len(b[2]) < 20 for b in bands):
        return None
    r = bands[-1][2]
    for lo, hi, res in bands:
        if lo < proj <= hi:
            r = res
            break
    # Judge the band this projection actually lands in, not the whole
    # table. A collapsed band elsewhere - low-count stats leave them -
    # says nothing about this one, and killing the whole market for it
    # threw away every three-point line on the slate.
    if not r or len(r) < 20:
        return None
    n = int(proj // step) * step + step * 2
    # "0+ rushing yards" is not a bet. A call has to clear one whole step.
    while n >= step:
        need = n - 0.5 - proj
        q = sum(1 for x in r if x > need) / len(r)
        q = blended(q, hits, gp, n, w)
        if q >= 0.5:
            return n, round(q, 4)
        n -= step
    return None


def over_under(actual, line, side):
    """A line ending .5 cannot push; a whole number can."""
    if actual == line:
        return "push"
    hit = actual > line
    return "won" if (hit if side == "over" else not hit) else "lost"


class Results:
    """Loads a league's results once, on first use, and not before."""

    def __init__(self):
        self._cache = {}

    def _load(self, key, fn):
        if key not in self._cache:
            try:
                self._cache[key] = fn()
            except Exception as e:
                print(f"  could not load {key}: {type(e).__name__}: {str(e)[:120]}")
                self._cache[key] = None
        return self._cache[key]

    def nba_box(self, season):
        def go():
            import sportsdataverse.nba as nba
            d = nba.load_nba_player_boxscore(seasons=[season])
            return d.to_pandas() if hasattr(d, "to_pandas") else d
        return self._load(f"nba{season}", go)

    def nhl_box(self, season):
        def go():
            import sportsdataverse.nhl as nhl
            d = nhl.load_nhl_player_boxscore(seasons=[season])
            return d.to_pandas() if hasattr(d, "to_pandas") else d
        return self._load(f"nhl{season}", go)

    def mbb_sched(self, season):
        def go():
            import sportsdataverse.mbb as mbb
            d = mbb.load_mbb_schedule(seasons=[season])
            return d.to_pandas() if hasattr(d, "to_pandas") else d
        return self._load(f"mbb{season}", go)

    def nfl_sched(self, season):
        def go():
            import nflreadpy as nfl
            return nfl.load_schedules(seasons=[season]).to_pandas()
        return self._load(f"nflsched{season}", go)

    def nfl_stats(self, season):
        def go():
            import nflreadpy as nfl
            return nfl.load_player_stats(seasons=[season]).to_pandas()
        return self._load(f"nflstats{season}", go)


def season_of(datestr):
    """Basketball and hockey seasons are labelled by the year they end."""
    y, m, _ = (int(x) for x in datestr.split("-"))
    return y + 1 if m >= 8 else y


def grade_one(k, R):
    """-> (result, why). result is None when it cannot be settled yet."""
    if not k:
        return None, "written by hand, nothing to look up"
    t, lg = k.get("t"), k.get("lg")

    # ---- games ------------------------------------------------------------
    if t == "game":
        if lg == "mbb":
            s = R.mbb_sched(season_of(k["date"]))
            if s is None:
                return None, "schedule unavailable"
            # home_name is the MASCOT - "Rainbow Warriors", "Ramblers" -
            # while the model stores the school. home_location carries the
            # school. Matching on the wrong one silently finds nothing,
            # which is exactly how the closing-line grader managed to
            # report zero for three weeks.
            day = s[s["game_date"].astype(str).str[:10] == k["date"]]
            d = day[(day.home_location.map(norm) == norm(k["home"]))
                    & (day.away_location.map(norm) == norm(k["away"]))]
            if not len(d):
                return None, "fixture not found"
            g = d.iloc[0]
            if not bool(g.get("status_type_completed")):
                return None, "not finished"
            hs, as_ = g.home_score, g.away_score
        else:
            s = R.nfl_sched(k["season"]) if lg == "nfl" else None
            if s is None:
                return None, f"{lg} results not wired up"
            d = s[(s.week == k["week"]) & (s.home_team == k["home"])
                  & (s.away_team == k["away"])]
            if not len(d):
                return None, "fixture not found"
            g = d.iloc[0]
            if g.home_score is None or str(g.home_score) == "nan":
                return None, "not finished"
            hs, as_ = g.home_score, g.away_score
        if hs == as_:
            return "push", "tied"
        winner = k["home"] if hs > as_ else k["away"]
        return ("won" if winner == k["side"] else "lost",
                f"{k['away']} {int(as_)} at {k['home']} {int(hs)}")

    # ---- player lines -----------------------------------------------------
    if t in ("prop", "atleast", "first"):
        if k.get("pid") is None and not k.get("player"):
            return None, "no player id or name stored"

        if lg == "nba":
            b = R.nba_box(season_of(k["date"]))
            if b is None:
                return None, "box scores unavailable"
            day = b[b.game_date.astype(str).str[:10] == k["date"]]
            d = day[day.athlete_id.astype(str) == str(k["pid"])]
            if not len(d):
                # If the night was played and this player has no line in it,
                # he did not play. A book voids that rather than settling it,
                # and leaving it open forever would be worse than either.
                if len(day):
                    return "push", "did not play, treated as void"
                return None, "that night is not in the data yet"
            row = d.iloc[0]
            if t == "first":
                return None, "first scorer is not in the box score"
            actual = (float(row.points) + float(row.rebounds) + float(row.assists)
                      if k["stat"] == "pra" else float(row[k["stat"]]))

        elif lg == "nhl":
            b = R.nhl_box(season_of(k["date"]))
            if b is None:
                return None, "box scores unavailable"
            day = b[b.game_date.astype(str).str[:10] == k["date"]]
            d = day[day.player_id.astype(str) == str(k["pid"])]
            if not len(d):
                if len(day):
                    return "push", "did not play, treated as void"
                return None, "that night is not in the data yet"
            actual = float(d.iloc[0][NHL_STAT.get(k["stat"], k["stat"])])

        elif lg == "nfl":
            st = R.nfl_stats(k["season"])
            if st is None:
                return None, "player stats unavailable"
            wk = st[st.week == k["week"]]
            if k.get("pid") is not None:
                d = wk[wk.player_id.astype(str) == str(k["pid"])]
            else:
                # The receptions file publishes names, not ids. Both sides
                # come from the same nflverse feed, so the names agree -
                # but strip punctuation and suffixes anyway, because every
                # name match in this project that was trusted raw has
                # eventually broken on one.
                want = _norm_player(k.get("player", ""))
                d = wk[wk.player_display_name.map(_norm_player) == want]
            if not len(d):
                if len(wk):
                    return "push", "did not play, treated as void"
                return None, "that week is not in the data yet"
            row = d.iloc[0]
            if k["stat"] == "tds":
                actual = float(row.get("rushing_tds", 0) or 0) + \
                         float(row.get("receiving_tds", 0) or 0)
            else:
                actual = float(row.get(k["stat"], 0) or 0)
        else:
            return None, f"unknown league {lg}"

        side = k.get("side", "over")
        res = over_under(actual, float(k["line"]), side)
        return res, f"{actual:g} against {k['line']:g}"

    return None, f"unknown bet type {t}"


def grade(path):
    try:
        bets = json.load(open(path))
    except Exception as e:
        print(f"could not read {path}: {e}")
        return 1
    if isinstance(bets, dict):
        bets = bets.get("bets", [])

    R = Results()
    out, done, skipped = [], 0, 0
    for b in bets:
        legs = b.get("legs", [])
        verdicts = []
        for l in legs:
            res, why = grade_one(l.get("k"), R)
            verdicts.append((res, why, l.get("sel")))

        if any(v[0] is None for v in verdicts):
            skipped += 1
            why = next(v[1] for v in verdicts if v[0] is None)
            print(f"  [open]   {b.get('id')}: {why}")
            continue

        # A parlay needs every leg; one loser sinks it, a push drops out.
        if any(v[0] == "lost" for v in verdicts):
            result = "lost"
        elif all(v[0] == "push" for v in verdicts):
            result = "push"
        else:
            result = "won"
        out.append({"id": b.get("id"), "result": result,
                    "detail": "; ".join(f"{v[2]}: {v[1]}" for v in verdicts)})
        done += 1
        print(f"  [{result:5}] {b.get('id')}: "
              + "; ".join(f"{v[2]} — {v[1]}" for v in verdicts))

    json.dump({"graded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "settled": out}, open("settled.json", "w"), indent=1)
    print(f"\n  settled {done}, still open {skipped} -> settled.json")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slate", action="store_true")
    ap.add_argument("--max-age-hours", type=float, default=20.0,
                    help="refuse to build a slate from files older than this")
    ap.add_argument("--grade", metavar="OPEN_JSON")
    a = ap.parse_args()
    if a.slate:
        return build_slate(a.max_age_hours)
    if a.grade:
        return grade(a.grade)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
