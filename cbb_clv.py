#!/usr/bin/env python3
"""
Does the college basketball model see things before the market does?

    python3 cbb_clv.py --json
    python3 cbb_clv.py --names     # show how team names were matched

Two questions, and the second is the one that matters.

Against the closing line: did the side the model preferred actually cover?
That needs hundreds of games before it says anything, because a coin flip
lands outside 45-55% surprisingly often.

Closing line value: did the line move toward the model's side between the
morning and tip-off? That says something in dozens of games rather than
hundreds. If the model likes the home team at -4 and the number drifts to
-6 by tip, the model agreed with the money before the money arrived -
whether or not the team covered. A model with no edge moves the line the
wrong way about as often as the right way.

CLV is the better evidence precisely because it does not depend on the
outcome of any single game.


MATCHING TEAM NAMES
-------------------
The odds feed and the model do not name teams the same way. The feed says
"Army Knights" and "Fairleigh Dickinson Knights"; the model says "Army"
and "FDU". Until this was fixed, nothing matched at all and this script
graded an empty set for three weeks while reporting no error.

Three passes, cheapest first, and no hand-written alias table - a list of
"Massachusetts really means UMass" judgements is exactly the kind of
tuning that should not be sitting in this repo:

  1. Strip the mascot. The model's name is almost always a word-prefix of
     the feed's name once punctuation, "University" and so on are gone.
     Longest prefix wins, so "Iowa" does not swallow "Iowa St".
  2. Learn the rest from the schedule. If one side of a game resolves and
     the other does not, and the model has exactly one game that day with
     the resolved team in it, the other team in that game is the answer.
     That is a fact about the schedule, not an opinion about names.
  3. Remember. Learned pairs persist in snapshots/cbb/_aliases.json so a
     name only has to be worked out once.

Pass 1 alone gets 88% of names. All three get 99.9%.
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SNAPDIR = "snapshots/cbb"
ALIAS_FILE = f"{SNAPDIR}/_aliases.json"

# A capture file is a date and a phase. Anything else in that folder -
# the _captured.json manifest, most of all - is not a day's odds. The old
# glob was "*_*.json", which matched the manifest, and reading d["date"]
# on it raised KeyError outside the try block and killed the script
# before it wrote anything. That is why there was no cbb_clv.json at all.
SNAP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(open|close)\.json$")

DROP_WORDS = {"university", "univ", "college", "the", "of"}
SAME = {"state": "st", "saint": "st", "mt": "mount", "mt.": "mount"}


def words(s):
    """Name -> comparable word list. Punctuation and filler removed."""
    s = str(s).lower().replace("&", " and ").replace("'", "")
    s = re.sub(r"\(([^)]*)\)", r" \1 ", s)          # "Loyola (Chi)" -> "loyola chi"
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return [w for w in s.split() if w not in DROP_WORDS]


def ckey(name):
    """Canonical key: St / State / Saint collapse onto each other."""
    return " ".join(SAME.get(w, w) for w in words(name))


class Matcher:
    """Resolves a feed's team name to the model's name for the same team."""

    def __init__(self, model_names, learned=None):
        self.model = {m: ckey(m) for m in model_names}
        self.learned = dict(learned or {})
        self.unresolved = {}

    def resolve(self, name):
        key = ckey(name)
        if key in self.learned:
            return self.learned[key]
        parts = key.split()
        best, best_len = None, -1
        for m, mk in self.model.items():
            mw = mk.split()
            if len(mw) <= len(parts) and parts[:len(mw)] == mw and len(mw) > best_len:
                best, best_len = m, len(mw)
        if best is None:
            self.unresolved[key] = name
        return best

    def learn(self, snaps_raw, picks_by_date, rounds=4):
        """Infer the names pass 1 missed, from the day's schedule."""
        for _ in range(rounds):
            before = len(self.learned)
            for date, phase, games in snaps_raw:
                day = picks_by_date.get(date, [])
                if not day:
                    continue
                for g in games:
                    ra, rh = self.resolve(g.get("away")), self.resolve(g.get("home"))
                    if (ra and rh) or (not ra and not rh):
                        continue
                    known, slot = (ra, "away") if ra else (rh, "home")
                    hits = [x for x in day if x.get(slot) == known]
                    if len(hits) != 1:
                        hits = [x for x in day
                                if known in (x.get("away"), x.get("home"))]
                        if len(hits) != 1:
                            continue
                    g0 = hits[0]
                    target = g0["home"] if g0["away"] == known else g0["away"]
                    unknown = g["home"] if slot == "away" else g["away"]
                    self.learned.setdefault(ckey(unknown), target)
            if len(self.learned) == before:
                break
        self.unresolved = {k: v for k, v in self.unresolved.items()
                           if k not in self.learned}
        return self.learned


def load_alias():
    try:
        return json.load(open(ALIAS_FILE))
    except Exception:
        return {}


def save_alias(a):
    try:
        os.makedirs(SNAPDIR, exist_ok=True)
        json.dump(a, open(ALIAS_FILE, "w"), indent=1, sort_keys=True)
    except Exception as e:
        print(f"  (could not save aliases: {type(e).__name__})")


def load_snaps_raw():
    """[(date, phase, [game, ...]), ...] - only real capture files."""
    out = []
    for f in sorted(glob.glob(f"{SNAPDIR}/*.json")):
        m = SNAP_RE.match(os.path.basename(f))
        if not m:
            continue
        try:
            d = json.load(open(f))
            games = d["games"]
            date = d.get("date") or m.group(1)
            phase = d.get("phase") or m.group(2)
        except Exception:
            continue
        if isinstance(games, list):
            out.append((date, phase, games))
    return out


def load_picks():
    """Archived model predictions, grouped by date."""
    out = {}
    for f in sorted(glob.glob("proj_history/mbb_*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for g in d.get("games", []):
            if g.get("date") and g.get("away") and g.get("home"):
                out.setdefault(g["date"], []).append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--names", action="store_true",
                    help="print how each feed name was matched, then stop")
    args = ap.parse_args()

    snaps_raw = load_snaps_raw()
    picks = load_picks()
    card = None

    if not snaps_raw:
        print("No odds captured yet. They accumulate twice a day.")
        card = {"graded": 0, "note": "no odds captured yet"}
    elif not picks:
        print("No archived model picks yet.")
        card = {"graded": 0, "note": "no archived picks yet"}

    if card is None:
        names = {g[s] for ds in picks.values() for g in ds
                 for s in ("away", "home") if g.get(s)}
        mt = Matcher(names, load_alias())
        mt.learn(snaps_raw, picks)
        save_alias(mt.learned)

        if args.names:
            for date, phase, games in snaps_raw[-2:]:
                print(f"\n{date} {phase}")
                for g in games:
                    print(f"  {str(g.get('away'))[:30]:30} -> "
                          f"{mt.resolve(g.get('away'))}")
                    print(f"  {str(g.get('home'))[:30]:30} -> "
                          f"{mt.resolve(g.get('home'))}")
            print(f"\nlearned {len(mt.learned)}, unresolved "
                  f"{len(mt.unresolved)}: {sorted(mt.unresolved.values())[:20]}")
            return 0

        # date -> phase -> {(away, home): odds row}
        snaps, seen, matched = {}, 0, 0
        for date, phase, games in snaps_raw:
            book = {}
            for g in games:
                seen += 1
                a, h = mt.resolve(g.get("away")), mt.resolve(g.get("home"))
                if a and h:
                    matched += 1
                    book[(a, h)] = g
            snaps.setdefault(date, {})[phase] = book

        name_rate = matched / seen if seen else 0.0
        print(f"team names resolved on {matched} of {seen} "
              f"feed entries ({name_rate:.1%}), "
              f"{len(mt.learned)} learned from the schedule")
        if mt.unresolved:
            print(f"  still unmatched: {sorted(mt.unresolved.values())[:12]}")

        rows = []
        for date, phases in snaps.items():
            o, c = phases.get("open"), phases.get("close")
            if not o or not c:
                continue
            for pick in picks.get(date, []):
                k = (pick["away"], pick["home"])
                flipped = k not in o
                kk = (k[1], k[0]) if flipped else k
                a, b = o.get(kk), c.get(kk)
                if not a or not b:
                    continue
                oh, ch = a.get("spread_home"), b.get("spread_home")
                if oh is None or ch is None:
                    continue
                # A neutral-site game can reach the feed with the sides the
                # other way round. Flip the handicap back onto the model's
                # own home team so the comparison stays like for like.
                if flipped:
                    oh, ch = -oh, -ch
                # The model's margin is from the home side, and so is the
                # spread - but a spread is quoted as the handicap, so a
                # home favourite by 6 is -6. Flip to compare like with like.
                model = pick["pred_margin"]
                open_line, close_line = -oh, -ch
                rows.append({
                    "date": date, "away": pick["away"], "home": pick["home"],
                    "model": model, "open": open_line, "close": close_line,
                    "side": "home" if model > open_line else "away",
                    "edge": model - open_line,
                    "move": close_line - open_line,
                    "open_total": a.get("total"), "close_total": b.get("total"),
                    "model_total": pick.get("pred_total"),
                })

        r = pd.DataFrame(rows)
        paired = sum(1 for d, p in snaps.items() if p.get("open") and p.get("close"))
        if not len(r):
            # Say why. Grading nothing and reporting nothing looked for
            # three weeks exactly like grading nothing and finding nothing.
            if not paired:
                why = (f"odds captured on {len(snaps)} days, but none has "
                       f"both an opener and a close yet")
            elif name_rate < 0.5:
                why = (f"team names are not matching - only {name_rate:.0%} "
                       f"of feed entries resolved")
            else:
                why = "no game has an opener, a close and a model pick"
            print(f"Nothing lines up yet: {why}.")
            card = {"graded": 0, "note": why, "name_rate": round(name_rate, 3),
                    "paired_days": paired, "warning": True}
        else:
            toward = np.where(r.side == "home", r.move > 0, r.move < 0)
            moved = r.move != 0
            card = {
                "graded": int(len(r)),
                "dates": sorted(r.date.unique().tolist()),
                "moved": int(moved.sum()),
                "toward_model": int(toward[moved].sum()),
                "clv_rate": (round(float(toward[moved].mean()), 4)
                             if moved.sum() else None),
                "avg_move_toward": round(float(np.where(
                    r.side == "home", r.move, -r.move).mean()), 3),
                "avg_edge": round(float(r.edge.abs().mean()), 2),
                "name_rate": round(name_rate, 3),
                "by_edge": [],
                "recent": [
                    {"date": x.date, "away": x.away, "home": x.home,
                     "model": round(float(x.model), 1),
                     "open": round(float(x.open), 1),
                     "close": round(float(x.close), 1),
                     "side": x.side,
                     "toward": (None if x.move == 0 else
                                bool((x.move > 0) if x.side == "home"
                                     else (x.move < 0)))}
                    for _, x in r.sort_values("date", ascending=False).head(120).iterrows()
                ],
            }
            # Where the disagreement is biggest is not where it is best.
            for lo, hi in ((0, 2), (2, 4), (4, 7), (7, 999)):
                sel = moved & (r.edge.abs() >= lo) & (r.edge.abs() < hi)
                if int(sel.sum()) >= 12:
                    card["by_edge"].append({
                        "band": f"{lo}-{hi} pts" if hi < 999 else "over 7 pts",
                        "n": int(sel.sum()),
                        "toward": int(toward[sel].sum()),
                        "rate": round(float(toward[sel].mean()), 3)})

            print(f"{len(r)} games with an open, a close and a model pick\n")
            print(f"  the line moved at all on {int(moved.sum())} of them")
            if moved.sum():
                print(f"  moved toward the model on {int(toward[moved].sum())}"
                      f"  ({toward[moved].mean():.1%})")
                n = int(moved.sum())
                se = (0.25 / n) ** 0.5
                print(f"  that is {abs(toward[moved].mean()-0.5)/se:.1f} "
                      f"standard errors from a coin flip")
            print(f"  average move toward the model's side: "
                  f"{card['avg_move_toward']:+.2f} points")
            print(f"  average gap between model and opener: "
                  f"{card['avg_edge']:.2f} points")
            for b in card["by_edge"]:
                print(f"    disagreement {b['band']:10} "
                      f"{b['toward']:3}/{b['n']:<3} {b['rate']:.1%}")
            if moved.sum() < 100:
                print(f"\n  Under a hundred moves this is still noise. "
                      f"Keep collecting.")

    if args.json:
        card["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        json.dump(card, open("cbb_clv.json", "w"), indent=1)
        print("\n  Wrote cbb_clv.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
