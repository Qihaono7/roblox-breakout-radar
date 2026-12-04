#!/usr/bin/env python3
"""Roblox Breakout Radar — rank the next breakout among undervisited games.

Logistic regression (L2 lambda=2.0), 25 features, fixed coefficients fitted on
practice weeks p01-p12. Pure stdlib, deterministic, no network, no randomness.

Usage:
    python3 main.py                 # reads the single *.in file in
                                    # $MAKEFUN_INPUT_DIR (default /input),
                                    # writes /output/<id>.out
                                    # ($MAKEFUN_OUTPUT_DIR, default /output)
    python3 main.py <in> [out]      # explicit paths (local testing)

I/O contract: input JSON {"snapshot_date": ..., "games": [...]}; output JSON
{"ranked": [game ids]} — at most 10, each a game in this snapshot with
visits strictly < 25,000. Empty list is legal.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fixed model: logistic regression, L2 lambda=2.0, trained on p01-p12
# (2,325 eligible games, 68 breakouts). Coefficients embedded verbatim from
# analysis/coefficients-lam2.json. Do NOT re-fit or re-tune.
# ---------------------------------------------------------------------------
INTERCEPT = -6.313527080770834

# (w, mu, sd) per feature, in feat_vec order:
# 1 log1p(m3) 2 log1p(med7) 3 log1p(trim3) 4 slope 5 ts
# 6 log(g7) 7 log(g3) 8 log1p(sess) 9 log1p(favd_s*100) 10 log(days)
# 11 log1p(med7/max(1,need)) 12 log1p(fc30) 13 log1p(max(0,fc_need))
# 14 min(spike,8) 15 min(max_med7,30)/10 16 min(jump_last,10)
# 17 min(jump_prev,10) 18 post_ratio 19 up_frac 20 rises/6
# 21 old60 22 old90 23 young7 24 slope*log1p(med7) 25 slope*log1p(m3)
COEF = [
    (1.2611287147639703, 4.712228743890272, 1.5461124279882394),
    (0.3868639271808665, 4.084460925793641, 1.9268975857252753),
    (-0.8368625588540693, 4.463114070626214, 1.6335083086008626),
    (0.07371656572482681, 0.12352616154429859, 0.20431918363770768),
    (0.615193882098454, 0.021094897600386308, 0.09737921006276042),
    (0.38576163076923503, 0.6966718219098066, 1.2121405364701596),
    (1.2655050585606464, 0.08052308590162224, 0.375614694086601),
    (0.47497768629615433, 2.557691832527364, 0.557380543369241),
    (0.5069607390111406, 1.497334295051266, 0.3592195514209926),
    (0.25185511968361296, 3.5727746340272803, 1.5817431155028097),
    (-0.15070200674579717, 0.06086973906647199, 0.08812254312701545),
    (0.6714708342667783, 4.604568571770914, 2.3783428261095487),
    (0.3937096545198324, 0.16618175609686123, 0.307811276725557),
    (0.1630538582931427, 2.723914864358099, 2.018574030814267),
    (-0.9602331828598148, 0.26111765442112556, 0.4428124355697245),
    (-0.08045522435747245, 1.288458165590465, 1.640512962959617),
    (-0.1895825949220812, 1.17516677542049, 1.508023414108333),
    (0.05660834457709512, 0.7198612168583518, 0.2072421994100357),
    (0.09261602192725239, 0.39416282642089084, 0.39111391795013867),
    (0.38431734272634654, 0.4346236559139794, 0.1897070824260285),
    (-0.7663982765800879, 0.37333333333333335, 0.4836895239257903),
    (-0.4704936724949541, 0.32, 0.46647615158761896),
    (-0.5383213561557784, 0.16516129032258065, 0.37132605416475445),
    (-0.5300426332609756, 0.5401402283622099, 1.1864403431337438),
    (-0.09930281993348818, 0.7393409348384135, 1.2790658995887647),
]

# Week classification thresholds on median g7 (all games, incl. ineligible).
NONE_BELOW = 0.95
QUIET_BELOW = 1.03
NORMAL_BELOW = 1.15
# (cap, floor) per week type.
RULES = {"quiet": (3, 0.15), "normal": (7, 0.15), "viral": (10, 0.10)}

ELIGIBLE_VISITS = 25000


def med(a):
    """Median: middle element for odd n, mean of the two middles for even n."""
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def theil_sen(xs, ys):
    sl = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                sl.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return med(sl) if sl else 0.0


def game_features(g):
    """Port of analysis/analyze.py::game_features (authoritative)."""
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    fav = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0))
    days = int(g.get("days_since_release", 1))
    if days <= 0:
        days = 1

    last3 = d[-3:]
    last7 = d[-7:]
    prev7 = d[-14:-7] if n >= 14 else d[:max(0, n - 7)]
    m3 = sum(last3) / 3
    m7 = sum(last7) / 7
    p7 = sum(prev7) / len(prev7) if prev7 else 0.0
    med7 = med(last7)
    med3 = med(last3)
    trim3 = (sum(last3) - max(last3)) / 2 if len(last3) == 3 else m3

    xs = list(range(n))
    ys = [math.log1p(v) for v in d]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0

    nz = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0]
    ts = theil_sen([i for i, _ in nz], [y for _, y in nz]) if len(nz) >= 3 else slope

    g7 = (m7 + 10) / (p7 + 10)
    g3 = (m3 + 10) / (m7 + 10)
    mxd = max(d)
    mean_all = sum(d) / n
    spike = mxd / mean_all if mean_all > 0 else 0.0

    peak_idx = d.index(mxd)
    post = d[peak_idx + 1:] if peak_idx < n - 1 else []
    post_ratio = (sum(post) / len(post) / mxd) if post and mxd > 0 else 1.0

    p7med = med(prev7) if prev7 else 0.0
    up_frac = sum(1 for v in last7 if v > p7med) / 7 if p7med > 0 else 0.0
    rises = sum(1 for i in range(1, min(7, len(last7))) if last7[i] > last7[i - 1])

    need = (100000.0 - visits) / 30.0
    favd_s = (fav + 50) / (visits + 2500)

    max_med7 = mxd / med7 if med7 > 0 else 0.0
    prev6 = d[-7:-1]
    jump_last = d[-1] / med(prev6) if prev6 and med(prev6) > 0 else 0.0
    prev6b = d[-8:-2] if n >= 8 else d[:-2]
    jump_prev = d[-2] / med(prev6b) if prev6b and med(prev6b) > 0 else 0.0

    s = min(max(slope, 0.0), 0.25)
    lvl = med7
    tot = 0.0
    for t in range(1, 31):
        lvl *= math.exp(s * math.exp(-(t - 1) / 10.0))
        tot += lvl
    fc30 = tot / 30.0
    fc_need = fc30 / max(1.0, need)

    old60 = 1.0 if days > 60 else 0.0
    old90 = 1.0 if days > 90 else 0.0
    young7 = 1.0 if days <= 7 else 0.0

    return {
        "m3": m3, "med7": med7, "trim3": trim3, "slope": slope, "ts": ts,
        "g7": g7, "g3": g3, "sess": sess, "favd_s": favd_s, "days": days,
        "need": need, "fc30": fc30, "fc_need": fc_need, "spike": spike,
        "max_med7": max_med7, "jump_last": jump_last, "jump_prev": jump_prev,
        "post_ratio": post_ratio, "up_frac": up_frac, "rises": rises,
        "old60": old60, "old90": old90, "young7": young7,
    }


def feat_vec(f):
    """Port of analysis/analyze.py::feat_vec — order must match COEF."""
    return [
        math.log1p(f["m3"]),
        math.log1p(f["med7"]),
        math.log1p(f["trim3"]),
        f["slope"],
        f["ts"],
        math.log(f["g7"]),
        math.log(f["g3"]),
        math.log1p(f["sess"]),
        math.log1p(f["favd_s"] * 100),
        math.log(f["days"]),
        math.log1p(f["med7"] / max(1.0, f["need"])),
        math.log1p(f["fc30"]),
        math.log1p(max(0.0, f["fc_need"])),
        min(f["spike"], 8.0),
        min(f["max_med7"], 30.0) / 10.0,
        min(f["jump_last"], 10.0),
        min(f["jump_prev"], 10.0),
        f["post_ratio"],
        f["up_frac"],
        f["rises"] / 6.0,
        f["old60"],
        f["old90"],
        f["young7"],
        f["slope"] * math.log1p(f["med7"]),
        f["slope"] * math.log1p(f["m3"]),
    ]


def predict_prob(f):
    x = feat_vec(f)
    z = INTERCEPT
    for xi, (w, mu, sd) in zip(x, COEF):
        z += w * (xi - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def week_g7(g):
    """Per-game 7-day growth ratio, used for the week classification."""
    d = g["daily_visits"]
    m7 = sum(d[-7:]) / 7
    if len(d) >= 14:
        p7 = sum(d[-14:-7]) / 7
    else:
        p7 = sum(d[:7]) / 7
    return (m7 + 10) / (p7 + 10)


def classify_week(games):
    """Median g7 over ALL games (incl. ineligible), upper-median index as in
    the calibration (analyze.py load_cases: sorted list, element n//2)."""
    allg7 = sorted(week_g7(g) for g in games)
    med_g7 = allg7[len(allg7) // 2] if allg7 else 0.0
    if med_g7 < NONE_BELOW:
        return "none"
    if med_g7 < QUIET_BELOW:
        return "quiet"
    if med_g7 < NORMAL_BELOW:
        return "normal"
    return "viral"


def rank(snapshot):
    games = snapshot["games"]
    week = classify_week(games)
    if week == "none":
        return []
    cap, floor = RULES[week]
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        scored.append((predict_prob(game_features(g)), str(g["id"])))
    # Probability descending; id ascending as the deterministic tie-break.
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = []
    for p, gid in scored:
        if p < floor or len(picks) >= cap:
            break
        picks.append(gid)
    return picks


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
        out_path = argv[2] if len(argv) >= 3 else None
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if len(names) != 1:
            sys.stderr.write(
                "expected exactly one *.in file in %s, found %d\n" % (in_dir, len(names))
            )
            return 2
        in_path = os.path.join(in_dir, names[0])
        out_path = None
    if out_path is None:
        case_id = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(
            os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), case_id + ".out"
        )

    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)

    picks = rank(snapshot)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
