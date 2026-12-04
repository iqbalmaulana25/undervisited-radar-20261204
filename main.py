#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure stdlib, deterministic, no network, no randomness.

Method (fitted offline on the kit's 12 practice snapshots, leave-one-case-out
validated): a logistic model scores each eligible game (<25,000 visits) from
its 14-day daily-visits shape -- recent level, log-linear growth, spike vs
smoothness, favorites share, session length, age, and how far it still is
from 100k -- plus a new-launch term for games with <=5 nonzero days.
The platform's own drift (median last-week / first-week daily visits of the
established >=25k games) tells the week kind: below 0.89 the week is a
no-breakout week and the answer is the empty list (worth full points there);
a viral week (drift >= 1.10) takes 10 picks, a normal week 5, a quiet week 3,
because extra picks past the expected breakout count only dilute the score.

Practice results with the kit checker (bar 0.4): mean score 0.722, 11/12
cases passed (leave-one-case-out: 0.695, 11/12). The simple baselines
(top last-day visits, top total visits) score 0.064 / 0.046 and pass 0/12.
Runtime is ~0.05 s per snapshot, far under the 2 s cap.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 practice snapshots (L2 lambda=0.1,
# selected by leave-one-case-out over a lambda grid; refit 2026-12-05).
# Each FEATURES row is (feature name, fitted weight, training mean,
# training std): scores standardise every raw feature as (x - mean) / std
# before applying its weight, so the weights below are only meaningful
# together with the mean/std pair on the same row.
INTERCEPT = -6.607467759044265
FEATURES = (
    # name,        weight,                mean,                std
    ("log_m3",     0.9899848030663821,   4.7122287438902815,   1.5461124279882392),
    ("sl7",       -2.897759801078906,    0.17914760628792875,  0.41473859260118584),
    ("sl14",       1.690093186351881,    0.12352616154429845,  0.20431918363770776),
    ("log_spike", -2.139517222722819,    0.6744063608410241,   0.8259668682359966),
    ("log_fav",    0.671637172435653,   -2.9894564177723604,   0.5262923477725426),
    ("sess",       0.3032602470493882,   13.898709677419355,   7.74813570720197),
    ("log_days",  -0.47348137571755516,  3.5727746340272715,   1.581743115502804),
    ("log_need",  -0.022162247257040843, 11.446982157075965,   0.07147674885333802),
    ("m3_m7",     -1.3068582551166468,   0.0874060365020947,   0.3996490241253835),
    ("sd7",       -1.4121864741010601,   0.5009297539219196,   0.6422506268360232),
    ("log_lvl7",  -0.20909352936799622,  4.7202946317117025,   1.6767502142891049),
    ("sl_nz",      0.15944664722519586,  0.01598563820026616,  0.10017538114709998),
    ("nz",         0.3010498181467924,   11.931612903225806,   4.027759934096771),
    ("log_days_to_target", -1.0473050489372269, 6.76521032047309, 1.6219018898674151),
    ("last_m3",    0.667656208578439,    0.01528732345106628,  0.30497774705449904),
    ("log_m3_x_m3m7", 3.1855125384712193, 0.5586061972418164,  2.2271002890661755),
    ("sd14",      -1.965612196148456,    0.6275055100231377,   0.6786995669211073),
    ("is_new",     0.9336230866580938,   0.14365591397849461,  0.3507404914712557),
    ("log_m3_x_new", 2.215277238671891,  0.8021005036311081,   2.004489813927356),
    ("sd_nz",      1.5947661877635984,   0.32251351050844984,  0.2712822677140788),
)

# Week-kind cutoffs from the practice snapshots (established-game drift):
# no-breakout weeks 0.84-0.87, quiet 0.92-0.97, normal 1.00-1.03, viral 1.20-1.25.
TREND_NONE = 0.89
TREND_VIRAL = 1.10
TREND_NORMAL = 0.99
K_QUIET = 3
K_NORMAL = 5
K_VIRAL = 10
TARGET = 100000
ELIGIBLE_BELOW = 25000


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def loglin(days):
    """Least-squares fit of log(v+1) against day index.

    Returns (slope per day, fitted level at the last day, residual sd).
    """
    n = len(days)
    if n == 0:
        return 0.0, 0.0, 0.0
    ys = [math.log(v + 1.0) for v in days]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    slope = num / den if den else 0.0
    inter = my - slope * mx
    level = math.exp(inter + slope * (n - 1)) - 1.0
    ss = 0.0
    for i, y in enumerate(ys):
        r = y - (inter + slope * i)
        ss += r * r
    sd = math.sqrt(ss / max(n - 2, 1))
    return slope, max(level, 0.0), sd


def game_features(g):
    d = [float(v) for v in g.get("daily_visits") or []]
    if not d:
        d = [0.0]
    n = len(d)
    last7 = d[-7:]
    last3 = d[-3:]
    m7 = sum(last7) / len(last7)
    m3 = sum(last3) / len(last3)
    sl14, _lvl14, sd14 = loglin(d)
    sl7, lvl7, sd7 = loglin(last7)
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    if len(nz_idx) >= 2:
        xs = [float(i) for i in nz_idx]
        ys = [math.log(d[i] + 1.0) for i in nz_idx]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = 0.0
        den = 0.0
        for x, y in zip(xs, ys):
            dx = x - mx
            num += dx * (y - my)
            den += dx * dx
        sl_nz = num / den if den else 0.0
        sd_nz = math.sqrt(sum((y - my) ** 2 for y in ys) / len(ys))
    else:
        sl_nz = 0.0
        sd_nz = 0.0
    med = median(d)
    mxd = max(d)
    log_spike = math.log(mxd / med) if med > 0 else 0.0
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0) / visits if visits > 0 else 0.0
    need = max(TARGET - visits, 1.0)
    nz = float(len(nz_idx))
    is_new = 1.0 if nz <= 5 else 0.0
    log_m3 = math.log(m3 + 1.0)
    m3_m7 = math.log((m3 + 1.0) / (m7 + 1.0))
    return {
        "log_m3": log_m3,
        "sl7": sl7,
        "sl14": sl14,
        "log_spike": log_spike,
        "log_fav": math.log(fav + 0.005),
        "sess": float(g.get("avg_session_min") or 0.0),
        "log_days": math.log(max(float(g.get("days_since_release") or 1), 1.0)),
        "log_need": math.log(need),
        "m3_m7": m3_m7,
        "sd7": sd7,
        "log_lvl7": math.log(lvl7 + 1.0),
        "sl_nz": sl_nz,
        "nz": nz,
        "log_days_to_target": math.log(need / max(m3, 1.0)),
        "last_m3": math.log((d[-1] + 1.0) / (m3 + 1.0)),
        "log_m3_x_m3m7": log_m3 * m3_m7,
        "sd14": sd14,
        "is_new": is_new,
        "log_m3_x_new": log_m3 if is_new else 0.0,
        "sd_nz": sd_nz,
    }


def score_game(feats):
    z = INTERCEPT
    for name, w, mu, sd in FEATURES:
        z += w * (feats[name] - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_trend(games):
    """Median last-week / first-week daily-visits ratio of established games."""
    ratios = []
    for g in games:
        try:
            if float(g.get("visits") or 0) < ELIGIBLE_BELOW:
                continue
            d = g.get("daily_visits") or []
            if len(d) < 14:
                continue
            first = sum(d[:7]) / 7.0
            last = sum(d[-7:]) / 7.0
            if first > 0:
                ratios.append(last / first)
        except (TypeError, ValueError):
            continue
    if not ratios:
        return 1.0
    return median(ratios)


def rank_snapshot(snap):
    games = snap.get("games") or []
    trend = platform_trend(games)
    if trend < TREND_NONE:
        return []
    if trend >= TREND_VIRAL:
        k = K_VIRAL
    elif trend >= TREND_NORMAL:
        k = K_NORMAL
    else:
        k = K_QUIET
    scored = []
    for g in games:
        try:
            visits = float(g.get("visits"))
        except (TypeError, ValueError):
            continue
        if not (visits < ELIGIBLE_BELOW):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        feats = game_features(g)
        scored.append((score_game(feats), gid))
    # Highest probability first; id breaks ties so output is byte-deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _s, gid in scored[:k]]


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        # Also accept an explicit input file: python3 main.py /input/p01.in
        in_dir = os.path.dirname(argv[1]) or in_dir
    try:
        names = sorted(
            n for n in os.listdir(in_dir) if n.endswith(".in")
        )
    except Exception:
        return 0
    if not names:
        return 0
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        return 0
    # One run normally mounts a single case, but answer every file present
    # so a batch mount still gets a complete, deterministic output per case.
    for name in names:
        case_id = name[:-3]
        ranked = []
        try:
            in_path = os.path.join(in_dir, name)
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            ranked = rank_snapshot(snap)
        except Exception:
            # Any malformed input still yields a valid (empty) answer.
            ranked = []
        try:
            out_path = os.path.join(out_dir, case_id + ".out")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}) + "\n")
        except Exception:
            continue
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
