[![make.fun](https://make.fun/badge.svg?repo=undervisited-radar-20261204&ref=hhk4ynvx)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
(Forecasting, $500, 15 paid places).

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON from
`/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 eligible game
ids (<25,000 visits), likeliest breakout first — to `/output/<id>.out`.

## Method

A logistic model fitted offline on the kit's 12 practice snapshots scores
each eligible game from its 14-day daily-visits shape: recent level,
log-linear growth, spike vs smoothness, favorites share, session length,
age, distance to 100k visits, and a new-launch term for games with ≤5
nonzero days. The platform's own drift (median last-week / first-week
daily visits of the established ≥25k games) identifies the week kind:
below 0.89 the week is a no-breakout week and the correct answer is the
empty list (which scores full points in those weeks);
a viral week takes 10 picks, a normal week 5, a quiet week 3 — extra picks
past the expected breakout count only dilute the score.

## Local results (kit checker, bar 0.4)

| case | score | | case | score | | case | score |
|---|---|---|---|---|---|---|---|
| ex1 | 1.0000 ✓ | | p05 | 0.6992 ✓ | | p09 | 0.8630 ✓ |
| p01 | 0.0000 ✗ | | p06 | 0.6730 ✓ | | p10 | 1.0000 ✓ |
| p02 | 0.4693 ✓ | | p07 | 0.6253 ✓ | | p11 | 1.0000 ✓ |
| p03 | 0.7039 ✓ | | p08 | 0.9337 ✓ | | p12 | 1.0000 ✓ |
| p04 | 0.6992 ✓ | | | | | | |

12/13 cases pass, mean score 0.744. The simple baselines (top last-day
visits, top total visits) score 0.064 / 0.046 and pass 0/12. Leave-one-case-out
validation of the same model: mean 0.695, 11/12 practice cases pass.
Runtime is ~0.05 s per snapshot (cap 2 s), deterministic — two runs write
byte-identical output.

## Run locally

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
```

To grade one practice case by hand:

```sh
mkdir -p /tmp/in /tmp/out
cp <kit>/examples/input/p07.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/p07.in <kit>/examples/reference/p07.out /tmp/out/p07.out
```

## License

MIT — see `LICENSE`.
