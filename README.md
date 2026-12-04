# Roblox Breakout Radar

Rank the next breakout among undervisited Roblox games — a single-file,
pure-stdlib Python bot for the make.fun competition
**Undervisited Radar: Rank the Next Roblox Breakout**.

## What it does

Given a snapshot of Roblox games (each with 14 days of daily visits, total
visits, favorites, average session length, and age), it outputs up to 10 game
ids most likely to reach 100,000 visits within 30 days — among games currently
under 25,000 visits.

## The model

- **25-feature logistic regression** (L2 λ=2.0), trained on practice weeks
  p01–p12 (2,325 eligible games, 68 breakouts). Coefficients are embedded as
  literals in `main.py`; the model is fixed, never re-fitted at runtime.
- Features capture level (`log1p` of recent means/medians), trend (OLS slope
  and Theil–Sen slope of `log1p` daily visits), growth ratios, spike/jump
  behaviour, post-peak decay, a damped-trend 30-day forecast, and game age.
- **Week classification** from the median 7-day growth ratio over all games
  in the snapshot: no-breakout week → output `[]`; quiet week → at most 3
  picks, probability floor 0.15; normal week → at most 7 picks, floor 0.15;
  viral week → at most 10 picks, floor 0.10.

## How to run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths (local testing)
```

Pure Python 3 standard library only — no numpy, no network, no randomness.
Deterministic: two runs on the same input are byte-identical. Runtime is far
under the 2 s limit (about 0.1 s on a ~340-game snapshot including
interpreter start).

## Practice scores (official checker, bar 0.4 unless noted)

| case | score | result |
| ---- | ----- | ------ |
| ex1  | 1.000 | pass (bar 1) |
| p01  | 0.000 | fail — known hard week, accepted |
| p02  | 0.469 | pass |
| p03  | 0.765 | pass |
| p04  | 0.555 | pass |
| p05  | 0.645 | pass |
| p06  | 0.602 | pass |
| p07  | 0.646 | pass |
| p08  | 0.936 | pass |
| p09  | 0.693 | pass |
| p10  | 1.000 | pass |
| p11  | 1.000 | pass |
| p12  | 1.000 | pass |

Local grade (`grade-local`): **92/100** (ex1 4 + p01–p12 88; only p01 fails).

## License

MIT — see `LICENSE`.
