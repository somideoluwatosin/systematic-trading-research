"""Run every strategy on every symbol and save trades + a results table."""
import json
import os

import pandas as pd

import engine as E
import strategies as S

OUT = str(E.ROOT / "results")
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "A_creator_a_structure": lambda s: S.strategy_a(s, need=2),
    "A_creator_a_structure_loose": lambda s: S.strategy_a(s, need=1),
    "B_creator_b_weekly_range": lambda s: S.strategy_b(s, trend_filter=True),
    "B_creator_b_weekly_range_nofilter": lambda s: S.strategy_b(s, trend_filter=False),
    "C_trendline_break_h1": lambda s: S.strategy_c(s, "h1"),
    "C_trendline_break_h4": lambda s: S.strategy_c(s, "h4"),
    "C_trendline_break_h1_3touch": lambda s: S.strategy_c(s, "h1", min_touches=1),
    "D_ema50_day": S.strategy_d_day,
    "D_ema50_swing": S.strategy_d_swing,
}
SYMBOLS = ["GBPUSD", "XAUUSD", "EURUSD"]
SPLIT = pd.Timestamp("2019-01-01")

rows = []
for name, fn in RUNS.items():
    for sym in SYMBOLS:
        t = fn(sym)
        t.to_csv(f"{OUT}/{name}_{sym}.csv", index=False)
        full = E.metrics(t)
        a = E.metrics(t[t.entry_time < SPLIT]) if not t.empty else {}
        b = E.metrics(t[t.entry_time >= SPLIT]) if not t.empty else {}
        rows.append({"strategy": name, "symbol": sym, **full,
                     "pf_2013_18": a.get("profit_factor"), "pf_2019_22": b.get("profit_factor"),
                     "avgR_2013_18": a.get("avg_R"), "avgR_2019_22": b.get("avg_R")})
        print(name, sym, full, flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/summary.csv", index=False)
bh = {s: E.buy_hold(s, pd.Timestamp("2013-01-01"), pd.Timestamp("2022-03-04")) for s in SYMBOLS}
json.dump(bh, open(f"{OUT}/buy_hold.json", "w"))
print("buy & hold CAGR %:", bh)
