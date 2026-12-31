"""Round 2: unseen data (OANDA demo download), decided in advance on 22 Nov 2026.

Pass mark for paper trading: strict Strategy A profit factor above 1.3 on Mar 2022 - Nov 2026.
"""
import numpy as np
import pandas as pd

import engine as E
import strategies as S
import strategies_creator_c as J

E.SOURCE["name"] = "oanda"
OUT = str(E.ROOT / "results")
UNSEEN = pd.Timestamp("2022-03-05")
MARKETS = ["GBPUSD", "XAUUSD", "EURUSD", "GBPJPY", "AUDUSD", "USDJPY", "NAS100", "US30"]


def stats(t, sym):
    if t.empty:
        return {"trades": 0}
    m = E.metrics(t)
    risk = t.risk_pips * E.PIP[sym]
    g = t.R + E.COST[sym] / risk
    m["gross_pf"] = round(g[g > 0].sum() / -g[g < 0].sum(), 2)
    m["t_stat"] = round(t.R.mean() / (t.R.std() / np.sqrt(len(t))), 2) if len(t) > 2 else np.nan
    return m


rows, pooled = [], {}
runs = {
    "A_strict_2R": lambda s: S.strategy_a(s, need=2),
    "A_strict_next": lambda s: S.strategy_a(s, need=2, target="next"),
}
for name, fn in runs.items():
    for sym in MARKETS:
        t = fn(sym)
        if t.empty:
            t = pd.DataFrame(columns=["entry_time", "exit_time", "R", "risk_pips"])
        t.to_csv(f"{OUT}/oanda_{name}_{sym}.csv", index=False)
        u = t[pd.to_datetime(t.entry_time) >= UNSEEN]
        if not u.empty:
            pooled.setdefault(name, []).append(u.assign(sym=sym))
        rows.append({"test": name, "market": sym, "period": "unseen 2022-26", **stats(u, sym)})
        print(rows[-1], flush=True)

for name, fn in {"J1_zones": J.creator_c_zones,
                 "J2_breakout_m5": lambda s: J.creator_c_london_breakout(s, "m5")}.items():
    for sym in ["NAS100", "US30"]:
        t = fn(sym)
        t.to_csv(f"{OUT}/oanda_{name}_{sym}.csv", index=False)
        for label, part in (("2019-22", t[t.entry_time < UNSEEN]), ("unseen 2022-26", t[t.entry_time >= UNSEEN])):
            rows.append({"test": name, "market": sym, "period": label, **stats(part, sym)})
            print(rows[-1], flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/round2_summary.csv", index=False)

print("\nPOOLED unseen (all 8 markets):")
for name, parts in pooled.items():
    p = pd.concat(parts)
    wins, losses = p.loc[p.R > 0, "R"].sum(), -p.loc[p.R < 0, "R"].sum()
    se = p.R.std() / np.sqrt(len(p))
    print(f"  {name}: {len(p)} trades, PF {wins / losses:.2f}, avg R {p.R.mean():+.3f}, t-stat {p.R.mean() / se:+.2f}, "
          f"win rate {(p.R > 0).mean() * 100:.1f}%")
    by_year = p.groupby(p.entry_time.dt.year).R.agg(["count", "sum"])
    print("   R by year:", by_year["sum"].round(1).to_dict(), "trades:", by_year["count"].to_dict())

bh = {}
for sym in MARKETS:
    d = E.load(sym, "d1")
    d = d[d.time >= UNSEEN]
    yrs = (d.time.iloc[-1] - d.time.iloc[0]).days / 365.25
    bh[sym] = round(((d.close.iloc[-1] / d.close.iloc[0]) ** (1 / yrs) - 1) * 100, 1)
print("\nBuy & hold CAGR % (unseen period):", bh)
