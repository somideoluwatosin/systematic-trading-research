"""Evidence-based trend-following tests, rules fixed in the plan doc at 10:30 on 22 Nov 2026.

T1 12-month time-series momentum (monthly), T2 Donchian 55/20 breakout with 2xATR stop (1% risk),
T3 50/200-day moving-average trend. 8 markets as one portfolio. Spreads + 3%/yr overnight financing.
No lookahead: positions use information up to the previous day's close.
"""
import numpy as np
import pandas as pd

import engine as E

E.SOURCE["name"] = "oanda"
MARKETS = ["GBPUSD", "EURUSD", "GBPJPY", "AUDUSD", "USDJPY", "XAUUSD", "NAS100", "US30"]
TARGET_VOL = 0.10
FIN = 0.03          # yearly overnight financing on notional
MAX_W = 2.0         # cap per-market exposure (x equity)
SPLIT = pd.Timestamp("2022-03-05")


def daily():
    closes, opens, highs, lows = {}, {}, {}, {}
    for m in MARKETS:
        d = E.load(m, "d1")
        d["day"] = d["time"].dt.normalize()
        d = d.groupby("day").last()
        closes[m], opens[m], highs[m], lows[m] = d.close, d.open, d.high, d.low
    c = pd.DataFrame(closes).sort_index().ffill()
    return c, pd.DataFrame(opens).reindex(c.index), pd.DataFrame(highs).reindex(c.index), pd.DataFrame(lows).reindex(c.index)


def run_weights(c: pd.DataFrame, w: pd.DataFrame) -> pd.Series:
    """Daily portfolio returns from target weights decided at close t-1."""
    r = c.pct_change().fillna(0)
    w = w.clip(-MAX_W, MAX_W).fillna(0)
    held = w.shift(1).fillna(0)
    gross = (held * r).sum(axis=1)
    cost_frac = pd.Series({m: E.COST[m] for m in MARKETS}) / c   # spread as a fraction of price
    turnover_cost = (w.diff().abs().fillna(w.abs()) * cost_frac).sum(axis=1).shift(1).fillna(0)
    financing = held.abs().sum(axis=1) * FIN / 252
    return gross - turnover_cost - financing


def vol_scale(c):
    vol = c.pct_change().rolling(60).std() * np.sqrt(252)
    return (TARGET_VOL / np.sqrt(len(MARKETS))) / vol


def t1_momentum(c):
    month_end = c.groupby(c.index.to_period("M")).tail(1).index
    sig = np.sign(c / c.shift(252) - 1)
    w = (sig * vol_scale(c)).loc[month_end].reindex(c.index).ffill()
    w[c.shift(252).isna()] = 0
    return run_weights(c, w)


def t3_ma(c):
    sig = np.sign(c.rolling(50).mean() - c.rolling(200).mean())
    w = sig * vol_scale(c)
    w[c.rolling(200).mean().isna()] = 0
    return run_weights(c, w)


def t2_donchian(c, o, h, l):
    """Trade list in R per market (1% risk each), then compounded as one portfolio."""
    trades = []
    for m in MARKETS:
        cc, oo, hh, ll = c[m].values, o[m].values, h[m].values, l[m].values
        idx = c.index
        tr = np.maximum(hh - ll, np.maximum(abs(hh - np.roll(cc, 1)), abs(ll - np.roll(cc, 1))))
        atr = pd.Series(tr).rolling(20).mean().values
        hi55 = pd.Series(hh).rolling(55).max().shift(1).values
        lo55 = pd.Series(ll).rolling(55).min().shift(1).values
        hi20 = pd.Series(hh).rolling(20).max().shift(1).values
        lo20 = pd.Series(ll).rolling(20).min().shift(1).values
        pos, i = None, 60
        while i < len(cc) - 1:
            if pos is None:
                if np.isnan(atr[i]) or np.isnan(oo[i + 1]):
                    i += 1
                    continue
                d = 1 if cc[i] > hi55[i] else (-1 if cc[i] < lo55[i] else 0)
                if d:
                    entry = oo[i + 1]
                    risk = 2 * atr[i]
                    pos = {"d": d, "entry": entry, "stop": entry - d * risk, "risk": risk, "i0": i + 1}
                    i += 1
                    continue
            else:
                j = i
                d = pos["d"]
                exit_px = None
                if (d == 1 and ll[j] <= pos["stop"]) or (d == -1 and hh[j] >= pos["stop"]):
                    exit_px = min(oo[j], pos["stop"]) if d == 1 else max(oo[j], pos["stop"])
                elif (d == 1 and cc[j] < lo20[j]) or (d == -1 and cc[j] > hi20[j]):
                    exit_px = oo[j + 1]
                    j += 1
                if exit_px is not None:
                    days = (idx[j] - idx[pos["i0"]]).days
                    fin_R = FIN * days / 365 * pos["entry"] / pos["risk"]
                    R = ((exit_px - pos["entry"]) * d - E.COST[m]) / pos["risk"] - fin_R
                    trades.append({"market": m, "entry_time": idx[pos["i0"]], "exit_time": idx[j], "dir": d,
                                   "R": R, "days": days})
                    pos = None
            i += 1
    return pd.DataFrame(trades)


def stats_returns(r: pd.Series, start=None, end=None):
    r = r[(r.index >= (start or r.index[0])) & (r.index < (end or r.index[-1] + pd.Timedelta(days=1)))]
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    return {"cagr_pct": round(cagr * 100, 1), "max_dd_pct": round(dd * 100, 1), "sharpe": round(sharpe, 2),
            "vol_pct": round(r.std() * np.sqrt(252) * 100, 1)}


def donchian_returns(trades, index):
    """Daily-ish equity from closed trades at 1% risk (booked on exit day)."""
    s = trades.groupby("exit_time").R.sum() * 0.01
    return s.reindex(index).fillna(0)


def dca(r: pd.Series, monthly=75.0, start=None):
    r = r[r.index >= start] if start is not None else r
    bal, paid = 0.0, 0.0
    months = set()
    for day, ret in r.items():
        key = (day.year, day.month)
        if key not in months:
            months.add(key)
            bal += monthly
            paid += monthly
        bal *= 1 + ret
    return round(paid), round(bal)


if __name__ == "__main__":
    c, o, h, l = daily()
    start = c.index[0] + pd.Timedelta(days=380)  # after warm-up (252 trading days)
    res = {}
    res["T1 12-month momentum"] = t1_momentum(c)
    res["T3 50/200 moving average"] = t3_ma(c)
    dt = t2_donchian(c, o, h, l)
    dt.to_csv(str(E.ROOT / "results") + "/trend_T2_donchian_trades.csv", index=False)
    res["T2 Donchian 55/20"] = donchian_returns(dt, c.index)
    rets = c.pct_change().fillna(0)
    res["Buy & hold, 8 markets equal weight"] = rets.mean(axis=1)
    res["Buy & hold, Nasdaq only"] = rets["NAS100"]
    res["T1 + T3 combined (half each)"] = 0.5 * res["T1 12-month momentum"] + 0.5 * res["T3 50/200 moving average"]

    rows = []
    for name, r in res.items():
        a = stats_returns(r, start, SPLIT)
        b = stats_returns(r, SPLIT)
        full = stats_returns(r, start)
        paid, val = dca(r, 75, start=pd.Timestamp("2020-01-01"))
        rows.append({"strategy": name, "cagr_2020_22": a["cagr_pct"], "cagr_2022_26": b["cagr_pct"],
                     "cagr_full": full["cagr_pct"], "max_dd_full": full["max_dd_pct"], "sharpe_full": full["sharpe"],
                     "vol_full": full["vol_pct"], "75pm_paid": paid, "75pm_value": val})
    out = pd.DataFrame(rows)
    out.to_csv(str(E.ROOT / "results") + "/trend_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("\nT2 Donchian trades:", len(dt), "win rate", round((dt.R > 0).mean() * 100, 1), "% avg R", round(dt.R.mean(), 3),
          "PF", round(dt.R[dt.R > 0].sum() / -dt.R[dt.R < 0].sum(), 2))
    print(dt.groupby("market").R.agg(["count", "sum"]).round(1).T.to_string())
    for name in ["T1 12-month momentum", "T3 50/200 moving average"]:
        r = res[name]
        print(name, "yearly %:", ((1 + r[r.index >= start]).groupby(r[r.index >= start].index.year).prod() - 1).mul(100).round(1).to_dict())
