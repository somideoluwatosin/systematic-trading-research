"""Backtest engine for the trading bot project.

Design rules (no lookahead):
- Signals are computed on a bar's CLOSE and entered at the NEXT bar's open.
- Higher-timeframe values are only used once that higher-timeframe bar has closed.
- Swing highs/lows are only known k bars after they form (fractal confirmation).
- If stop and target are both hit in the same bar, the stop is assumed first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA = str(ROOT / "data")
SCALE = {"GBPUSD": 1e5, "EURUSD": 1e5, "XAUUSD": 1e2}
PIP = {"GBPUSD": 0.0001, "EURUSD": 0.0001, "XAUUSD": 0.1}
# Round-trip cost (spread + commission + slippage) in price units
COST = {"GBPUSD": 0.00020, "EURUSD": 0.00015, "XAUUSD": 0.45}
TF_MIN = {"m15": 15, "h1": 60, "h4": 240, "d1": 1440}


OANDA_DIR = str(ROOT / "oanda_data")
OANDA_NAME = {"GBPUSD": "GBP_USD", "EURUSD": "EUR_USD", "XAUUSD": "XAU_USD", "NAS100": "NAS100_USD",
              "US30": "US30_USD", "GBPJPY": "GBP_JPY", "AUDUSD": "AUD_USD", "USDJPY": "USD_JPY"}
OANDA_TF = {"m5": "M5", "m15": "M15", "h1": "H1", "h4": "H4", "d1": "D"}
PIP.update({"NAS100": 1.0, "US30": 1.0, "GBPJPY": 0.01, "AUDUSD": 0.0001, "USDJPY": 0.01})
COST.update({"NAS100": 2.0, "US30": 4.0, "GBPJPY": 0.035, "AUDUSD": 0.00018, "USDJPY": 0.018})
TF_MIN["m5"] = 5
SOURCE = {"name": "github"}  # set SOURCE["name"] = "oanda" to use the OANDA demo download


def load_oanda(symbol: str, tf: str) -> pd.DataFrame:
    """OANDA candles are in UTC; shift +2h so session hours match the server-time settings used elsewhere."""
    d = pd.read_csv(f"{OANDA_DIR}/{OANDA_NAME[symbol]}_{OANDA_TF[tf]}.csv", parse_dates=["time_utc"])
    d["time"] = d["time_utc"] + pd.Timedelta(hours=2)
    d = d.sort_values("time").reset_index(drop=True)
    d["close_time"] = d["time"] + pd.Timedelta(minutes=TF_MIN[tf])
    return d[["time", "close_time", "open", "high", "low", "close"]]


def load(symbol: str, tf: str) -> pd.DataFrame:
    if SOURCE["name"] == "oanda" or symbol not in SCALE:
        return load_oanda(symbol, tf)
    d = pd.read_csv(f"{DATA}/{symbol}{tf}.csv", parse_dates=["Date"])
    for c in ["open", "high", "low", "close"]:
        d[c] = d[c] / SCALE[symbol]
    d = d.rename(columns={"Date": "time"}).sort_values("time").reset_index(drop=True)
    d["close_time"] = d["time"] + pd.Timedelta(minutes=TF_MIN[tf])
    return d[["time", "close_time", "open", "high", "low", "close"]]


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def swings(d: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """Confirmed swing points. A swing at bar i is only known at bar i+k."""
    h, l = d["high"].values, d["low"].values
    n = len(d)
    rows = []
    for i in range(k, n - k):
        win_h = h[i - k:i + k + 1]
        win_l = l[i - k:i + k + 1]
        if h[i] == win_h.max() and (win_h == h[i]).sum() == 1:
            rows.append((i + k, i, h[i], 1))
        if l[i] == win_l.min() and (win_l == l[i]).sum() == 1:
            rows.append((i + k, i, l[i], -1))
    return pd.DataFrame(rows, columns=["confirm_idx", "idx", "price", "kind"]).sort_values("confirm_idx")


def structure(d: pd.DataFrame, k: int = 2, need: int = 2) -> pd.DataFrame:
    """Per bar (as of its close): trend from confirmed swings.

    trend = -1 if the last `need`+1 swing highs AND lows are each lower than the one before
    (Creator A: 'two lower highs and two lower lows'), +1 for the mirror, else 0.
    Also returns the latest confirmed swing high and swing low.
    """
    sw = swings(d, k)
    n = len(d)
    trend = np.zeros(n, dtype=int)
    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    highs, lows = [], []
    j = 0
    swl = sw.to_records(index=False)
    for t in range(n):
        while j < len(swl) and swl[j].confirm_idx <= t:
            (highs if swl[j].kind == 1 else lows).append(swl[j].price)
            j += 1
        if highs:
            last_sh[t] = highs[-1]
        if lows:
            last_sl[t] = lows[-1]
        if len(highs) > need and len(lows) > need:
            hh = highs[-(need + 1):]
            ll = lows[-(need + 1):]
            if all(hh[i] > hh[i + 1] for i in range(need)) and all(ll[i] > ll[i + 1] for i in range(need)):
                trend[t] = -1
            elif all(hh[i] < hh[i + 1] for i in range(need)) and all(ll[i] < ll[i + 1] for i in range(need)):
                trend[t] = 1
    return pd.DataFrame({"trend": trend, "last_sh": last_sh, "last_sl": last_sl}, index=d.index)


def align(exec_df: pd.DataFrame, htf: pd.DataFrame, cols: list[str], prefix: str) -> pd.DataFrame:
    """Attach higher-timeframe columns to each exec bar, using only HTF bars closed by the exec bar's close."""
    right = htf[["close_time"] + cols].rename(columns={c: prefix + c for c in cols}).rename(columns={"close_time": "htf_ct"})
    left = exec_df[["close_time"]].reset_index()
    m = pd.merge_asof(left.sort_values("close_time"), right.sort_values("htf_ct"),
                      left_on="close_time", right_on="htf_ct", direction="backward")
    m = m.set_index("index").sort_index()
    return m[[prefix + c for c in cols]]


def simulate(d: pd.DataFrame, signals: list[dict], symbol: str, max_bars: int | None = None,
             eod_hour: int | None = None, be_dist: float | None = None) -> pd.DataFrame:
    """Walk each signal forward bar by bar. One position at a time.

    signal dict: i (signal bar index, entry at i+1 open), dir (+1/-1), stop (price), rr (target multiple)
    """
    o, h, l, c = (d[x].values for x in ["open", "high", "low", "close"])
    times = d["time"]
    hours = times.dt.hour.values
    dates = times.dt.date.values
    cost = COST[symbol]
    out = []
    busy_until = -1
    for s in sorted(signals, key=lambda x: x["i"]):
        e = s["i"] + 1
        if e >= len(d) or e <= busy_until:
            continue
        direction = s["dir"]
        entry = o[e]
        stop = s["stop"]
        risk = (entry - stop) * direction
        if risk <= 0:
            continue
        target = entry + direction * s["rr"] * risk
        cur_stop = stop
        exit_px, exit_i, reason = None, None, None
        last = len(d) - 1 if max_bars is None else min(len(d) - 1, e + max_bars)
        for j in range(e, last + 1):
            hit_stop = (l[j] <= cur_stop) if direction == 1 else (h[j] >= cur_stop)
            hit_tgt = (h[j] >= target) if direction == 1 else (l[j] <= target)
            if hit_stop:
                # gap through stop fills at the open
                exit_px = min(o[j], cur_stop) if direction == 1 else max(o[j], cur_stop)
                if j == e:
                    exit_px = cur_stop
                exit_i, reason = j, ("breakeven" if cur_stop == entry else "stop")
                break
            if hit_tgt:
                exit_px, exit_i, reason = target, j, "target"
                break
            be = s.get("be", be_dist)
            if be is not None and cur_stop != entry:
                fav = (h[j] - entry) if direction == 1 else (entry - l[j])
                if fav >= be:
                    cur_stop = entry
            new_day = j + 1 <= last and dates[j + 1] != dates[j]
            if eod_hour is not None and (hours[j] >= eod_hour or new_day):
                exit_px, exit_i, reason = c[j], j, "end_of_day"
                break
        if exit_px is None:
            exit_px, exit_i, reason = c[last], last, "time"
        r = ((exit_px - entry) * direction - cost) / risk
        out.append({"entry_time": times.iloc[e], "exit_time": times.iloc[exit_i], "dir": direction,
                    "entry": entry, "stop": stop, "target": target, "exit": exit_px,
                    "risk_pips": risk / PIP[symbol], "R": r, "reason": reason, **s.get("tag", {})})
        busy_until = exit_i
    return pd.DataFrame(out)


def metrics(trades: pd.DataFrame, risk_pct: float = 0.01, start_balance: float = 1000.0) -> dict:
    if trades.empty:
        return {"trades": 0}
    t = trades.sort_values("exit_time")
    eq = start_balance * np.cumprod(1 + risk_pct * t["R"].values)
    peak = np.maximum.accumulate(np.concatenate([[start_balance], eq]))[1:]
    dd = ((eq - peak) / peak).min()
    years = (t["exit_time"].max() - t["entry_time"].min()).days / 365.25
    wins, losses = t.loc[t.R > 0, "R"].sum(), -t.loc[t.R < 0, "R"].sum()
    cagr = (eq[-1] / start_balance) ** (1 / years) - 1 if years > 0 and eq[-1] > 0 else np.nan
    return {"trades": len(t), "per_year": round(len(t) / years, 1), "win_rate": round((t.R > 0).mean() * 100, 1),
            "avg_R": round(t.R.mean(), 3), "profit_factor": round(wins / losses, 2) if losses else np.inf,
            "total_R": round(t.R.sum(), 1), "cagr_pct": round(cagr * 100, 1), "max_dd_pct": round(dd * 100, 1),
            "final_from_1000": round(eq[-1], 0)}


def buy_hold(symbol: str, start, end) -> float:
    d = load(symbol, "d1")
    d = d[(d.time >= start) & (d.time <= end)]
    years = (d.time.iloc[-1] - d.time.iloc[0]).days / 365.25
    return round(((d.close.iloc[-1] / d.close.iloc[0]) ** (1 / years) - 1) * 100, 1)
