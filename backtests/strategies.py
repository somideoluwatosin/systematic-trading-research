"""The four strategies from the two trading-content creators research, coded as exact rules.

Every rule comes from their own videos; where they leave something to judgement,
the choice made here is noted. Server time is about GMT+2, so London open is ~09:00
and the New York afternoon ends ~19:00 server time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import PIP, align, atr, ema, load, simulate, structure

SESSION = (9, 19)      # entries allowed from 09:00 to 18:59 server time (London + NY overlap)
EOD_HOUR = 23          # day trades are closed by 23:00 server time (no overnight)


def _in_session(times: pd.Series) -> np.ndarray:
    h = times.dt.hour.values
    return (h >= SESSION[0]) & (h < SESSION[1])


def _engulf(o, c, t):
    """+1 bullish engulfing, -1 bearish engulfing, 0 none, on bar t."""
    if c[t - 1] < o[t - 1] and c[t] > o[t] and c[t] >= o[t - 1] and o[t] <= c[t - 1]:
        return 1
    if c[t - 1] > o[t - 1] and c[t] < o[t] and c[t] <= o[t - 1] and o[t] >= c[t - 1]:
        return -1
    return 0


# ---------------------------------------------------------------- Strategy A
def strategy_a(symbol: str, need: int = 2, target: str = "2R") -> pd.DataFrame:
    """Creator A top-down structure.

    1. 4-hour AND 1-hour structure both bearish (2 lower highs + 2 lower lows) -> sells only; mirror for buys.
    2. Sell only at resistance = the latest confirmed 1-hour swing high (the last lower high).
    3. Price must come back up into that zone (within 0.3 x 1-hour ATR) in the last 6 hours.
    4. Trigger on 15-minute: bearish engulfing, or a close below the latest 15-minute swing low (range break).
    5. Stop just beyond the zone; target 2 x risk. One trade per zone.
    """
    m15, h1, h4 = load(symbol, "m15"), load(symbol, "h1"), load(symbol, "h4")
    s1 = structure(h1, k=2, need=need)
    h1 = h1.join(s1)
    h1["atr"] = atr(h1)
    h4 = h4.join(structure(h4, k=2, need=need))
    a1 = align(m15, h1, ["trend", "last_sh", "last_sl", "atr"], "h1_")
    a4 = align(m15, h4, ["trend"], "h4_")
    s15 = structure(m15, k=2, need=1)
    o, h, l, c = (m15[x].values for x in ["open", "high", "low", "close"])
    sess = _in_session(m15["time"])
    t1, sh1, sl1, at1 = (a1[x].values for x in ["h1_trend", "h1_last_sh", "h1_last_sl", "h1_atr"])
    t4 = a4["h4_trend"].values
    sl15 = s15["last_sl"].values
    sh15 = s15["last_sh"].values
    signals, used = [], set()
    look = 24  # 6 hours of 15-minute bars
    for t in range(look + 2, len(m15) - 1):
        if not sess[t] or np.isnan(at1[t]):
            continue
        for d in (-1, 1):
            if t1[t] != d or t4[t] != d:
                continue
            zone = sh1[t] if d == -1 else sl1[t]
            if np.isnan(zone) or (d, zone) in used:
                continue
            buf = 0.3 * at1[t]
            win_h, win_l = h[t - look:t + 1].max(), l[t - look:t + 1].min()
            touched = win_h >= zone - buf if d == -1 else win_l <= zone + buf
            broken = c[t] > zone if d == -1 else c[t] < zone  # zone invalid if price closes through it
            if not touched or broken:
                continue
            eng = _engulf(o, c, t) == d
            ref = sl15[t] if d == -1 else sh15[t]
            brk = (not np.isnan(ref)) and ((c[t] < ref <= c[t - 1]) if d == -1 else (c[t] > ref >= c[t - 1]))
            if not (eng or brk):
                continue
            stop = zone + 0.1 * at1[t] if d == -1 else zone - 0.1 * at1[t]
            dist = abs(c[t] - stop)
            if dist < 0.3 * at1[t] or dist > 3 * at1[t]:
                continue
            rr = 2.0
            if target == "next":
                # Creator A: target the next support (sells) / resistance (buys) = opposite 1-hour swing
                tgt = sl1[t] if d == -1 else sh1[t]
                gain = (tgt - c[t]) * d   # positive when the target lies in the trade's direction
                if np.isnan(tgt) or gain <= 0:
                    continue
                rr = gain / dist
                if rr < 1.0:
                    continue
            signals.append({"i": t, "dir": d, "stop": stop, "rr": rr})
            used.add((d, zone))
    return simulate(m15, signals, symbol, max_bars=96 * 5)


# ---------------------------------------------------------------- Strategy B
def strategy_b(symbol: str, trend_filter: bool = True) -> pd.DataFrame:
    """Creator B weekly range (his FTMO strategy).

    1. Mark the high/low of the first two 4-hour candles of the week.
    2. First 4-hour close above that high = buys only for the week; below the low = sells only.
    3. (Trend filter) 4-hour and 1-hour closes must be on the same side of their 50 EMA.
    4. Entry on 15-minute: price retests the broken level, then an engulfing candle in the bias direction.
    5. Stop beyond the last 4 candles' extreme; target 2 x risk; break-even at +15 pips; closed by end of day;
       max one trade per day.
    """
    m15, h1, h4 = load(symbol, "m15"), load(symbol, "h1"), load(symbol, "h4")
    h4["week"] = h4["time"].dt.strftime("%G-%V")
    m15["week"] = m15["time"].dt.strftime("%G-%V")
    h4["ema"] = ema(h4["close"], 50)
    h1["ema"] = ema(h1["close"], 50)
    h1["atr"] = atr(h1)
    # weekly range and bias, known at the close of the H4 bar that sets them
    rows = []
    for wk, g in h4.groupby("week", sort=False):
        if len(g) < 3:
            continue
        hi, lo = g.iloc[:2]["high"].max(), g.iloc[:2]["low"].min()
        for _, r in g.iloc[2:].iterrows():
            if r.close > hi or r.close < lo:
                rows.append({"week": wk, "hi": hi, "lo": lo, "bias": 1 if r.close > hi else -1,
                             "bias_time": r.close_time})
                break
    bias = pd.DataFrame(rows).set_index("week")
    a4 = align(m15, h4.assign(above=(h4.close > h4.ema).astype(int)), ["above"], "h4_")
    a1 = align(m15, h1.assign(above=(h1.close > h1.ema).astype(int)), ["above", "atr"], "h1_")
    o, h, l, c = (m15[x].values for x in ["open", "high", "low", "close"])
    times = m15["time"]
    sess = _in_session(times)
    dates = times.dt.date.values
    pip = PIP[symbol]
    be = 15 * pip if symbol != "XAUUSD" else None
    signals, traded_days = [], set()
    for t in range(10, len(m15) - 1):
        wk = m15["week"].iat[t]
        if wk not in bias.index or not sess[t] or dates[t] in traded_days:
            continue
        b = bias.loc[wk]
        if m15["close_time"].iat[t] <= b.bias_time:
            continue
        d = int(b.bias)
        if trend_filter:
            want = 1 if d == 1 else 0
            if a4["h4_above"].iat[t] != want or a1["h1_above"].iat[t] != want:
                continue
        at = a1["h1_atr"].iat[t]
        if np.isnan(at):
            continue
        level = b.hi if d == 1 else b.lo
        buf = 0.2 * at
        recent_l, recent_h = l[t - 8:t + 1].min(), h[t - 8:t + 1].max()
        retest = recent_l <= level + buf if d == 1 else recent_h >= level - buf
        still_valid = c[t] > b.lo if d == 1 else c[t] < b.hi
        if not (retest and still_valid and _engulf(o, c, t) == d):
            continue
        stop = (l[t - 3:t + 1].min() - 2 * pip) if d == 1 else (h[t - 3:t + 1].max() + 2 * pip)
        dist = abs(c[t] - stop)
        if dist < 0.25 * at or dist > 2.5 * at:
            continue
        sig = {"i": t, "dir": d, "stop": stop, "rr": 2.0}
        if be is None:
            sig["be"] = 0.75 * dist  # gold: 15 pips is too small, use 0.75 x risk instead
        else:
            sig["be"] = be
        signals.append(sig)
        traded_days.add(dates[t])
    return simulate(m15, signals, symbol, eod_hour=EOD_HOUR)


# ---------------------------------------------------------------- Strategy C
def strategy_c(symbol: str, tf: str = "h1", min_touches: int = 0) -> pd.DataFrame:
    """Creator B trendline break.

    1. Trendline through the last two confirmed swing highs (falling) or swing lows (rising).
    2. Trade a candle CLOSE through the line (Creator A: only a full close counts), in the break direction.
    3. Stop beyond the latest opposite swing point; target 2 x risk; max hold 5 days.
    """
    d = load(symbol, tf)
    from engine import swings
    sw = swings(d, k=3)
    d["atr"] = atr(d)
    o, h, l, c = (d[x].values for x in ["open", "high", "low", "close"])
    at = d["atr"].values
    highs, lows, signals = [], [], []
    j = 0
    swl = sw.to_records(index=False)
    used = set()
    for t in range(1, len(d) - 1):
        while j < len(swl) and swl[j].confirm_idx <= t:
            (highs if swl[j].kind == 1 else lows).append((swl[j].idx, swl[j].price))
            j += 1
        if np.isnan(at[t]):
            continue
        for kind, pts in ((1, highs), (-1, lows)):
            if len(pts) < 2:
                continue
            (ia, pa), (ib, pb) = pts[-2], pts[-1]
            if kind == 1 and not pa > pb:   # need a falling line of highs
                continue
            if kind == -1 and not pa < pb:  # need a rising line of lows
                continue
            if t - ib > 60 or (ia, ib) in used:
                continue
            slope = (pb - pa) / (ib - ia)
            line_t, line_p = pb + slope * (t - ib), pb + slope * (t - 1 - ib)
            if min_touches:
                xs = np.arange(ib + 1, t)
                ln = pb + slope * (xs - ib)
                near = (np.abs(h[xs] - ln) < 0.15 * at[t]) if kind == 1 else (np.abs(l[xs] - ln) < 0.15 * at[t])
                if near.sum() < min_touches:
                    continue
            if kind == 1 and c[t] > line_t + 0.1 * at[t] and c[t - 1] <= line_p:
                ref = lows[-1][1] if lows else None
                direction = 1
            elif kind == -1 and c[t] < line_t - 0.1 * at[t] and c[t - 1] >= line_p:
                ref = highs[-1][1] if highs else None
                direction = -1
            else:
                continue
            if ref is None:
                continue
            stop = ref - 0.1 * at[t] if direction == 1 else ref + 0.1 * at[t]
            dist = abs(c[t] - stop)
            if dist < 0.5 * at[t] or dist > 4 * at[t] or (stop - c[t]) * direction >= 0:
                continue
            signals.append({"i": t, "dir": direction, "stop": stop, "rr": 2.0})
            used.add((ia, ib))
    per_day = {"h1": 24, "h4": 6, "m15": 96}[tf]
    return simulate(d, signals, symbol, max_bars=per_day * 5)


# ---------------------------------------------------------------- Strategy D
def strategy_d_day(symbol: str) -> pd.DataFrame:
    """Creator B 50 EMA, day-trading version: 4H trend, 1H trend, 15m entry.

    Buy when a 15m candle closes above its 50 EMA while 4H and 1H closes are above theirs (mirror for sells).
    Skip if the breakout candle is bigger than 1.5 x ATR. Stop beyond the breakout candle; 2 x risk target;
    closed by end of day.
    """
    m15, h1, h4 = load(symbol, "m15"), load(symbol, "h1"), load(symbol, "h4")
    for x in (m15, h1, h4):
        x["ema"] = ema(x["close"], 50)
        x["above"] = np.sign(x["close"] - x["ema"]).astype(int)
    m15["atr"] = atr(m15)
    a1 = align(m15, h1, ["above"], "h1_")
    a4 = align(m15, h4, ["above"], "h4_")
    o, h, l, c, e, at = (m15[x].values for x in ["open", "high", "low", "close", "ema", "atr"])
    sess = _in_session(m15["time"])
    pip = PIP[symbol]
    signals = []
    for t in range(60, len(m15) - 1):
        if not sess[t] or np.isnan(at[t]):
            continue
        for d in (1, -1):
            cross = (c[t] > e[t] and c[t - 1] <= e[t - 1]) if d == 1 else (c[t] < e[t] and c[t - 1] >= e[t - 1])
            if not cross or a1["h1_above"].iat[t] != d or a4["h4_above"].iat[t] != d:
                continue
            if h[t] - l[t] > 1.5 * at[t]:
                continue
            stop = l[t] - 2 * pip if d == 1 else h[t] + 2 * pip
            if abs(c[t] - stop) < 0.5 * at[t]:
                continue
            signals.append({"i": t, "dir": d, "stop": stop, "rr": 2.0})
    return simulate(m15, signals, symbol, eod_hour=EOD_HOUR)


def strategy_d_swing(symbol: str) -> pd.DataFrame:
    """Creator B 50 EMA, swing version: weekly main trend, daily current trend, 1H entry.

    Weekly close vs weekly 20 EMA (50 weeks would need a year of warm-up), daily close vs daily 50 EMA,
    entry on a 1H close through the 1H 50 EMA. Stop beyond the breakout candle (at least 1 x 1H ATR);
    2 x risk target; max hold 10 days.
    """
    h1, d1 = load(symbol, "h1"), load(symbol, "d1")
    wk = d1.set_index("time").resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    wk = wk.reset_index()
    wk["close_time"] = wk["time"] + pd.Timedelta(days=1)  # weekly bar known after Friday close
    for x, n in ((h1, 50), (d1, 50), (wk, 20)):
        x["ema"] = ema(x["close"], n)
        x["above"] = np.sign(x["close"] - x["ema"]).astype(int)
    h1["atr"] = atr(h1)
    ad = align(h1, d1, ["above"], "d1_")
    aw = align(h1, wk, ["above"], "w_")
    o, h, l, c, e, at = (h1[x].values for x in ["open", "high", "low", "close", "ema", "atr"])
    signals = []
    for t in range(60, len(h1) - 1):
        if np.isnan(at[t]):
            continue
        for d in (1, -1):
            cross = (c[t] > e[t] and c[t - 1] <= e[t - 1]) if d == 1 else (c[t] < e[t] and c[t - 1] >= e[t - 1])
            if not cross or ad["d1_above"].iat[t] != d or aw["w_above"].iat[t] != d:
                continue
            if h[t] - l[t] > 1.5 * at[t]:
                continue
            raw = l[t] if d == 1 else h[t]
            stop = min(raw, c[t] - at[t]) if d == 1 else max(raw, c[t] + at[t])
            signals.append({"i": t, "dir": d, "stop": stop, "rr": 2.0})
    return simulate(h1, signals, symbol, max_bars=24 * 10)
