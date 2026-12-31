"""Creator C's two strategies, coded from his videos (Nov 2026 research).

Data here is forex/gold on 15-minute bars in broker server time (~GMT+2), so New York times
are shifted by +7 hours: 04:00 EST = 11:00 server, 09:30 EST = 16:30 server.
He trades these on NQ futures with 1- and 5-minute charts; this is a proxy until NAS100 data
comes from the OANDA demo account.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import PIP, align, atr, load, simulate, structure, swings

NY_OFFSET_H = 7  # EST -> server time (GitHub dataset)


def ny_minutes(times: pd.Series) -> np.ndarray:
    """Minutes past midnight in New York local time, as if New York times were expressed in
    server time (so the existing +NY_OFFSET_H window maths still applies).

    For OANDA data (true UTC shifted +2h) this converts properly, including daylight-saving changes.
    """
    import engine
    if engine.SOURCE["name"] != "oanda":
        return (times.dt.hour * 60 + times.dt.minute).values
    ny = (times - pd.Timedelta(hours=2)).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    m = (ny.dt.hour * 60 + ny.dt.minute + NY_OFFSET_H * 60) % (24 * 60)
    return m.values


def ny_dates(times: pd.Series) -> np.ndarray:
    import engine
    if engine.SOURCE["name"] != "oanda":
        return times.dt.date.values
    return ((times - pd.Timedelta(hours=2)).dt.tz_localize("UTC").dt.tz_convert("America/New_York")).dt.date.values


def creator_c_london_breakout(symbol: str, tf: str = "m15") -> pd.DataFrame:
    """'5-minute strategy that takes 30 minutes a day'.

    1. Mark the high and low from 04:00 to 09:00 EST (the London box).
    2. Only trade between 09:30 and 11:00 EST; breaks before 09:30 don't count.
    3. Enter on the first break of the box high (buy) or low (sell).
    4. Stop beyond the candle that broke out; target 2 x risk.
    5. One trade per day, win or lose.
    Proxy detail: with 15-minute bars the entry is the open after the breakout candle closes,
    because the candle's high/low (the stop) is only known once it closes.
    """
    d = load(symbol, tf)
    t = d["time"]
    mins = ny_minutes(t)
    box_start, box_end = (4 + NY_OFFSET_H) * 60, (9 + NY_OFFSET_H) * 60
    win_start, win_end = (9 + NY_OFFSET_H) * 60 + 30, (11 + NY_OFFSET_H) * 60
    o, h, l, c = (d[x].values for x in ["open", "high", "low", "close"])
    dates = ny_dates(t)
    min_box = {"m5": 36, "m15": 12}[tf]
    pip = PIP[symbol]
    signals = []
    i, n = 0, len(d)
    while i < n:
        day = dates[i]
        j = i
        while j < n and dates[j] == day:
            j += 1
        idx = np.arange(i, j)
        box = idx[(mins[idx] >= box_start) & (mins[idx] < box_end)]
        win = idx[(mins[idx] >= win_start) & (mins[idx] < win_end)]
        if len(box) >= min_box and len(win):
            hi, lo = h[box].max(), l[box].min()
            for k in win:
                # breaks before the window opens don't count: price must start the window inside the box
                if k == win[0] and (c[k - 1] > hi or c[k - 1] < lo):
                    break
                if h[k] > hi:
                    signals.append({"i": int(k), "dir": 1, "stop": l[k] - pip, "rr": 2.0})
                    break
                if l[k] < lo:
                    signals.append({"i": int(k), "dir": -1, "stop": h[k] + pip, "rr": 2.0})
                    break
        i = j
    return simulate(d, signals, symbol, eod_hour=23)


def creator_c_zones(symbol: str, rr: float = 2.0) -> pd.DataFrame:
    """'The only strategy I'll use in 2026': 4-hour support/resistance zones + lower-timeframe confirmation.

    1. Zones = 4-hour swing highs/lows from the last 3 days, drawn from candle body to wick,
       not yet retested. A zone that price closes through flips (break and retest).
    2. Only act between 07:00 and 12:00 CST (08:00-13:00 EST).
    3. After price taps a zone, wait for confirmation on the lower timeframe: a break of the most
       recent swing high (at support) or swing low (at resistance). 15-minute bars stand in for his 1-minute.
    4. Stop beyond the most recent opposite swing; target at least 2 x risk.
    """
    m15, h4 = load(symbol, "m15"), load(symbol, "h4")
    h1 = load(symbol, "h1")
    h1["atr"] = atr(h1)
    a1 = align(m15, h1, ["atr"], "h1_")["h1_atr"].values
    sw = swings(h4, k=2)
    # zone list: (available_from close_time, top, bottom, kind) kind +1 support, -1 resistance
    zones = []
    ho, hc, hh, hl = (h4[x].values for x in ["open", "close", "high", "low"])
    for r in sw.itertuples():
        avail = h4["close_time"].iat[min(r.confirm_idx, len(h4) - 1)]
        if r.kind == 1:   # swing high -> resistance from body top to wick high
            zones.append([avail, hh[r.idx], max(ho[r.idx], hc[r.idx]), -1])
        else:             # swing low -> support from wick low to body bottom
            zones.append([avail, min(ho[r.idx], hc[r.idx]), hl[r.idx], 1])
    zones.sort(key=lambda z: z[0])
    s15 = structure(m15, k=2, need=1)
    sh15, sl15 = s15["last_sh"].values, s15["last_sl"].values
    o, h, l, c = (m15[x].values for x in ["open", "high", "low", "close"])
    times = m15["time"]
    ct = m15["close_time"].values
    mins = ny_minutes(times)
    sess = (mins >= (8 + NY_OFFSET_H) * 60) & (mins < (13 + NY_OFFSET_H) * 60)
    pip = PIP[symbol]
    active = []  # dicts: top, bot, kind, born, tapped_at, used
    zi = 0
    life = np.timedelta64(3, "D")
    signals = []
    for t in range(5, len(m15) - 1):
        now = ct[t]
        while zi < len(zones) and np.datetime64(zones[zi][0]) <= now:
            z = zones[zi]
            active.append({"top": z[1], "bot": z[2], "kind": z[3], "born": np.datetime64(z[0]), "tap": None})
            zi += 1
        keep = []
        for z in active:
            if now - z["born"] > life:
                continue
            # a close through the zone flips it (break -> retest)
            if z["kind"] == 1 and c[t] < z["bot"]:
                z.update(kind=-1, born=now, tap=None)
            elif z["kind"] == -1 and c[t] > z["top"]:
                z.update(kind=1, born=now, tap=None)
            elif l[t] <= z["top"] and h[t] >= z["bot"] and z["tap"] is None:
                z["tap"] = t
            keep.append(z)
        active = keep
        if not sess[t] or np.isnan(a1[t]):
            continue
        for z in active:
            if z["tap"] is None or t - z["tap"] > 16 or t == z["tap"]:
                continue
            d = z["kind"]
            ref = sh15[t] if d == 1 else sl15[t]
            if np.isnan(ref):
                continue
            broke = (c[t] > ref >= c[t - 1]) if d == 1 else (c[t] < ref <= c[t - 1])
            if not broke:
                continue
            opp = sl15[t] if d == 1 else sh15[t]
            stop = (min(opp, z["bot"]) - pip) if d == 1 else (max(opp, z["top"]) + pip)
            dist = (c[t] - stop) * d
            if dist <= 0 or dist < 0.3 * a1[t] or dist > 3 * a1[t]:
                continue
            signals.append({"i": t, "dir": d, "stop": stop, "rr": rr})
            z["tap"] = 10**12  # zone used
            break
    return simulate(m15, signals, symbol, max_bars=96 * 2)
