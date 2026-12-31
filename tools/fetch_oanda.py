"""Download historical prices from your OANDA demo account for the trading bot backtests.

How to run (Windows/Mac):
  1. Install Python 3 from https://www.python.org/downloads/ (tick "Add Python to PATH" on Windows).
  2. Put this file in a folder, open a terminal/command prompt in that folder.
  3. In the same folder, create a text file called oanda_token.txt and paste ONLY your demo
     API token into it (one line). Save it. Never share or upload this file.
  4. Run:  python fetch_oanda.py
  5. When it finishes, the price files are saved in the "oanda_data" folder (git-ignored).

Uses only Python's built-in libraries. Read-only: it downloads prices and cannot place trades.
"""
import csv
import getpass
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://api-fxpractice.oanda.com/v3"
START = datetime(2019, 1, 1, tzinfo=timezone.utc)
OUT = "oanda_data"

# instrument -> timeframes to download
JOBS = {
    "NAS100_USD": ["M5", "M15", "H1", "H4", "D"],   # Creator C's market
    "US30_USD": ["M5", "M15", "H1", "H4", "D"],
    "XAU_USD": ["M15", "H1", "H4", "D"],
    "GBP_USD": ["M15", "H1", "H4", "D"],
    "EUR_USD": ["M15", "H1", "H4", "D"],
    "GBP_JPY": ["M15", "H1", "H4", "D"],
    "AUD_USD": ["M15", "H1", "H4", "D"],
    "USD_JPY": ["M15", "H1", "H4", "D"],
}
STEP = {"M5": timedelta(minutes=5), "M15": timedelta(minutes=15), "H1": timedelta(hours=1),
        "H4": timedelta(hours=4), "D": timedelta(days=1)}


def get(path, token, params):
    q = "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(f"{API}{path}?{q}", headers={"Authorization": f"Bearer {token}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            try:
                reason = json.loads(e.read().decode()).get("errorMessage", "")
            except Exception:
                reason = ""
            if e.code in (400, 403, 404):
                e.reason_text = reason
                raise
            if e.code == 401 and attempt >= 2:
                e.reason_text = reason
                raise
            print(f"\n  OANDA said {e.code}: {reason or 'no message'} - waiting and retrying...")
            time.sleep(10 * (attempt + 1))
        except urllib.error.URLError:
            time.sleep(2 * (attempt + 1))
    raise SystemExit("Could not reach OANDA after several tries. Check your internet and try again.")


def fetch(instrument, gran, token):
    path = os.path.join(OUT, f"{instrument}_{gran}.csv")
    if os.path.exists(path):
        print(f"  {instrument} {gran}: already downloaded, skipping")
        return
    now = datetime.now(timezone.utc)
    cur = START
    rows = 0
    with open(path + ".part", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "open", "high", "low", "close", "volume"])
        while cur < now:
            data = get(f"/instruments/{instrument}/candles", token,
                       {"granularity": gran, "price": "M", "count": 5000,
                        "from": cur.strftime("%Y-%m-%dT%H:%M:%SZ")})
            candles = [c for c in data.get("candles", []) if c.get("complete")]
            if not candles:
                break
            for c in candles:
                m = c["mid"]
                w.writerow([c["time"][:19], m["o"], m["h"], m["l"], m["c"], c["volume"]])
            rows += len(candles)
            last = datetime.strptime(candles[-1]["time"][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
            cur = last + STEP[gran]
            print(f"  {instrument} {gran}: {rows} candles, up to {last:%Y-%m-%d}", end="\r")
            time.sleep(0.2)
    os.replace(path + ".part", path)
    print(f"  {instrument} {gran}: {rows} candles done{' ' * 20}")


def read_token():
    """Token from oanda_token.txt (same folder), else OANDA_TOKEN, else a hidden prompt."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "oanda_token.txt")
    if os.path.exists(path):
        raw = open(path, encoding="utf-8-sig").read()
        source = "oanda_token.txt"
    elif os.environ.get("OANDA_TOKEN"):
        raw, source = os.environ["OANDA_TOKEN"], "OANDA_TOKEN"
    else:
        raw = getpass.getpass("Paste your OANDA DEMO API token with RIGHT-CLICK (hidden): ")
        source = "prompt"
    token = "".join(ch for ch in raw if ch in "0123456789abcdefABCDEF-")
    ok = len(token) == 65 and token[32] == "-"
    print(f"Token read from {source}: {len(token)} characters "
          f"({'looks right' if ok else 'WRONG FORMAT - expected 32 characters, a dash, 32 characters'})")
    if not ok:
        raise SystemExit("Fix: open oanda_token.txt, paste ONLY the token on one line, save, and run again.")
    return token


def check_token(token):
    """Read-only check: which OANDA environment accepts this token?"""
    for name, host in (("DEMO", "https://api-fxpractice.oanda.com"), ("LIVE", "https://api-fxtrade.oanda.com")):
        req = urllib.request.Request(f"{host}/v3/accounts", headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                n = len(json.load(r).get("accounts", []))
            if name == "DEMO":
                print(f"Token accepted by the DEMO server ({n} account(s)). Starting download...\n")
                return
            raise SystemExit("This token belongs to a LIVE account, not the demo. In the OANDA Hub, switch to "
                             "Demo at the top, open Trading Tools > OANDA API, revoke and generate a new token.")
        except urllib.error.HTTPError as e:
            if e.code != 401:
                raise SystemExit(f"{name} server error {e.code}. Try again in a few minutes.")
        except urllib.error.URLError:
            raise SystemExit("Could not reach OANDA. Check your internet connection and try again.")
    raise SystemExit("Neither the demo nor live server accepts this token. In the Hub (Demo mode) click "
                     "Revoke, then Generate, and paste the NEW token into oanda_token.txt.")


def main():
    token = read_token()
    check_token(token)
    os.makedirs(OUT, exist_ok=True)
    skipped = []
    for inst, grans in JOBS.items():
        for g in grans:
            try:
                fetch(inst, g, token)
            except urllib.error.HTTPError as e:
                why = getattr(e, "reason_text", "") or "no message"
                print(f"\n  {inst} {g}: skipped (HTTP {e.code}: {why})")
                skipped.append(f"{inst} {g}: HTTP {e.code} {why}")
    if skipped:
        print("\nSkipped (screenshot this list for Claude):")
        for s in skipped:
            print("  " + s)
    print(f"\nFinished. Zip the '{OUT}' folder and upload it to Claude.")


if __name__ == "__main__":
    main()
