"""Download OANDA's current overnight financing rates for the 8 markets (read-only).

Run in the same folder as before:  python fetch_financing.py
Paste your demo token with RIGHT-CLICK when asked. It saves oanda_financing.csv - upload that file to Claude.
The file contains only public rate information, no account details or token.
"""
import csv
import getpass
import json
import os
import urllib.error
import urllib.request

API = "https://api-fxpractice.oanda.com/v3"
INSTRUMENTS = ["GBP_USD", "EUR_USD", "GBP_JPY", "AUD_USD", "USD_JPY", "XAU_USD", "NAS100_USD", "US30_USD"]


def get(path, token):
    req = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get("errorMessage", "")
        except Exception:
            msg = ""
        raise SystemExit(f"OANDA said {e.code}: {msg or 'no message'}. If it's 401, generate a new demo token and try again.")
    except urllib.error.URLError:
        raise SystemExit("Could not reach OANDA. Check your internet connection.")


def main():
    raw = os.environ.get("OANDA_TOKEN") or getpass.getpass("Paste your OANDA DEMO API token with RIGHT-CLICK (hidden): ")
    token = "".join(ch for ch in raw if ch in "0123456789abcdefABCDEF-")
    if len(token) != 65:
        raise SystemExit(f"Token has {len(token)} characters; expected 65. Copy just the token and try again.")
    accounts = get("/accounts", token).get("accounts", [])
    if not accounts:
        raise SystemExit("No demo account found for this token.")
    acc = accounts[0]["id"]
    data = get(f"/accounts/{acc}/instruments?instruments={','.join(INSTRUMENTS)}", token)
    rows = []
    for ins in data.get("instruments", []):
        f = ins.get("financing", {})
        rows.append({"instrument": ins["name"], "long_rate": f.get("longRate"), "short_rate": f.get("shortRate"),
                     "days": ";".join(f"{d.get('dayOfWeek')}x{d.get('daysCharged')}"
                                      for d in f.get("financingDaysOfWeek", []))})
    with open("oanda_financing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["instrument", "long_rate", "short_rate", "days"])
        w.writeheader()
        w.writerows(rows)
    print(f"{'Instrument':<12}{'Long rate':>12}{'Short rate':>12}")
    for r in rows:
        print(f"{r['instrument']:<12}{str(r['long_rate']):>12}{str(r['short_rate']):>12}")
    print("\nSaved oanda_financing.csv - upload it to Claude.")


if __name__ == "__main__":
    main()
