"""
PendingPayout GEX Calculator
Pulls a free options chain from Yahoo Finance and works out gamma exposure (GEX) levels.

Run by hand:        python pp_gex.py "^NDX" 7
Automation mode:    python pp_gex.py "^NDX" 7 --auto
   --auto writes levels.json, renders PP_GEX_Zones.pine from the template,
   and posts to Discord if the DISCORD_WEBHOOK environment variable is set.

Assumption (same as most GEX tools): dealers are long calls / short puts,
so call gamma counts positive and put gamma counts negative.
"""
import json
import math
import os
import sys
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
AUTO = "--auto" in sys.argv
TICKER = ARGS[0].upper() if len(ARGS) > 0 else "QQQ"
MAX_DAYS = int(ARGS[1]) if len(ARGS) > 1 else 30
RANGE_PCT = 0.08      # only look at strikes within +/- 8% of spot
TOP_N = 12            # how many extra strikes to keep
RISK_FREE = 0.04
HERE = os.path.dirname(os.path.abspath(__file__))
ET = ZoneInfo("America/New_York")


def bs_gamma(S, K, T, iv, r=RISK_FREE):
    T = np.maximum(T, 1 / (365 * 24))
    iv = np.maximum(iv, 0.01)
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    pdf = np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
    return pdf / (S * iv * np.sqrt(T))


def gex_dollars(S, df):
    g = bs_gamma(S, df["strike"].values, df["T"].values, df["iv"].values)
    sign = np.where(df["type"].values == "call", 1.0, -1.0)
    return sign * g * df["oi"].values * 100 * S * S * 0.01


def load_chain(tk, spot):
    now = datetime.now(timezone.utc)
    rows = []
    for exp in tk.options:
        exp_dt = datetime.strptime(exp, "%Y-%m-%d").replace(hour=16, tzinfo=ET)
        days = (exp_dt - now).total_seconds() / 86400
        if days < 0 or days > MAX_DAYS:
            continue
        chain = tk.option_chain(exp)
        for kind, part in (("call", chain.calls), ("put", chain.puts)):
            p = part[["strike", "openInterest", "impliedVolatility"]].copy()
            p.columns = ["strike", "oi", "iv"]
            p["type"] = kind
            p["T"] = days / 365
            rows.append(p)
    if not rows:
        sys.exit(f"No expirations within {MAX_DAYS} days for {TICKER}.")
    df = pd.concat(rows, ignore_index=True).fillna(0)
    df = df[(df["oi"] > 0) & (df["iv"] > 0)]
    lo, hi = spot * (1 - RANGE_PCT * 2), spot * (1 + RANGE_PCT * 2)
    return df[(df["strike"] >= lo) & (df["strike"] <= hi)]


def zero_gamma(df, spot):
    levels = np.linspace(spot * (1 - RANGE_PCT), spot * (1 + RANGE_PCT), 400)
    totals = np.array([gex_dollars(s, df).sum() for s in levels])
    flips = np.where(np.diff(np.sign(totals)) != 0)[0]
    if len(flips) == 0:
        return None
    i = flips[np.argmin(np.abs(levels[flips] - spot))]
    x0, x1, y0, y1 = levels[i], levels[i + 1], totals[i], totals[i + 1]
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def compute():
    tk = yf.Ticker(TICKER)
    spot = float(tk.history(period="5d", interval="1m")["Close"].iloc[-1])
    df = load_chain(tk, spot)
    df["gex"] = gex_dollars(spot, df)

    by_strike = df.groupby(["strike", "type"])["gex"].sum().unstack(fill_value=0)
    for col in ("call", "put"):
        if col not in by_strike:
            by_strike[col] = 0.0
    by_strike["net"] = by_strike["call"] + by_strike["put"]
    near = by_strike[(by_strike.index >= spot * (1 - RANGE_PCT)) & (by_strike.index <= spot * (1 + RANGE_PCT))]

    top = near.reindex(near["net"].abs().sort_values(ascending=False).index).head(TOP_N)
    strikes = [[float(k), round(float(v) / 1e6)] for k, v in top["net"].sort_index(ascending=False).items()]
    flip = zero_gamma(df, spot)
    return {
        "updated_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"),
        "ticker": TICKER,
        "spot": round(spot, 2),
        "total_gex_b": round(float(df["gex"].sum()) / 1e9, 3),
        "call_wall": float(near["call"].idxmax()),
        "put_wall": float(near["put"].idxmin()),
        "flip": round(flip, 2) if flip else 0.0,
        "strikes": strikes,
    }


def paste_line(lv):
    return ", ".join(f"{k:g}:{g}" for k, g in lv["strikes"])


def print_report(lv):
    print(f"\n=== {lv['ticker']} GEX  |  spot {lv['spot']:.2f}  |  expirations <= {MAX_DAYS} days  |  {lv['updated_et']} ===")
    print(f"Total net GEX : {lv['total_gex_b']:+.2f}B per 1% move  ({'POSITIVE' if lv['total_gex_b'] > 0 else 'NEGATIVE'} gamma)")
    print(f"Call Wall     : {lv['call_wall']:g}")
    print(f"Put Wall      : {lv['put_wall']:g}")
    print(f"Zero Gamma    : {lv['flip']:.2f}" if lv["flip"] else "Zero Gamma    : no flip found in range")
    print("\nTop strikes by net GEX ($M):")
    mx = max([abs(g) for _, g in lv["strikes"]] + [1])
    for k, g in lv["strikes"]:
        print(f"  {k:>8g}  {g:>+7}M  {('+' if g > 0 else '-') * min(40, int(abs(g) / mx * 40))}")
    print(f"\n--- Paste into PP GEX Zones ---\nCall Wall:   {lv['call_wall']:g}\nPut Wall:    {lv['put_wall']:g}")
    print(f"Zero Gamma:  {lv['flip']:.2f}" if lv["flip"] else "Zero Gamma:  (leave 0)")
    print(f"strike:GEX list:\n{paste_line(lv)}\n")


def render_pine(lv):
    with open(os.path.join(HERE, "PP_GEX_Zones.template.pine"), encoding="utf-8") as f:
        code = f.read()
    code = (code.replace("{{STAMP}}", lv["updated_et"])
                .replace("{{CW}}", f"{lv['call_wall']:.2f}")
                .replace("{{PW}}", f"{lv['put_wall']:.2f}")
                .replace("{{FLIP}}", f"{lv['flip']:.2f}")
                .replace("{{EXTRA}}", paste_line(lv)))
    with open(os.path.join(HERE, "PP_GEX_Zones.pine"), "w", encoding="utf-8") as f:
        f.write(code)


def post_discord(lv):
    url = os.environ.get("DISCORD_WEBHOOK", "").strip()
    if not url:
        return
    regime = "POSITIVE γ (chop/fade)" if lv["total_gex_b"] > 0 else "NEGATIVE γ (trend/fast)"
    lines = "\n".join(f"`{k:>8g}`  {g:+}M" for k, g in lv["strikes"])
    msg = (f"**{lv['ticker']} GEX levels** · {lv['updated_et']}\n"
           f"Spot **{lv['spot']:,.2f}** · Net GEX **{lv['total_gex_b']:+.2f}B** · {regime}\n"
           f"🔵 Call Wall **{lv['call_wall']:,.0f}**\n🟠 Put Wall **{lv['put_wall']:,.0f}**\n"
           f"⚪ Gamma Flip **{lv['flip']:,.2f}**\n\n**Top strikes ($M)**\n{lines}\n\n"
           f"_Market information only, not financial advice._")
    req = urllib.request.Request(url, data=json.dumps({"content": msg[:1990]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "pp-gex"})
    urllib.request.urlopen(req, timeout=20)


def main():
    lv = compute()
    print_report(lv)
    if AUTO:
        with open(os.path.join(HERE, "levels.json"), "w", encoding="utf-8") as f:
            json.dump(lv, f, indent=2)
        render_pine(lv)
        post_discord(lv)
        print("levels.json and PP_GEX_Zones.pine updated.")


if __name__ == "__main__":
    main()
