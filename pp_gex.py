"""
PendingPayout GEX Calculator  (NDX + QQQ combined)
Pulls free option chains from Yahoo Finance for NDX and QQQ, maps QQQ strikes into
NDX points, groups everything into price buckets and works out gamma exposure (GEX).

Two sets are produced:
  * ALL  = every expiration within MAX_DAYS
  * 0DTE = each underlying's nearest expiration only

Run by hand:        python pp_gex.py
Automation mode:    python pp_gex.py --auto
   --auto writes levels.json, renders PP_GEX_Zones.pine from the template,
   and posts to Discord if the DISCORD_WEBHOOK environment variable is set.

Dollar GEX = gamma * OI * 100 * spot^2 * 0.01  (calls +, puts -)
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

AUTO = "--auto" in sys.argv
MAX_DAYS = 7          # "All expirations" window
BUCKET = 25.0         # NDX points per bucket when combining NDX + QQQ
RANGE_PCT = 0.08      # strikes within +/- 8% of spot
TOP_N = 14            # strikes kept for the indicator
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


def spot_of(tk):
    return float(tk.history(period="5d", interval="1m")["Close"].iloc[-1])


def load_chain(tk, spot, nearest_only):
    now = datetime.now(timezone.utc)
    rows, used = [], []
    for exp in tk.options:
        exp_dt = datetime.strptime(exp, "%Y-%m-%d").replace(hour=16, tzinfo=ET)
        days = (exp_dt - now).total_seconds() / 86400
        if days < 0 or days > MAX_DAYS:
            continue
        if nearest_only and used:
            break
        chain = tk.option_chain(exp)
        for kind, part in (("call", chain.calls), ("put", chain.puts)):
            p = part[["strike", "openInterest", "impliedVolatility"]].copy()
            p.columns = ["strike", "oi", "iv"]
            p["type"] = kind
            p["T"] = days / 365
            rows.append(p)
        used.append(exp)
    if not rows:
        return pd.DataFrame(columns=["strike", "oi", "iv", "type", "T"]), used
    df = pd.concat(rows, ignore_index=True).fillna(0)
    df = df[(df["oi"] > 0) & (df["iv"] > 0)]
    lo, hi = spot * (1 - RANGE_PCT * 2), spot * (1 + RANGE_PCT * 2)
    return df[(df["strike"] >= lo) & (df["strike"] <= hi)], used


def build_set(ndx, qqq, s_n, s_q, nearest_only):
    dn, en = load_chain(ndx, s_n, nearest_only)
    dq, eq = load_chain(qqq, s_q, nearest_only)
    k = s_n / s_q                                   # QQQ -> NDX points

    parts = []
    for df, spot, scale, src in ((dn, s_n, 1.0, "ndx"), (dq, s_q, k, "qqq")):
        if df.empty:
            continue
        d = df.copy()
        d["gex"] = gex_dollars(spot, d)
        d["bucket"] = np.round(d["strike"] * scale / BUCKET) * BUCKET
        d["src"] = src
        parts.append(d)
    if not parts:
        raise SystemExit("No option data from Yahoo for NDX or QQQ.")
    all_ = pd.concat(parts, ignore_index=True)

    piv = all_.pivot_table(index="bucket", columns=["type"], values="gex", aggfunc="sum", fill_value=0)
    for c in ("call", "put"):
        if c not in piv:
            piv[c] = 0.0
    piv["net"] = piv["call"] + piv["put"]
    src_net = all_.pivot_table(index="bucket", columns="src", values="gex", aggfunc="sum", fill_value=0)
    piv["ndx"] = src_net["ndx"] if "ndx" in src_net else 0.0

    near = piv[(piv.index >= s_n * (1 - RANGE_PCT)) & (piv.index <= s_n * (1 + RANGE_PCT))]

    # zero gamma: total GEX of both books as NDX moves (QQQ moves in proportion)
    def total(sn):
        t = 0.0
        if not dn.empty:
            t += gex_dollars(sn, dn).sum()
        if not dq.empty:
            t += gex_dollars(sn / k, dq).sum()
        return t
    xs = np.linspace(s_n * (1 - RANGE_PCT), s_n * (1 + RANGE_PCT), 400)
    ys = np.array([total(v) for v in xs])
    flips = np.where(np.diff(np.sign(ys)) != 0)[0]
    flip = 0.0
    if len(flips):
        i = flips[np.argmin(np.abs(xs[flips] - s_n))]
        flip = float(xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]))

    top = near.reindex(near["net"].abs().sort_values(ascending=False).index).head(TOP_N)
    strikes = [[float(b), round(float(r.net) / 1e6), round(float(r.ndx) / 1e6)]
               for b, r in top.sort_index(ascending=False).iterrows()]
    return {
        "call_wall": float(near["call"].idxmax()),
        "put_wall": float(near["put"].idxmin()),
        "flip": round(flip, 2),
        "total_gex_b": round(float(ys[np.argmin(np.abs(xs - s_n))]) / 1e9, 3),
        "expirations": sorted(set(en + eq)),
        "strikes": strikes,
    }


def compute():
    ndx, qqq = yf.Ticker("^NDX"), yf.Ticker("QQQ")
    s_n, s_q = spot_of(ndx), spot_of(qqq)
    now = datetime.now(ET)
    return {
        "updated_et": now.strftime("%Y-%m-%d %H:%M ET"),
        "updated_ms": int(now.timestamp() * 1000),
        "sources": "NDX+QQQ",
        "ndx_spot": round(s_n, 2),
        "qqq_spot": round(s_q, 2),
        "bucket": BUCKET,
        "all": build_set(ndx, qqq, s_n, s_q, nearest_only=False),
        "zero_dte": build_set(ndx, qqq, s_n, s_q, nearest_only=True),
    }


def strike_line(st):
    return ", ".join(f"{k:g}:{n}:{d}" for k, n, d in st["strikes"])


def print_report(lv):
    print(f"\n=== NDX+QQQ GEX | NDX {lv['ndx_spot']:,.2f} | QQQ {lv['qqq_spot']:.2f} | {lv['updated_et']} ===")
    for name, key in (("ALL EXPIRATIONS", "all"), ("0DTE / NEAREST", "zero_dte")):
        st = lv[key]
        print(f"\n[{name}]  expirations: {', '.join(st['expirations'])}")
        print(f"  Net GEX {st['total_gex_b']:+.2f}B | Call wall {st['call_wall']:g} | Put wall {st['put_wall']:g} | Flip {st['flip']:,.2f}")
        for k, n, d in st["strikes"]:
            print(f"    {k:>8g}  {n:>+6}M  (NDX {d:+}M / QQQ {n - d:+}M)")


def render_pine(lv):
    with open(os.path.join(HERE, "PP_GEX_Zones.template.pine"), encoding="utf-8") as f:
        code = f.read()
    a, z = lv["all"], lv["zero_dte"]
    rep = {
        "{{STAMP}}": lv["updated_et"], "{{TS}}": str(lv["updated_ms"]),
        "{{A_CW}}": f"{a['call_wall']:.2f}", "{{A_PW}}": f"{a['put_wall']:.2f}",
        "{{A_FLIP}}": f"{a['flip']:.2f}", "{{A_NET}}": f"{a['total_gex_b']:.3f}", "{{A_EXTRA}}": strike_line(a),
        "{{Z_CW}}": f"{z['call_wall']:.2f}", "{{Z_PW}}": f"{z['put_wall']:.2f}",
        "{{Z_FLIP}}": f"{z['flip']:.2f}", "{{Z_NET}}": f"{z['total_gex_b']:.3f}", "{{Z_EXTRA}}": strike_line(z),
        "{{Z_EXP}}": z["expirations"][0] if z["expirations"] else "",
    }
    for k, v in rep.items():
        code = code.replace(k, v)
    with open(os.path.join(HERE, "PP_GEX_Zones.pine"), "w", encoding="utf-8") as f:
        f.write(code)


def post_discord(lv):
    url = os.environ.get("DISCORD_WEBHOOK", "").strip()
    if not url:
        return
    def block(title, st):
        reg = "POSITIVE γ" if st["total_gex_b"] > 0 else "NEGATIVE γ"
        return (f"**{title}** · Net {st['total_gex_b']:+.2f}B · {reg}\n"
                f"🔵 Call wall **{st['call_wall']:,.0f}** · 🟠 Put wall **{st['put_wall']:,.0f}** · ⚪ Flip **{st['flip']:,.2f}**")
    msg = (f"**NDX+QQQ GEX levels** · {lv['updated_et']}\nNDX {lv['ndx_spot']:,.2f} · QQQ {lv['qqq_spot']:.2f}\n\n"
           f"{block('All expirations', lv['all'])}\n\n{block('0DTE / nearest', lv['zero_dte'])}\n\n"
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
        print("\nlevels.json and PP_GEX_Zones.pine updated.")


if __name__ == "__main__":
    main()
