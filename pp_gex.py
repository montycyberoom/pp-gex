"""
PendingPayout GEX Calculator  (NQ, ES and gold)
Pulls free option chains from Yahoo Finance and works out gamma exposure (GEX) for
three markets:
  * NQ   = NDX + QQQ   (QQQ strikes mapped into NDX points)
  * ES   = SPX + SPY   (SPY strikes mapped into SPX points)
  * GOLD = GLD         (levels in GLD dollars; the indicator converts them to GC)

Three sets are produced:
  * ALL   = every expiration within MAX_DAYS
  * 0DTE  = each underlying's nearest expiration only
  * SWING = every expiration within MAX_DAYS except the nearest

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
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

AUTO = "--auto" in sys.argv
MAX_DAYS = 30         # window for "All" and "Swing"
BUCKET = 25.0         # index points per bucket (set per market below)
ASSETS = {            # key: (index ticker, ETF ticker or None, bucket)
    "nq": ("^NDX", "QQQ", 25.0),
    "es": ("^SPX", "SPY", 10.0),
    "gc": ("GLD", None, 1.0),
}
FUTURES = {"nq": "NQ=F", "es": "ES=F", "gc": "GC=F"}   # trade overnight: used to move spot before the cash open
NAMES = {"nq": "NQ · NDX+QQQ", "es": "ES · SPX+SPY", "gc": "GOLD · GLD"}
RANGE_PCT = 0.08      # strikes within +/- 8% of spot
TOP_N = 14            # strikes kept for the indicator
EXT_N = 2             # extenders beyond each wall
FOCUS_N = 3           # focus levels per set
RISK_FREE = 0.04
HERE = os.path.dirname(os.path.abspath(__file__))
ET = ZoneInfo("America/New_York")


def bs_gamma(S, K, T, iv, r=RISK_FREE):
    T = np.maximum(T, 1 / (365 * 24))
    iv = np.maximum(iv, 0.01)
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    pdf = np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
    return pdf / (S * iv * np.sqrt(T))


def bs_flows(S, df, r=RISK_FREE, floor_h=2.0):
    """Dealer hedge flows in $ (same dealer convention as GEX: long calls, short puts).
    charm: $ dealers must buy (+) or sell (-) per day as time passes, price and IV unchanged.
    vanna: $ dealers must buy (+) or sell (-) if IV drops 1 vol point."""
    K, iv = df["strike"].values, np.maximum(df["iv"].values, 0.01)
    T = np.maximum(df["T"].values, floor_h / (365 * 24))     # floor (default 2 hours)
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * sq)
    d2 = d1 - iv * sq
    pdf = np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
    charm = -pdf * (2 * r * T - d2 * iv * sq) / (2 * T * iv * sq)   # dDelta/dt per year, calls = puts (q=0)
    vanna = -pdf * d2 / iv                                          # dDelta/dIV, calls = puts
    sign = np.where(df["type"].values == "call", 1.0, -1.0)
    pos = sign * df["oi"].values * 100
    return -pos * charm / 365 * S, pos * vanna * 0.01 * S


VOL_INDEX = {"nq": "^VXN", "es": "^VIX", "gc": "^GVZ"}   # live IV gauge the indicator reads for vanna
GRID_N, GRID_H = 17, 8                                    # spot points x time slices in the flow grid


def hours_to_close(now):
    """Hours from now (ET) to the next 4 PM ET weekday close."""
    t = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if now >= t:
        t += timedelta(days=1)
    while t.weekday() >= 5:
        t += timedelta(days=1)
    return (t - now).total_seconds() / 3600


_erf = np.vectorize(math.erf)


def dealer_shares(S, df, r=RISK_FREE):
    """Dealers' net option delta in shares of the underlying (long calls, short puts)."""
    if df.empty:
        return 0.0
    K, iv = df["strike"].values, np.maximum(df["iv"].values, 0.01)
    T = np.maximum(df["T"].values, 0.25 / (365 * 24))
    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    nd1 = 0.5 * (1 + _erf(d1 / math.sqrt(2)))
    delta = np.where(df["type"].values == "call", nd1, nd1 - 1)
    sign = np.where(df["type"].values == "call", 1.0, -1.0)
    return float((sign * df["oi"].values * 100 * delta).sum())


def flow_grid(cn, cq, s_n, s_q, mode, em, now):
    """Charm and vanna across a range of prices and times, so the indicator can read
    the dealer flow at the live price and clock instead of only at the run's price.
    charm[h][i]: $M/day at spot i, h slices after the run (options already expired drop out).
    vanna[i]:    $M per -1 vol point at spot i."""
    dn, _ = select(cn, s_n, mode)
    dq, _ = select(cq, s_q, mode)
    span = max(hours_to_close(now), 1.0)
    half = 2.5 * em if em else s_n * 0.03
    mults = np.linspace((s_n - half) / s_n, (s_n + half) / s_n, GRID_N)
    hs = np.linspace(0, span, GRID_H)
    charm, vanna = [], []
    # hedge map: $ dealers must buy (+) or sell (-) to stay hedged if price moves from the
    # run's price to each grid price (gamma hedging, positions and IV held fixed)
    base = [(dealer_shares(s_n, dn), s_n), (dealer_shares(s_q, dq), s_q)]
    hedge = []
    for m in mults:
        tot = 0.0
        for (b, S0), df in zip(base, (dn, dq)):
            if not df.empty:
                tot += -(dealer_shares(S0 * m, df) - b) * S0 * m
        hedge.append(round(tot / 1e6, 1))
    for h in hs:
        row = []
        for m in mults:
            tot_c = tot_v = 0.0
            for df, S in ((dn, s_n * m), (dq, s_q * m)):
                if df.empty:
                    continue
                d = df.copy()
                d["T"] = d["T"] - h / (365 * 24)
                d = d[d["T"] > 0]
                if d.empty:
                    continue
                c, v = bs_flows(S, d, floor_h=0.25)
                tot_c += c.sum()
                tot_v += v.sum()
            row.append(round(tot_c / 1e6, 1))
            if h == 0:
                vanna.append(round(tot_v / 1e6, 1))
        charm += row
    return {"lo": round(s_n - half, 2), "hi": round(s_n + half, 2), "span_h": round(span, 3),
            "charm": charm, "vanna": vanna, "hedge": hedge}


def zero_dominance(sets):
    """Biggest 0DTE strike vs biggest strike across all expiries (0..1).
    High = today's expiry is what moves price; low = the bigger expiries dominate."""
    big = lambda st: max([abs(g) for _, g, _ in st.get("strikes", [])] or [0])
    a = big(sets["all"])
    return round(big(sets["zero"]) / a, 3) if a else 0.0


def opex_kind(date_str):
    """0 = normal, 1 = monthly expiration (3rd Friday), 2 = quarterly (Mar/Jun/Sep/Dec)."""
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return 0
    if d.weekday() == 4 and 15 <= d.day <= 21:
        return 2 if d.month in (3, 6, 9, 12) else 1
    return 0


def vol_now(key):
    try:
        return float(yf.Ticker(VOL_INDEX[key]).history(period="5d", interval="5m")["Close"].dropna().iloc[-1])
    except Exception as e:
        print(f"  vol index skipped ({VOL_INDEX[key]}): {e}")
        return 0.0


def gex_dollars(S, df):
    g = bs_gamma(S, df["strike"].values, df["T"].values, df["iv"].values)
    sign = np.where(df["type"].values == "call", 1.0, -1.0)
    return sign * g * df["oi"].values * 100 * S * S * 0.01


def spot_of(tk):
    return float(tk.history(period="5d", interval="1m")["Close"].iloc[-1])


def live_spot(tk, fut_symbol):
    """Index/ETF spot, moved by the futures' change since the index's last print.

    Outside 9:30-16:00 the index does not trade, so its last price is yesterday's close
    even when the futures have moved hundreds of points overnight. Scale it by how far
    the futures have moved since that last print. During the cash session, or if the
    futures data is missing, this is just the index's own last price.
    Returns (spot, implied: bool)."""
    h = tk.history(period="5d", interval="1m")["Close"].dropna()
    s, t = float(h.iloc[-1]), h.index[-1]
    if not fut_symbol or in_session(datetime.now(ET)):   # cash market open: use the index itself
        return s, False
    try:
        f = yf.Ticker(fut_symbol).history(period="5d", interval="1m")["Close"].dropna()
        age_min = (f.index[-1] - t).total_seconds() / 60
        if age_min < 5:                                   # index is live: nothing to adjust
            return s, False
        f_then = float(f[f.index <= t].iloc[-1])
        moved = float(f.iloc[-1]) / f_then
        if not 0.85 < moved < 1.15:                       # bad print / roll gap: ignore
            return s, False
        return s * moved, True
    except Exception as e:
        print(f"  futures adjust skipped ({fut_symbol}): {e}")
        return s, False


def fetch_chains(tk):
    """Every expiration within MAX_DAYS: list of (expiry, days, DataFrame)."""
    now = datetime.now(timezone.utc)
    out = []
    for exp in tk.options:
        exp_dt = datetime.strptime(exp, "%Y-%m-%d").replace(hour=16, tzinfo=ET)
        days = (exp_dt - now).total_seconds() / 86400
        if days < 0 or days > MAX_DAYS:
            continue
        chain = tk.option_chain(exp)
        rows = []
        for kind, part in (("call", chain.calls), ("put", chain.puts)):
            p = part.reindex(columns=["strike", "openInterest", "impliedVolatility", "volume"]).copy()
            p.columns = ["strike", "oi", "iv", "vol"]
            p["type"] = kind
            p["T"] = days / 365
            rows.append(p)
        df = pd.concat(rows, ignore_index=True)
        df["oi"] = pd.to_numeric(df["oi"], errors="coerce").fillna(0).astype(float)
        df["iv"] = pd.to_numeric(df["iv"], errors="coerce").fillna(0).astype(float)
        df["vol"] = pd.to_numeric(df["vol"], errors="coerce").fillna(0).astype(float)
        # Cap open-interest outliers (bad Yahoo prints) at 25x this chain's 98th percentile.
        for kind in ("call", "put"):
            m = df["type"] == kind
            oi = df.loc[m, "oi"].fillna(0)
            if (oi > 0).sum() >= 10:
                cap = max(25 * float(oi[oi > 0].quantile(0.98)), 1000.0)
                bad = oi > cap
                if bad.any():
                    for _, r in df.loc[m & bad].iterrows():
                        print(f"  capped OI {tk.ticker} {exp} {kind} {r.strike:g}: {r.oi:,.0f} -> {cap:,.0f}")
                    df.loc[m & bad, "oi"] = cap
        # Yahoo often reports junk IVs (near 0 or huge) outside market hours, which blows up
        # gamma. Replace them with this expiry's median of sensible IVs.
        good = df["iv"].between(0.05, 2.0)
        if good.any():
            df.loc[~good, "iv"] = float(df.loc[good, "iv"].median())
        out.append((exp, days, df))
    return out


def select(chains, spot, mode):
    """mode: all | zero | swing"""
    if mode == "zero":
        picked = chains[:1]
    elif mode == "swing":
        picked = chains[1:]
    else:
        picked = chains
    if not picked:
        return pd.DataFrame(columns=["strike", "oi", "iv", "type", "T"]), []
    df = pd.concat([c[2] for c in picked], ignore_index=True).fillna(0)
    df = df[(df["oi"] > 0) & (df["iv"] > 0)]
    lo, hi = spot * (1 - RANGE_PCT * 2), spot * (1 + RANGE_PCT * 2)
    return df[(df["strike"] >= lo) & (df["strike"] <= hi)], [c[0] for c in picked]


def build_set(cn, cq, s_n, s_q, mode):
    dn, en = select(cn, s_n, mode)
    dq, eq = select(cq, s_q, mode)
    k = s_n / s_q if s_q else 1.0                   # ETF -> index points

    parts = []
    for df, spot, scale, src in ((dn, s_n, 1.0, "ndx"), (dq, s_q, k, "qqq")):
        if df.empty:
            continue
        d = df.copy()
        d["gex"] = gex_dollars(spot, d)
        d["charm"], d["vanna"] = bs_flows(spot, d)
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

    cw, pw = float(near["call"].idxmax()), float(near["put"].idxmin())
    upper, lower = max(cw, pw), min(cw, pw)
    wide = piv[(piv.index >= s_n * (1 - RANGE_PCT * 1.5)) & (piv.index <= s_n * (1 + RANGE_PCT * 1.5))]
    floor_ = 0.10 * float(near["net"].abs().max() or 1)

    def ext(side):
        d = wide[wide.index > upper] if side == "up" else wide[wide.index < lower]
        d = d[d["net"].abs() >= floor_]
        d = d.reindex(d["net"].abs().sort_values(ascending=False).index).head(EXT_N)
        d = d.sort_index(ascending=(side == "up"))          # EXT 1 = first one past the wall
        return [[float(b), round(float(r.net) / 1e6)] for b, r in d.iterrows()]

    top = near.reindex(near["net"].abs().sort_values(ascending=False).index).head(TOP_N)
    strikes = [[float(b), round(float(r.net) / 1e6), round(float(r.ndx) / 1e6)]
               for b, r in top.sort_index(ascending=False).iterrows()]
    return {
        "call_wall": cw,
        "put_wall": pw,
        "ext_up": ext("up"),
        "ext_dn": ext("dn"),
        "flip": round(flip, 2),
        "total_gex_b": round(float(ys[np.argmin(np.abs(xs - s_n))]) / 1e9, 3),
        "charm_m": round(float(all_["charm"].sum()) / 1e6, 1),     # $M dealer flow per day from time decay
        "vanna_m": round(float(all_["vanna"].sum()) / 1e6, 1),     # $M dealer flow per -1 vol pt of IV
        "expirations": sorted(set(en + eq)),
        "strikes": strikes,
    }


def atm_iv(chains, spot):
    """Median ATM IV (strikes within 1% of spot) across expiries 5+ days out.
    Same-day / next-day IV from Yahoo is unreliable outside market hours."""
    pick = [c for c in chains if c[1] >= 5] or [c for c in chains if c[1] >= 0.5] or chains
    vals = []
    for _, _, df in pick[:4]:
        d = df[(abs(df["strike"] - spot) / spot <= 0.01) & (df["iv"] > 0.05) & (df["iv"] < 0.9)]
        if len(d):
            vals.append(float(d["iv"].median()))
    return float(np.median(vals)) if vals else None


def expected_move(cn, cq, s_n, s_q):
    ivs = [v for v in (atm_iv(cn, s_n), atm_iv(cq, s_q)) if v]
    if not ivs:
        return 0.0, 0.0
    iv = float(np.median(ivs))
    return round(iv, 4), round(s_n * iv / math.sqrt(252), 1)


def focus_levels(st, zero, swing, spot, em):
    """Score strikes where independent signals stack; keep the best FOCUS_N."""
    if not st["strikes"]:
        return []
    mx = max(abs(n) for _, n, _ in st["strikes"]) or 1
    def has(set_, k, sign):
        return any(abs(k2 - k) <= BUCKET and n2 * sign > 0 for k2, n2, _ in set_["strikes"])
    out = []
    for k, n, d in st["strikes"]:
        tags, score = [], 40 * abs(n) / mx
        q = n - d
        if d * q > 0 and min(abs(d), abs(q)) >= 0.2 * abs(n):
            score += 25; tags.append("NDX&QQQ")
        if has(zero, k, n) and has(swing, k, n):
            score += 20; tags.append("0DTE&SWING")
        if em > 0 and min(abs(k - (spot + em)), abs(k - (spot - em))) <= 0.25 * em:
            score += 15; tags.append("EM EDGE")
        if k in (st["call_wall"], st["put_wall"]):
            score += 10; tags.append("WALL")
        if em > 0 and abs(k - spot) > 2.5 * em:
            score *= 0.5
        if score >= 35:
            out.append([k, round(score), "/".join(tags) or "SIZE"])
    out.sort(key=lambda x: -x[1])
    return out[:FOCUS_N]


def compute_asset(key):
    global BUCKET
    idx, etf, BUCKET = ASSETS[key]
    ti = yf.Ticker(idx)
    fut = FUTURES.get(key)
    s_n, implied = live_spot(ti, fut)
    if implied:
        print(f"  {idx}: cash market closed, spot moved with {fut} to {s_n:,.2f}")
    cn = fetch_chains(ti)
    if etf:
        te = yf.Ticker(etf)
        s_q, cq = live_spot(te, fut)[0], fetch_chains(te)
    else:
        s_q, cq = s_n, []
    em_iv, em_pts = expected_move(cn, cq, s_n, s_q)
    # Floor every IV at 70% of the real ATM IV. Short-dated quotes from Yahoo can show
    # IVs of ~5% outside market hours, which makes gamma look several times too big.
    if em_iv:
        for chains in (cn, cq):
            for _, _, df in chains:
                df["iv"] = df["iv"].clip(lower=0.7 * em_iv)
    sets = {m: build_set(cn, cq, s_n, s_q, m) for m in ("all", "zero", "swing")}
    for m in sets:
        sets[m]["focus"] = focus_levels(sets[m], sets["zero"], sets["swing"], s_n, em_pts)
    # charm magnet: the biggest POSITIVE-gamma 0DTE strike within one expected move of spot.
    # Into expiry, charm hedging pulls price toward a positive strike (the pin). Negative strikes
    # repel/accelerate instead, so they never count. No positive strike nearby = no magnet.
    reach = em_pts or s_n * 0.01
    pin = [(n, kk) for kk, n, _ in sets["zero"]["strikes"] if abs(kk - s_n) <= reach and n > 0]
    magnet = max(pin)[1] if pin else 0.0
    for m in sets:
        sets[m]["charm_magnet"] = magnet
    now = datetime.now(ET)
    for m in sets:
        try:
            sets[m]["flow_grid"] = flow_grid(cn, cq, s_n, s_q, m, em_pts, now)
        except Exception as e:
            print(f"  flow grid skipped ({key} {m}): {e}")
    return {
        "name": NAMES[key],
        "spot": round(s_n, 2),
        "spot_from_futures": implied,
        "iv_ref": vol_now(key),
        "zdom": zero_dominance(sets),
        "grid_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
        "etf_spot": round(s_q, 2),
        "bucket": BUCKET,
        "em_iv": em_iv,
        "em_pts": em_pts,
        "all": sets["all"],
        "zero_dte": sets["zero"],
        "swing": sets["swing"],
    }


def compute():
    now = datetime.now(ET)
    assets = {}
    for key in ASSETS:
        try:
            assets[key] = compute_asset(key)
        except Exception as e:                       # one market failing must not stop the others
            print(f"[{key}] failed: {e}")
    if "nq" not in assets:
        raise SystemExit("NQ levels failed; nothing written.")
    nq = assets["nq"]
    return {
        "updated_et": now.strftime("%Y-%m-%d %H:%M ET"),
        "updated_ms": int(now.timestamp() * 1000),
        # NQ fields kept at the top level for older readers
        "ndx_spot": nq["spot"], "qqq_spot": nq["etf_spot"], "em_iv": nq["em_iv"], "em_pts": nq["em_pts"],
        "all": nq["all"], "zero_dte": nq["zero_dte"], "swing": nq["swing"],
        "assets": assets,
    }


def strike_line(st):
    return ", ".join(f"{k:g}:{n}:{d}" for k, n, d in st["strikes"])


def ext_line(lst):
    return ", ".join(f"{k:g}:{n}" for k, n in lst)


def focus_line(lst):
    return "; ".join(f"{k:g}:{sc}:{t}" for k, sc, t in lst)


def print_report(lv):
    for key, A in lv["assets"].items():
        print(f"\n=== {A['name']} | spot {A['spot']:,.2f} | {lv['updated_et']} ===")
        z = A["zero_dte"]
        print(f"Charm (0DTE): {z.get('charm_m', 0):+,.0f}M/day, magnet {z.get('charm_magnet', 0):g} | "
              f"Vanna (all): {A['all'].get('vanna_m', 0):+,.0f}M per -1 vol pt")
        print(f"Expected move (1 day, 1 sigma): +/-{A['em_pts']:,.1f} pts  (ATM IV {A['em_iv']*100:.1f}%)")
        for name, k in (("ALL (30 DAYS)", "all"), ("0DTE / NEAREST", "zero_dte"), ("SWING (EX-0DTE)", "swing")):
            st = A[k]
            print(f"\n[{name}]  expirations: {', '.join(st['expirations'][:6])}{' ...' if len(st['expirations']) > 6 else ''}")
            print(f"  Net GEX {st['total_gex_b']:+.2f}B | Call wall {st['call_wall']:g} | Put wall {st['put_wall']:g} | Flip {st['flip']:,.2f}")
            for kk, n, d in st["strikes"]:
                print(f"    {kk:>9g}  {n:>+6}M  (index {d:+}M / ETF {n - d:+}M)")
            print(f"  Extenders up: {ext_line(st['ext_up']) or '-'} | down: {ext_line(st['ext_dn']) or '-'}")
            for i, (kk, sc, t) in enumerate(st["focus"], 1):
                print(f"  FOCUS {i}: {kk:g}  score {sc}  [{t}]")


def levels_ms_from_stamp(stamp):
    """'2026-12-18 09:29 ET' -> ms, or 0."""
    try:
        t = datetime.strptime((stamp or "")[:16], "%Y-%m-%d %H:%M").replace(tzinfo=ET)
        return int(t.timestamp() * 1000)
    except ValueError:
        return 0


def levels_ms(lv):
    """When the levels on the chart were computed (ms). Older files only have the text stamp."""
    from_stamp = levels_ms_from_stamp(lv.get("levels_from"))
    if from_stamp:
        return from_stamp
    if lv.get("levels_ms"):
        return lv["levels_ms"]
    try:
        t = datetime.strptime(lv.get("levels_from", "")[:16], "%Y-%m-%d %H:%M").replace(tzinfo=ET)
        return int(t.timestamp() * 1000)
    except ValueError:
        return lv["updated_ms"]


def auto_block(lv):
    """Pine constants for every market and mode."""
    out = [f'AUTO_STAMP  = "{lv.get("levels_from", lv["updated_et"])}"', f"AUTO_TS     = {lv['updated_ms']}",
           f"LEVELS_TS   = {levels_ms(lv)}"]
    empty = {"call_wall": 0, "put_wall": 0, "flip": 0, "total_gex_b": 0, "strikes": [], "ext_up": [],
             "ext_dn": [], "focus": [], "expirations": []}
    for key in ASSETS:
        A = lv["assets"].get(key)
        P = key.upper()
        for m, k in (("A", "all"), ("Z", "zero_dte"), ("S", "swing")):
            st = A[k] if A else empty
            out += [f"{P}_{m}_CW    = {st['call_wall']:.2f}", f"{P}_{m}_PW    = {st['put_wall']:.2f}",
                    f"{P}_{m}_FLIP  = {st['flip']:.2f}", f"{P}_{m}_NET   = {st['total_gex_b']:.3f}",
                    f'{P}_{m}_EXTRA = "{strike_line(st)}"', f'{P}_{m}_EXTU  = "{ext_line(st["ext_up"])}"',
                    f'{P}_{m}_EXTD  = "{ext_line(st["ext_dn"])}"', f'{P}_{m}_FOCUS = "{focus_line(st["focus"])}"',
                    f"{P}_{m}_CHARM = {st.get('charm_m', 0):.1f}", f"{P}_{m}_VANNA = {st.get('vanna_m', 0):.1f}",
                    f"{P}_{m}_CMAG  = {st.get('charm_magnet', 0):.2f}"]
            g = st.get("flow_grid") or {}
            out += [f"{P}_{m}_GLO   = {g.get('lo', 0):.2f}", f"{P}_{m}_GHI   = {g.get('hi', 0):.2f}",
                    f"{P}_{m}_GSPAN = {g.get('span_h', 0):.3f}",
                    f'{P}_{m}_CGRID = "{",".join(f"{x:g}" for x in g.get("charm", []))}"',
                    f'{P}_{m}_VGRID = "{",".join(f"{x:g}" for x in g.get("vanna", []))}"',
                    f'{P}_{m}_HGRID = "{",".join(f"{x:g}" for x in g.get("hedge", []))}"']
        pl = (lv.get("prev_levels") or {}).get(key, {})
        for m, k in (("A", "all"), ("Z", "zero_dte"), ("S", "swing")):
            q = pl.get(k, {})
            out += [f"{P}_{m}_PCW   = {q.get('call_wall', 0):.2f}", f"{P}_{m}_PPW   = {q.get('put_wall', 0):.2f}",
                    f"{P}_{m}_PFLIP = {q.get('flip', 0):.2f}"]
        zx = (A["zero_dte"]["expirations"] or [""])[0] if A else ""
        out += [f"{P}_ZDOM      = {(A or {}).get('zdom', 0):.3f}", f"{P}_OPEX      = {opex_kind(zx)}"]
        out += [f"{P}_IVREF     = {(A or {}).get('iv_ref', 0):.2f}", f"{P}_GRID_TS   = {(A or {}).get('grid_ms', 0)}"]
        z = A["zero_dte"]["expirations"] if A else []
        out += [f'{P}_Z_EXP     = "{z[0] if z else ""}"', f"{P}_EM_PTS    = {(A or {}).get('em_pts', 0):.2f}",
                f"{P}_OK        = {'true' if A else 'false'}"]
    return "\n".join(out)


def render_pine(lv):
    with open(os.path.join(HERE, "PP_GEX_Zones.template.pine"), encoding="utf-8") as f:
        code = f.read()
    code = code.replace("{{AUTO_BLOCK}}", auto_block(lv))
    with open(os.path.join(HERE, "PP_GEX_Zones.pine"), "w", encoding="utf-8") as f:
        f.write(code)


def post_discord(lv):
    url = os.environ.get("DISCORD_WEBHOOK", "").strip()
    if not url:
        return
    def block(title, st):
        reg = "POSITIVE γ" if st["total_gex_b"] > 0 else "NEGATIVE γ"
        foc = " · ".join(f"F{i} **{k:,.0f}**" for i, (k, _, _) in enumerate(st["focus"], 1))
        return (f"**{title}** · Net {st['total_gex_b']:+.2f}B · {reg}\n"
                f"🔵 Call wall **{st['call_wall']:,.0f}** · 🟠 Put wall **{st['put_wall']:,.0f}** · ⚪ Flip **{st['flip']:,.2f}**"
                + (f"\n🎯 {foc}" if foc else "")
                + (f"\n⏳ Charm {'buy' if st.get('charm_m', 0) >= 0 else 'sell'} ${abs(st.get('charm_m', 0)):,.0f}M/day"
                   f" · Vanna (IV↓) {'buy' if st.get('vanna_m', 0) >= 0 else 'sell'} ${abs(st.get('vanna_m', 0)):,.0f}M/pt"
                   if "charm_m" in st else ""))
    parts = [f"**GEX levels** · {lv['updated_et']}"]
    for key, A in lv["assets"].items():
        parts.append(f"__{A['name']}__ · spot {A['spot']:,.2f} · Exp move ±{A['em_pts']:,.0f}\n"
                     f"{block('0DTE', A['zero_dte'])}\n{block('All 30d', A['all'])}")
    parts.append("_Market information only, not financial advice._")
    msg = "\n\n".join(parts)
    req = urllib.request.Request(url, data=json.dumps({"content": msg[:1990]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "pp-gex"})
    urllib.request.urlopen(req, timeout=20)


def in_session(now):
    """Regular session, Mon-Fri 9:30-16:00 ET: levels are frozen during it."""
    m = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 30 <= m < 16 * 60


def main():
    lv = compute()
    print_report(lv)
    if not AUTO:
        return
    path = os.path.join(HERE, "levels.json")
    now = datetime.now(ET)
    prev = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
    prev_from = (prev or {}).get("levels_from", (prev or {}).get("updated_et", ""))
    if in_session(now) and prev and prev_from[:10] == now.strftime("%Y-%m-%d") and "assets" in prev:
        # Session lock: keep today's pre-market levels (and expected move) until 4 PM so the
        # zones never shift under an open chart. The fresh numbers go to levels_latest.json.
        with open(os.path.join(HERE, "levels_latest.json"), "w", encoding="utf-8") as f:
            json.dump(lv, f, indent=2)
        out = dict(prev)
        out["updated_et"], out["updated_ms"] = lv["updated_et"], lv["updated_ms"]
        out["levels_from"] = prev_from
        out["levels_ms"] = levels_ms_from_stamp(prev_from) or prev.get("levels_ms", prev.get("updated_ms", 0))
        out["locked"] = True
        # Levels stay frozen, but the live dealer-flow grid (charm/vanna by price and time) and
        # its IV reference are refreshed every run so the flow rows stay current.
        out["assets"] = {k: dict(v) for k, v in prev["assets"].items()}
        for key, A in lv["assets"].items():
            if key in out["assets"]:
                tgt = out["assets"][key]
                tgt["iv_ref"], tgt["grid_ms"] = A.get("iv_ref", 0), A.get("grid_ms", 0)
                tgt["zdom"] = A.get("zdom", 0)
                for m in ("all", "zero_dte", "swing"):
                    if m in A and "flow_grid" in A[m] and m in tgt:
                        tgt[m] = dict(tgt[m])
                        tgt[m]["flow_grid"] = A[m]["flow_grid"]
        print(f"\nSession lock: keeping levels from {prev_from}; fresh run saved to levels_latest.json.")
    else:
        out = dict(lv)
        out["levels_from"] = lv["updated_et"]
        out["levels_ms"] = lv["updated_ms"]
        out["locked"] = False
        # remember the previous levels so the chart can show where they were (ghosts)
        if prev and "assets" in prev:
            out["prev_levels"] = {k: {m: {f: A[m].get(f, 0) for f in ("call_wall", "put_wall", "flip")}
                                      for m in ("all", "zero_dte", "swing") if m in A}
                                  for k, A in prev["assets"].items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    render_pine(out)
    if not out["locked"]:
        post_discord(out)
    print("levels.json and PP_GEX_Zones.pine updated.")


if __name__ == "__main__":
    main()
