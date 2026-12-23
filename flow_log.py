"""Log-only experiment: do volume-adjusted 0DTE walls move before price does?

Run on a schedule. Never touches levels.json or the Pine file. Appends one JSON line per run
to flow_log.jsonl: spot, the normal OI walls, and walls where today's volume is blended in
(oi + 0.5*vol, and volume only). Compare the lines with where NQ actually went.
"""
import json
from datetime import datetime

import numpy as np

import pp_gex as g


def walls(df, spot, scale, w_oi, w_vol):
    d = df.copy()
    d["oi"] = w_oi * d["oi"] + w_vol * d["vol"]
    d = d[(d["oi"] > 0) & (d["iv"] > 0)]
    if d.empty:
        return None
    d["gex"] = g.gex_dollars(spot, d)
    d["b"] = np.round(d["strike"] * scale / g.BUCKET) * g.BUCKET
    lo, hi = spot * (1 - g.RANGE_PCT), spot * (1 + g.RANGE_PCT)
    near = d[(d["strike"] >= lo) & (d["strike"] <= hi)]
    call = near[near["type"] == "call"].groupby("b")["gex"].sum()
    put = near[near["type"] == "put"].groupby("b")["gex"].sum()
    return {"cw": float(call.idxmax()) if len(call) else 0.0,
            "pw": float(put.idxmin()) if len(put) else 0.0}


def main():
    g.BUCKET = g.ASSETS["nq"][2]
    idx, etf, _ = g.ASSETS["nq"]
    ti, te = g.yf.Ticker(idx), g.yf.Ticker(etf)
    s_n, _ = g.live_spot(ti, g.FUTURES["nq"])
    s_q = g.live_spot(te, g.FUTURES["nq"])[0]
    k = s_n / s_q
    cn, cq = g.fetch_chains(ti), g.fetch_chains(te)
    out = {"t": datetime.now(g.ET).strftime("%Y-%m-%d %H:%M ET"), "spot": round(s_n, 2)}
    for name, wo, wv in (("oi", 1, 0), ("blend", 1, 0.5), ("vol", 0, 1)):
        parts = []
        if cn:
            parts.append(walls(cn[0][2], s_n, 1.0, wo, wv))
        if cq:
            parts.append(walls(cq[0][2], s_q, k, wo, wv))
        parts = [p for p in parts if p]
        if parts:
            # combine the two books by taking the bucket with the larger wall from each source
            out[name] = {"cw": parts[0]["cw"], "pw": parts[0]["pw"]}
            if len(parts) > 1:
                out[name + "_qqq"] = {"cw": parts[1]["cw"], "pw": parts[1]["pw"]}
    out["vol_total"] = {
        "ndx": float(cn[0][2]["vol"].sum()) if cn else 0.0,
        "qqq": float(cq[0][2]["vol"].sum()) if cq else 0.0,
    }
    with open("flow_log.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
