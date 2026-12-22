"""Tables from saved outputs. usage: v31_analyze.py OUTDIR(with exp/, replay/) TABLEDIR"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
B, T = Path(sys.argv[1]), Path(sys.argv[2]); T.mkdir(parents=True, exist_ok=True)
days = json.loads((B / "replay/days.json").read_text())
jain = lambda x: float(np.sum(x) ** 2 / (len(x) * np.sum(np.square(x)))) if np.any(x) else 1.0
rows, house = [], []
for c in sorted(p.name for p in (B / "exp").iterdir()):
    fs = sorted((B / "exp" / c).glob("seed*.json"))
    if len(fs) < 10: print("incomplete", c, len(fs)); continue
    for f in fs:
        for r in json.loads(f.read_text()):
            vio = np.array(r["violated"]); au = np.array(r["authority"]); v = np.array(r["vmin_ac"])
            un = np.array(r["unprev"] if "unprev" in r else days[str(r["day_seed"])]["unprev"])
            sb, se = np.array(r["soc_bat"]).sum(1), np.array(r["soc_ev"]).sum(1)
            cand, app = np.array(r["candidate_actions_kw"]), np.array(r["applied_actions_kw"]); dem = np.array(r["gen_demand"]).T
            cut = np.maximum(cand - app, 0).sum(0); nd = np.array(r["normalized_discomfort"]); lg = r["log"]
            rows.append(dict(config=c, seed=r["seed"], day=r["day"], steps=r["steps"], total=60 * vio.sum(), controllable=60 * (vio & au).sum(),
                history=60 * (vio & ~au & ~un).sum(), unprev=60 * (vio & ~au & un).sum(), oddctrl=60 * (vio & au & un).sum(),
                evening=60 * vio[17:22].sum(), morning=60 * vio[6:17].sum(), depth=60e3 * np.maximum(.95 - v, 0).sum(), vmin=v.min(),
                bat17=sb[16], bat19=sb[18], bat21=sb[20], ev17=se[16], ev19=se[18], ev21=se[20], evshort=sum(r["terminal_pev_shortfall_kwh"]),
                jain=r["jain_discomfort"], jain_load=jain(nd[:6]), dload=nd[:6].mean(), dev=nd[6:].mean(), cost=r["customer_cost"], profit=r["utility_profit"],
                loss=r["weighted_social_loss"], par=r["PAR"], cutload=cut[:6].sum(), unserved=(dem - app[:, :6]).sum(),
                active=r["projection_active_steps"], ms=np.mean([x["ms"] for x in lg]) if lg else np.nan,
                msp95=np.percentile([x["ms"] for x in lg], 95) if lg else np.nan, corr=sum(x["corr"] for x in lg) if lg else np.nan,
                fallback=sum(x["fallback"] for x in lg)))
            b = list(r["bus"].items())
            for i in range(6): house.append(dict(config=c, seed=r["seed"], hh=b[i][0], bus=b[i][1] + 1, unserved=(dem - app[:, :6]).sum(0)[i],
                                                 share=100*(dem - app[:, :6]).sum(0)[i]/dem[:, i].sum(), cut=cut[i], disc=nd[i]))
            for i in range(4): house.append(dict(config=c, seed=r["seed"], hh=b[6+i][0], bus=b[6+i][1] + 1, unserved=np.nan, share=np.nan, cut=cut[6+i], disc=nd[6+i]))
D = pd.DataFrame(rows); D.to_csv(T / "day_metrics.csv", index=False)
S = D.drop(columns="day").groupby(["config", "seed"]).mean().reset_index(); S.to_csv(T / "seed_metrics.csv", index=False)
M = S.drop(columns="seed").groupby("config").agg(["mean", "std"]); M.to_csv(T / "summary.csv")
H = pd.DataFrame(house).groupby(["config", "hh", "bus"]).mean().reset_index().drop(columns="seed"); H.to_csv(T / "household.csv", index=False)
rng = np.random.default_rng(2026); IDX = rng.integers(0, 10, (10000, 10))
def pair(a, b, m):
    x = S[S.config == a].set_index("seed")[m]; y = S[S.config == b].set_index("seed")[m]; d = (x - y).to_numpy()
    lo, hi = np.percentile(d[IDX].mean(1), [2.5, 97.5])
    p = 1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue
    return dict(a=a, b=b, metric=m, diff=d.mean(), lo=lo, hi=hi, p=p)
met = ["total", "controllable", "history", "unprev", "evening", "depth", "bat17", "bat19", "bat21", "ev17", "jain", "jain_load", "cost", "profit", "loss", "par", "unserved", "ms", "corr"]
P = []; have = set(S.config)
for a in have:
    for b in ("single", "H3", "H3RF", "H24RF"):
        if a != b and b in have and not a.startswith(("nominal", "load")):
            for m in met:
                if not (S[S.config.isin([a, b])][m].isna().any()): P.append(pair(a, b, m))
if {"nominal_single", "nominal_H3RF"} <= have: P += [pair("nominal_H3RF", "nominal_single", m) for m in met]
for h in ("3.0", "3.5"):
    for k in ("H3RF", "H24RF"):
        if {f"load{h}_{k}", f"load{h}_single"} <= have: P += [pair(f"load{h}_{k}", f"load{h}_single", m) for m in met]
P = pd.DataFrame(P); P["p_holm"] = np.nan
MAIN = ["H3", "H3R", "H3F", "H3RF"]                        # Holm over the four variants, per metric
for m in met:
    q = P[(P.b == "single") & P.a.isin(MAIN) & (P.metric == m)].sort_values("p"); run = 0
    for k, (i, r) in enumerate(q.iterrows()): run = max(run, min(1, r.p * (len(q) - k))); P.loc[i, "p_holm"] = run
P.to_csv(T / "paired.csv", index=False)
L = []
for f in sorted((B / "replay").glob("labels_*.json")):
    x = pd.DataFrame(json.loads(f.read_text())); x["config"] = f.stem[7:]; L.append(x)
if L: L = pd.concat(L); L.to_csv(T / "labels.csv", index=False)
d = pd.DataFrame(days.values()); d["unprev_n"] = d.unprev.map(sum); d["best_n"] = d.best.map(lambda b: b[0])
d[["seed", "day", "unprev_n", "best_n", "model_bound", "status"]].to_csv(T / "day_replay.csv", index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 300)
    print(M.xs("mean", axis=1, level=1).round(3).T.to_string())
    print(d.status.value_counts(), 60 * d.unprev_n.mean(), 60 * d.best_n.mean(), 60 * d.model_bound.mean())
    if len(L): print(L.groupby(["config", "label"]).size().unstack()); print(L[L.config=="single"].groupby(["t", "label"]).size().unstack())
