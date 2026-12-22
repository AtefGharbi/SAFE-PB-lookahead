"""Offline explanation of violations. usage: v31_replay.py EXP_DIR OUT CONFIG[,CONFIG..]
Part 1 (per day, independent of the controller): reachable-state AC certificate for each hour and the
  minimum number of violated hours over all dispatches from the same initial charge (MILP + AC check).
Part 2 (per violated hour of each CONFIG): label
  unpreventable : AC voltage < floor with every device at the lowest power it can reach from midnight
  preventable   : AC-verified day schedule clears this hour and keeps every hour the run satisfied
  displaceable  : the hour can be cleared, but not without violating an hour that the run satisfied
  unresolved    : no AC-verified schedule found and the model's residual is within its error (<5e-4 p.u.)"""
import os, sys, json
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from safe_pb.data_loader import build_tier_a_scenario
from safe_pb.environment import EnvConfig
from safe_pb.feeder_model import build_feeder
from safe_pb.horizon_safety import HorizonEnv, Plant, HorizonProgram
YAML = str(ROOT / "config" / "tier_a_wan2022.yaml"); TOPO = build_feeder(); TOL = 1e-6

class Day:
    def __init__(self, seed):
        sc = build_tier_a_scenario(YAML, random_seed=seed)
        self.P = P = Plant(HorizonEnv(sc, TOPO, EnvConfig(base_scale=0.25, homes_per_bus=4.0)))
        self.gen = sc.gen_demand_kwh; self.pf, self.qf = P.fixed(sc.nondispatch_demand_kwh, sc.pv_profiles_kw)
        self.low = np.hstack([(self.gen * P.lof[:, None]).T, P.reach_lower(0, P.E0, 24)])
        self.vreach = P.volts(self.pf, self.qf, self.low).min(1)
        self.unprev = self.vreach < P.vmin - TOL
    def prog(self): return HorizonProgram(self.P, 0, 24, self.P.E0, self.gen, self.pf, self.qf)
    def bias(self, a): return self.P.volts(self.pf, self.qf, a) - self.P.vlin(self.pf, self.qf, a)

def min_count(D):
    P = D.P; bias = D.bias(D.low); best = None; bound = None; seen = []
    for it in range(8):
        pr = D.prog(); N = pr.N
        A, b = pr.ineq(bias, P.vmin + 2e-6); sc = np.ones(N); sc[pr.scol] = 1e-3
        A = sp.diags(np.full(A.shape[0], 1e3)) @ A @ sp.diags(sc)
        Z = sp.hstack([sp.csr_matrix((np.ones(24), (np.arange(24), pr.scol)), shape=(24, N)), -60 * sp.identity(24)])
        ub = np.where(np.isfinite(pr.ub), pr.ub, np.inf)
        r = milp(np.r_[np.zeros(N), np.where(D.unprev, 0.0, 1.0)], integrality=np.r_[np.zeros(N), np.ones(24)],
                 bounds=Bounds(np.r_[pr.lb, D.unprev.astype(float)], np.r_[ub, np.ones(24)]),
                 constraints=[LinearConstraint(sp.hstack([A, sp.csr_matrix((A.shape[0], 24))]), -np.inf, b * 1e3),
                              LinearConstraint(sp.hstack([pr.Aeq, sp.csr_matrix((pr.Aeq.shape[0], 24))]), pr.beq, pr.beq),
                              LinearConstraint(Z, -np.inf, 0)],
                 options=dict(time_limit=60, mip_rel_gap=0))
        if r.x is None: return best, bound, "solver"
        a = pr.actions(r.x[:N]); v = P.volts(D.pf, D.qf, a).min(1)
        n = int((v < P.vmin - TOL).sum()); model = int(round(r.fun)) + int(D.unprev.sum())
        if best is None or n < best[0]: best = (n, (v < P.vmin - TOL).tolist())
        bound = model; nb = D.bias(a)
        if n <= model and r.status == 0: return best, model, "closed"
        if np.abs(nb - bias).max() < 1e-7: break
        bias = nb
    return best, bound, "gap"

def clean(D, tau, ok):
    P = D.P; need = np.where(ok)[0].tolist() + [tau]; bias = D.bias(D.low); res = np.inf
    for it in range(12):
        pr = D.prog(); r = pr.lp(pr.scol[need], bias, P.vmin + 2e-6)
        if r is None: return "unresolved", np.nan
        a = pr.actions(r[1]); v = P.volts(D.pf, D.qf, a).min(1)
        if v[need].min() >= P.vmin - TOL: return "preventable", 0.0
        res = r[0]; nb = D.bias(a)
        if np.abs(nb - bias).max() < 1e-7: break
        bias = nb
    return ("displaceable" if res > 5e-4 else "unresolved"), float(res)

if __name__ == "__main__":
    exp, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    days = {}
    f1 = out / "days.json"; D1 = json.loads(f1.read_text()) if f1.exists() else {}
    for s in range(10):
        for d in range(10):
            seed = 9_000_000 + s * 10_000 + d; days[seed] = Day(seed)
            if str(seed) in D1: continue
            b, m, st = min_count(days[seed])
            D1[str(seed)] = dict(seed=s, day=d, unprev=days[seed].unprev.tolist(), vreach=days[seed].vreach.tolist(),
                                 best=b, model_bound=m, status=st)
            f1.write_text(json.dumps(D1))
        print("days", s, flush=True)
    for c in sys.argv[3].split(","):
        f = out / f"labels_{c}.json"
        if f.exists(): continue
        L = []
        for s in range(10):
            for r in json.loads((exp / c / f"seed{s}.json").read_text()):
                D = days[r["day_seed"]]; vio = np.array(r["violated"])
                for t in np.where(vio)[0]:
                    lab, res = ("unpreventable", None) if D.unprev[t] else clean(D, int(t), ~vio)
                    L.append(dict(seed=s, day=r["day"], t=int(t), label=lab, residual=res, authority=r["authority"][t]))
        f.write_text(json.dumps(L)); print(c, {k: sum(x["label"] == k for x in L) for k in {x["label"] for x in L}}, flush=True)
