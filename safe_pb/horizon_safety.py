"""Rolling-horizon, reserve-aware, fairness-weighted safety layer.

At each step t the layer plans h = 0..H-1 with forecasts available at t and
applies only the first action. Lexicographic objective:
  1. voltage slack  (a) current step if it is recoverable, (b) recoverable future
     steps, (c) non-recoverable steps;
  2. forecast-based reserve shortfall at the end of the horizon;
  3. squared deviation from the policy actions, weighted by cumulative discomfort.
Per-step AC biases are refreshed over the whole horizon after every solve and the
first action is AC-checked before it is dispatched.
"""
from __future__ import annotations
import copy, dataclasses, time
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
import clarabel
import torch

from .environment import SafePBEnv, ev_available
from .episode_metrics import discomfort_normalizers
from .feeder_model import ac_powerflow_check

INF = np.inf


class FastFeeder:
    """Vectorised radial AC power flow (backward/forward sweep, constant PQ)."""

    def __init__(self, topo, base_scale):
        self.buses = list(topo.non_slack_buses)
        self.ix = {b: i for i, b in enumerate(self.buses)}
        n = len(self.buses)
        on_path = np.zeros((n, n))            # on_path[b, l]: line feeding l lies on path(0,b)
        z = np.zeros(n, complex)
        for b in self.buses:
            z[self.ix[b]] = complex(*topo.line_of_bus[b][2:]) / topo.vn_kv ** 2   # p.u. on 1 MVA
            for m in topo.path_to_root[b][1:]:
                on_path[self.ix[b], self.ix[m]] = 1.0
        self.Z = (on_path * z) @ on_path.T
        self.R, self.X = self.Z.real, self.Z.imag
        self.p0 = np.array([topo.base_p_mw.get(b, 0.0) * base_scale for b in self.buses])
        self.q0 = np.array([topo.base_q_mvar.get(b, 0.0) * base_scale for b in self.buses])

    def ac(self, p, q):
        """p, q: (..., n) extra injections [MW, MVAr] (load positive). Returns |V|."""
        S = (np.atleast_2d(p) + self.p0) + 1j * (np.atleast_2d(q) + self.q0)
        V = np.ones_like(S)
        for _ in range(100):
            Vn = 1.0 - np.conj(S / V) @ self.Z.T
            if np.max(np.abs(Vn - V)) < 1e-11:
                V = Vn; break
            V = Vn
        return np.abs(V)

    def lin(self, p, q):
        return 1.0 - (np.atleast_2d(p) + self.p0) @ self.R.T - (np.atleast_2d(q) + self.q0) @ self.X.T


class Plant:
    """Static device/network data shared by the layer and the offline replays."""

    def __init__(self, env: SafePBEnv):
        sc, cfg = env.scenario, env.cfg
        self.T, self.vmin, self.kap = sc.T, cfg.v_min, cfg.q_over_p
        self.hb = cfg.homes_per_bus / 1000.0
        self.net = FastFeeder(env.topo, cfg.base_scale)
        self.ng, self.ne, self.nb = env.n_gen, env.n_pev, env.n_bat
        self.n = self.ng + self.ne + self.nb
        ids = env.household_ids
        self.dev_bus = [env.bus_map[i] for i in ids]
        nB = len(self.net.buses)
        self.M = np.zeros((nB, self.n))
        for j, b in enumerate(self.dev_bus): self.M[self.net.ix[b], j] += self.hb
        self.G = (self.net.R + self.kap * self.net.X) @ self.M          # v = vbar - G a
        self.Mnon = np.zeros((nB, env.n_nondispatch)); self.Mpv = np.zeros((nB, env.n_pv))
        for j, i in enumerate(env.non_ids): self.Mnon[self.net.ix[env.bus_map[i]], j] += self.hb
        for j, i in enumerate(env.pv_ids): self.Mpv[self.net.ix[env.bus_map[i]], j] += self.hb
        ev, ba = sc.pevs, sc.batteries
        f = lambda a, b: np.array(a + b, float)
        self.pmax = f([e.p_rated_kw for e in ev], [b.p_max_kw for b in ba])
        self.ec = f([e.mu_c for e in ev], [b.eta_c for b in ba])
        self.ed = f([e.mu_d for e in ev], [b.eta_d for b in ba])
        self.Emin = f([e.C_m for e in ev], [0.0] * len(ba))
        self.Emax = f([e.C_M for e in ev], [b.capacity_kwh for b in ba])
        self.ET = np.array([e.ET for e in ev], float)
        self.E0 = f([e.E0 for e in ev], [b.soc0_kwh for b in ba])
        self.lof = np.array([1 - l.dr_max_frac for l in sc.gen_loads])
        self.hif = np.array([1 - l.dr_min_frac for l in sc.gen_loads])
        self.avail = np.array([ev_available(h) for h in range(self.T)])
        self.ns = self.ne + self.nb

    def fixed(self, non, pv):
        """non (5,K), pv (6,K) -> bus P, Q arrays (K, nB) in MW/MVAr."""
        pn = (self.Mnon @ non).T
        return pn - (self.Mpv @ pv).T, self.kap * pn

    def volts(self, pf, qf, a):
        pa = np.atleast_2d(a) @ self.M.T
        return self.net.ac(pf + pa, qf + self.kap * pa)

    def vlin(self, pf, qf, a):
        pa = np.atleast_2d(a) @ self.M.T
        return self.net.lin(pf + pa, qf + self.kap * pa)

    def storage_rate(self, t):
        """(charge, discharge) power limits at hour t, storage order [EVs, batteries]."""
        m = np.r_[np.full(self.ne, float(self.avail[t])), np.ones(self.nb)]
        return self.pmax * m

    def ev_floor(self, t_end):
        """Least EV energy at the start of hour t_end that keeps the target reachable."""
        k = int(self.avail[t_end:].sum())
        return np.maximum(self.ET - k * self.pmax[:self.ne] * self.ec[:self.ne], self.Emin[:self.ne])

    def reach_lower(self, t0, E, K):
        """Lowest power each storage unit can take at each step t0..t0+K-1 given energy E at t0,
        choosing ITS OWN earlier dispatch freely (each step considered separately)."""
        out = np.zeros((K, self.ns))
        hi = E.copy()                       # highest reachable energy before the step
        for k in range(K):
            t = t0 + k; r = self.storage_rate(t)
            need = self.Emin.copy()
            need[:self.ne] = self.ev_floor(t + 1)      # energy that must remain after the step
            dE = need - hi                              # (negative = may discharge)
            lb = np.where(dE > 0, dE / self.ec, dE * self.ed)
            out[k] = np.clip(lb, -r, r)
            hi = np.minimum(hi + r * self.ec, self.Emax)
        return out


@dataclass
class LayerConfig:
    H: int = 3
    reserve: bool = False
    kappa: float = 0.0            # fairness gain (0 = identity weights)
    max_corr: int = 4
    vtol: float = 2e-6            # interior margin used in the model [p.u.]
    reserve_on: str = "both"      # ablation: "both", "ev" or "battery"
    reserve_first: bool = False   # sensitivity: reserve before non-recoverable slack
    plain_slack: bool = False     # sensitivity: one undifferentiated slack sum
    skip_bad: bool = False        # sensitivity: do not minimise slack in non-recoverable steps


class HorizonProgram:
    """Sparse LP/QP over K steps. Per-step variables: g, c, d, E(end of step), s (worst-bus slack)."""

    def __init__(self, P: Plant, t0, K, E, gen, pf, qf):
        self.P, self.t0, self.K = P, t0, K
        self.nv = P.ng + 3 * P.ns + 1
        N = self.nv * K
        self.N = N + P.ns                      # + reserve-shortfall variables
        lb, ub = np.full(self.N, 0.0), np.full(self.N, INF)
        rows, cols, vals, rhs = [], [], [], []
        o = lambda h: h * self.nv
        for h in range(K):
            r = P.storage_rate(t0 + h); b = o(h)
            lb[b:b + P.ng], ub[b:b + P.ng] = gen[:, h] * P.lof, gen[:, h] * P.hif
            for q in (P.ng, P.ng + P.ns): ub[b + q:b + q + P.ns] = r
            e = b + P.ng + 2 * P.ns
            lb[e:e + P.ns], ub[e:e + P.ns] = P.Emin, P.Emax
            lb[e:e+P.ns] = np.minimum(lb[e:e+P.ns], E) if h == 0 else lb[e:e+P.ns]
            for i in range(P.ns):              # E_h - E_{h-1} - ec c + d/ed = 0
                m = h * P.ns + i
                rows += [m] * 3; cols += [e + i, b + P.ng + i, b + P.ng + P.ns + i]
                vals += [1.0, -P.ec[i], 1.0 / P.ed[i]]
                if h: rows.append(m); cols.append(e - self.nv + i); vals.append(-1.0); rhs.append(0.0)
                else: rhs.append(E[i])
        # EV target must stay reachable after the horizon (capped at what is physically reachable)
        e = o(K - 1) + P.ng + 2 * P.ns
        fl = P.ev_floor(t0 + K)
        best = np.minimum(E[:P.ne] + P.avail[t0:t0 + K].sum() * P.pmax[:P.ne] * P.ec[:P.ne], P.Emax[:P.ne])
        lb[e:e + P.ne] = np.maximum(lb[e:e + P.ne], np.minimum(fl, best) - 1e-7)
        self.Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(K * P.ns, self.N)); self.beq = np.array(rhs)
        self.lb, self.ub = lb, ub
        # action selector  a = Sel x   (K*n rows)
        I = np.eye(P.ns)
        S1 = np.zeros((P.n, self.nv)); S1[:P.ng, :P.ng] = np.eye(P.ng)
        S1[P.ng:, P.ng:P.ng + P.ns] = I; S1[P.ng:, P.ng + P.ns:P.ng + 2 * P.ns] = -I
        self.Sel = sp.hstack([sp.block_diag([sp.csr_matrix(S1)] * K), sp.csr_matrix((K * P.n, P.ns))]).tocsr()
        V1 = np.zeros((len(P.net.buses), self.nv)); V1[:, :] = P.G @ S1; V1[:, -1] = -1.0
        self.Av = sp.hstack([sp.block_diag([sp.csr_matrix(V1)] * K), sp.csr_matrix((K * len(P.net.buses), P.ns))]).tocsr()
        self.v0 = P.vlin(pf, qf, np.zeros((K, P.n)))       # lossless model, devices off
        self.scol = np.array([o(h) + self.nv - 1 for h in range(K)])
        self.ecol = np.array([e + i for i in range(P.ns)])  # end-of-horizon energies
        self.rcol = np.arange(N, N + P.ns)
        self.A_extra, self.b_extra = [], []

    def set_reserve(self, Ereq):
        """rho_i >= Ereq_i - E_i(end)"""
        ns = self.P.ns
        A = sp.csr_matrix((np.r_[-np.ones(ns), -np.ones(ns)],
                           (np.r_[np.arange(ns), np.arange(ns)], np.r_[self.ecol, self.rcol])), shape=(ns, self.N))
        self.A_extra.append(A); self.b_extra.append(-Ereq)

    def cap(self, cols, value):
        self.A_extra.append(sp.csr_matrix((np.ones(len(cols)), (np.zeros(len(cols), int), cols)), shape=(1, self.N)))
        self.b_extra.append(np.array([value]))

    def ineq(self, bias, vmin):
        A = sp.vstack([self.Av] + self.A_extra).tocsr()
        return A, np.concatenate([(self.v0 + bias - vmin).ravel()] + self.b_extra)

    # Voltage rows are scaled so that p.u. slack is of order one in the solver.
    VS = 1000.0

    def lp(self, cols, bias, vmin):
        c = np.zeros(self.N); c[cols] = 1.0
        A, b = self.ineq(bias, vmin)
        nvrow = self.Av.shape[0]
        sc = np.ones(A.shape[0]); sc[:nvrow] = self.VS
        col = np.ones(self.N); col[self.scol] = 1.0 / self.VS
        A2 = sp.diags(sc) @ A @ sp.diags(col)
        r = linprog(c, A_ub=A2, b_ub=b * sc, A_eq=self.Aeq, b_eq=self.beq,
                    bounds=np.c_[self.lb, self.ub], method="highs")
        if r.x is None: return None
        x = r.x * col
        return float(x[cols].sum()), x

    def qp(self, w, aref, bias, vmin, eps=1e-5):
        """min 1/2 sum w (a - aref)^2 + eps*sum(c+d)"""
        W = sp.diags(np.tile(w, self.K))
        Pm = sp.triu(self.Sel.T @ W @ self.Sel).tocsc()
        q = -self.Sel.T @ (W @ aref.ravel())
        for h in range(self.K):
            b = h * self.nv + self.P.ng; q[b:b + 2 * self.P.ns] += eps
        A, b = self.ineq(bias, vmin)
        nvrow = self.Av.shape[0]
        sc = np.ones(A.shape[0]); sc[:nvrow] = self.VS
        col = np.ones(self.N); col[self.scol] = 1.0 / self.VS; D = sp.diags(col)
        fu = np.where(np.isfinite(self.ub))[0]
        I = sp.identity(self.N, format="csr")
        G = sp.vstack([self.Aeq, sp.diags(sc) @ A @ D, -I, I[fu]]).tocsc()
        hvec = np.r_[self.beq, b * sc, -self.lb / col, self.ub[fu] / col[fu]]
        cones = [clarabel.ZeroConeT(self.Aeq.shape[0]), clarabel.NonnegativeConeT(len(hvec) - self.Aeq.shape[0])]
        st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 100
        st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-9
        s = clarabel.DefaultSolver(Pm, q * col, G, hvec, cones, st).solve()
        ok = str(s.status) in ("Solved", "AlmostSolved")
        return (np.array(s.x) * col if ok else None), str(s.status)

    def actions(self, x):
        return (self.Sel @ x).reshape(self.K, self.P.n)


def backward_reserve(P: Plant, t1, gen, non, pv):
    """Energy each storage unit should hold at the start of hour t1 so that every recoverable
    hour t1..T-1 can be supported. gen/non/pv are forecasts for hours t1..T-1."""
    K = P.T - t1
    Ereq = np.r_[P.ET, np.zeros(P.nb)]
    if K <= 0: return None
    pf, qf = P.fixed(non, pv)
    lo = (gen * P.lof[:, None]).T                                   # flexible load at its lower bound
    rates = np.array([P.storage_rate(t1 + k) for k in range(K)])
    grid = np.linspace(-1, 1, 41)                                   # -1 full discharge ... +1 full charge
    a = np.concatenate([np.repeat(lo[None], 41, 0), grid[:, None, None] * rates[None]], axis=2)
    v = P.volts(np.repeat(pf[None], 41, 0).reshape(-1, pf.shape[1]),
                np.repeat(qf[None], 41, 0).reshape(-1, qf.shape[1]), a.reshape(-1, P.n)).min(1).reshape(41, K)
    ok = v >= P.vmin
    for k in range(K - 1, -1, -1):
        g = grid[ok[:, k]].max() if ok[:, k].any() else 0.0          # largest admissible joint level
        need = np.where(g < 0, -g * rates[k] / P.ed, -g * rates[k] * P.ec)
        Ereq = np.clip(Ereq + need, P.Emin, P.Emax)
    return Ereq


class Forecaster:
    """Matched forecast errors: lead-dependent, autocorrelated, with a component common to all
    loads (or PV systems). The current hour is metered. Identical for every method on a given day."""

    def __init__(self, scenario, day_seed, scale=1.0, sL=(0.03, 0.10), sP=(0.08, 0.25), rho=0.8, common=0.5):
        self.sc = scenario; self.scale = scale
        T = scenario.T; rng = np.random.default_rng([day_seed, 31])
        self.eps = {}
        leads = np.arange(1, T)
        for name, n, (a, b) in (("gen", scenario.gen_demand_kwh.shape[0], sL),
                                ("non", scenario.nondispatch_demand_kwh.shape[0], sL),
                                ("pv", scenario.pv_profiles_kw.shape[0], sP)):
            sig = a + (b - a) * np.minimum((leads - 1) / 23.0, 1.0) ** 0.5
            e = rng.standard_normal((T, n, T - 1)); c = rng.standard_normal((T, 1, T - 1))
            z = np.sqrt(common) * c + np.sqrt(1 - common) * e
            for l in range(1, T - 1): z[:, :, l] = rho * z[:, :, l - 1] + np.sqrt(1 - rho ** 2) * z[:, :, l]
            self.eps[name] = z * sig[None, None, :]

    def get(self, t):
        out = []
        for name, y in (("gen", self.sc.gen_demand_kwh), ("non", self.sc.nondispatch_demand_kwh),
                        ("pv", self.sc.pv_profiles_kw)):
            f = y[:, t:].copy(); K = f.shape[1]
            if K > 1: f[:, 1:] = np.maximum(f[:, 1:] * (1 + self.scale * self.eps[name][t][:, :K - 1]), 0.0)
            out.append(f)
        return out


class HorizonEnv(SafePBEnv):
    """SafePBEnv whose safety layer is the rolling-horizon program."""

    def attach(self, layer: LayerConfig, forecaster: Forecaster, actors):
        self.layer, self.fc, self.actors = layer, forecaster, actors
        self.plant = Plant(self)
        self.cum_disc = np.zeros(self.n_gen + self.n_pev)
        self.log = []
        return self

    def household_step(self, act):
        self._now = np.asarray(act)
        out = super().household_step(act)
        self.cum_disc = self.cum_disc + out[4]["fairness_discomfort"]
        return out

    # --- policy reference over the horizon -------------------------------------------------
    def _reference(self, a0, gen, non, pv, K):
        P, t0 = self.plant, self.t
        ref = np.zeros((K, P.n)); ref[0] = a0
        if K == 1: return ref
        T = P.T
        sim = copy.copy(self)
        pad = lambda y, f: np.concatenate([y[:, :t0], f], axis=1)
        s = self.scenario
        sim.scenario = dataclasses.replace(s, gen_demand_kwh=pad(s.gen_demand_kwh, gen),
                                           nondispatch_demand_kwh=pad(s.nondispatch_demand_kwh, non),
                                           pv_profiles_kw=pad(s.pv_profiles_kw, pv))
        sim._pev_infeasibility_events = []
        E = np.r_[self.pev_soc, self.battery_soc].astype(float)
        sim.last_prices = self.last_prices
        for h in range(K):
            if h:
                sim.t = t0 + h; sim.pev_soc, sim.battery_soc = E[:P.ne].copy(), E[P.ne:].copy()
                with torch.no_grad():
                    u = self.actors[0].sample(torch.as_tensor(sim._utility_obs()).unsqueeze(0), deterministic=True)[0]
                    ho = SafePBEnv.utility_announce_price(sim, u.squeeze(0).numpy())
                    x = self.actors[1].sample(torch.as_tensor(ho), deterministic=True)[0].numpy()[:, 0]
                sim.last_prices = sim._pending_prices
                lo, hi = np.zeros(P.n), np.zeros(P.n)
                lo[:P.ng], hi[:P.ng] = gen[:, h] * P.lof, gen[:, h] * P.hif
                for j, e in enumerate(s.pevs): lo[P.ng + j], hi[P.ng + j] = sim._pev_bounds(j, e, sim.t)
                for k, b in enumerate(s.batteries): lo[P.ng + P.ne + k], hi[P.ng + P.ne + k] = sim._battery_bounds(k, b)
                ref[h] = lo + (x + 1) / 2 * np.maximum(hi - lo, 0)
            p = ref[h, P.ng:]
            E = np.clip(E + np.where(p > 0, P.ec * p, p / P.ed), P.Emin, P.Emax)
        return ref

    def _weights(self, gen):
        P, L = self.plant, self.layer
        w = np.ones(P.n)
        if L.kappa > 0:
            s = self.scenario; past = s.gen_demand_kwh[:, :self.t]
            est = dataclasses.replace(s, gen_demand_kwh=np.concatenate([past, gen], axis=1))
            d = np.maximum(self.cum_disc / discomfort_normalizers(est), 0.0)
            if d.mean() > 0:
                m = 1 + L.kappa * d / d.mean(); w[:len(d)] = m / m.mean()
        return w

    # --- the layer -------------------------------------------------------------------------
    def _project_hook(self, topo, monitored, devices, a_hat, **kw):
        tic = time.perf_counter()
        P, L, t = self.plant, self.layer, self.t
        K = min(L.H, P.T - t)
        gen, non, pv = self.fc.get(t)
        lb0 = np.array([d.lb_kw for d in devices]); ub0 = np.array([d.ub_kw for d in devices])
        E = np.r_[self.pev_soc, self.battery_soc].astype(float)
        gH, nH, vH = gen[:, :K], non[:, :K], pv[:, :K]
        pf, qf = P.fixed(nH, vH)
        ref = self._reference(a_hat, gen, non, pv, K)
        # recoverable steps: AC check at the reachable lower bound
        low = np.hstack([(gH * P.lof[:, None]).T, P.reach_lower(t, E, K)]); low[0] = lb0
        rec = P.volts(pf, qf, low).min(1) >= P.vmin
        Ereq = backward_reserve(P, t + K, gen[:, K:], non[:, K:], pv[:, K:]) if L.reserve else None
        if Ereq is not None and L.reserve_on == "ev": Ereq[P.ne:] = P.Emin[P.ne:]
        if Ereq is not None and L.reserve_on == "battery": Ereq[:P.ne] = P.Emin[:P.ne]
        w = self._weights(gen)
        vmin = P.vmin + L.vtol
        bias = P.volts(pf, qf, ref) - P.vlin(pf, qf, ref)
        solves, fallback, status = 0, False, ""
        a0, slack, short = None, 0.0, 0.0
        for k in range(L.max_corr + 1):
            prog = HorizonProgram(P, t, K, E, gH, pf, qf)
            # first step uses the exact device bounds of the environment
            prog.lb[:P.ng], prog.ub[:P.ng] = lb0[:P.ng], ub0[:P.ng]
            x = self._solve(prog, rec, Ereq, w, ref, bias, vmin); solves += 1
            x, slack, short, status = x
            if x is None: a = np.vstack([np.clip(a_hat, lb0, ub0), ref[1:]]); fallback = True
            else: a = prog.actions(x)
            a0 = np.clip(a[0], lb0, ub0); a[0] = a0
            v = P.volts(pf, qf, a)
            nb = v - P.vlin(pf, qf, a)
            change = np.abs(nb - bias).max()
            if fallback: break
            if rec[0] and v[0].min() >= P.vmin: break          # AC-feasible first action
            if not rec[0] and change < 1e-6: break
            if k < L.max_corr: bias = nb
        if rec[0] and v[0].min() < P.vmin:                      # certified fallback
            a0 = lb0.copy(); fallback = True
        elapsed = time.perf_counter() - tic
        vd = v[0]
        self.log.append(dict(t=t, ms=1e3 * elapsed, corr=k, fallback=fallback, rec0=bool(rec[0]), nrec=int(rec.sum()),
                             slack=slack, short=short, status=status))
        return {"a_star": a0, "linear_v_after": dict(enumerate(vd.tolist())),
                "projection_distance": float(np.linalg.norm(a0 - a_hat)) if np.abs(a0 - a_hat).max() > 1e-4 else 0.0,
                "min_total_slack": slack, "corrections_used": k}

    def _solve(self, prog, rec, Ereq, w, ref, bias, vmin):
        L, P, s = self.layer, self.plant, prog.scol
        slack = short = 0.0
        groups = []
        if L.plain_slack: groups = [s]
        else:
            if rec[0]: groups.append(s[:1])
            fut = s[1:][rec[1:]]
            if len(fut): groups.append(fut)
            bad = s[~rec]
            if len(bad) and not L.skip_bad: groups.append(bad)
        if Ereq is not None: prog.set_reserve(Ereq)
        r = prog.lp(s, bias, vmin)
        if r is None: return None, 0.0, 0.0, "lp-infeasible"
        need = r[0] > 1e-8
        order = [("s", g) for g in groups] if need else []
        if not need: prog.ub[s] = 1e-8
        res = [("r", prog.rcol)] if Ereq is not None else []
        if L.reserve_first and order and (~rec).any() and not L.plain_slack: seq = order[:-1] + res + order[-1:]
        else: seq = order + res
        for kind, cols in seq:
            r = prog.lp(cols, bias, vmin)
            if r is None: return None, slack, short, "lp-infeasible"
            if kind == "s": slack += r[0]; prog.cap(cols, r[0] + 1e-7)
            else: short = r[0]; prog.cap(cols, r[0] + 1e-5)
        x, st = prog.qp(w, ref, bias, vmin)
        if x is None: x = r[1]
        return x, slack, short, st
