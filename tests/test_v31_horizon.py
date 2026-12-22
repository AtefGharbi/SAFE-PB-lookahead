import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np, pytest
from scipy.optimize import linprog
import v31_replay as RP
from safe_pb.feeder_model import ac_powerflow_check
from safe_pb.horizon_safety import HorizonProgram, backward_reserve, Forecaster

D = RP.Day(8_000_003); P = D.P

def test_fast_ac_matches_newton():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = rng.uniform(-.05, .3, 32)
        r = ac_powerflow_check(RP.TOPO, dict(zip(P.net.buses, p)), dict(zip(P.net.buses, .35 * p)), base_scale=.25)
        assert np.allclose([r["vm_pu"][b] for b in P.net.buses], P.net.ac(p, .35 * p)[0], atol=1e-7)

def test_reachable_lower_bound_is_lp_optimum():
    pr = D.prog()
    for t in (0, 5, 8, 12, 17, 19, 23):
        for i in range(P.ns):
            c = np.zeros(pr.N); b = t * pr.nv + P.ng; c[b + i] = 1; c[b + P.ns + i] = -1
            r = linprog(c, A_eq=pr.Aeq, b_eq=pr.beq, bounds=np.c_[pr.lb, pr.ub], method="highs")
            assert r.fun == pytest.approx(D.low[t, P.ng + i], abs=1e-4)

def test_lower_bound_maximises_every_ac_voltage():
    rng = np.random.default_rng(2); up = D.low.copy(); up[:, :6] = (D.gen * P.hif[:, None]).T
    up[:, 6:] = np.array([P.storage_rate(t) for t in range(24)])
    v0 = P.volts(D.pf, D.qf, D.low)
    for _ in range(200):
        a = D.low + rng.uniform(size=D.low.shape) * (up - D.low)
        assert (P.volts(D.pf, D.qf, a) <= v0 + 1e-9).all()

def test_plan_respects_energy_and_power_limits():
    pr = D.prog(); ref = np.zeros((24, P.n)); ref[:, :6] = (D.gen * .8).T
    bias = D.bias(ref); r = pr.lp(pr.scol, bias, .95); pr.cap(pr.scol, r[0] + 1e-7)
    x, st = pr.qp(np.ones(P.n), ref, bias, .95); a = pr.actions(x); E = P.E0.copy()
    for t in range(24):
        b = t * pr.nv + P.ng; E = E + P.ec * x[b:b + P.ns] - x[b + P.ns:b + 2 * P.ns] / P.ed
        assert (E >= P.Emin - 1e-5).all() and (E <= P.Emax + 1e-5).all()
        assert (np.abs(a[t, 6:]) <= P.storage_rate(t) + 1e-5).all()
    assert (E[:4] >= P.ET - 1e-4).all()

def test_forecast_matched_and_current_hour_metered():
    from safe_pb.data_loader import build_tier_a_scenario
    sc = build_tier_a_scenario(RP.YAML, random_seed=5)
    a, b = Forecaster(sc, 5), Forecaster(sc, 5)
    for x, y in zip(a.get(7), b.get(7)): assert np.array_equal(x, y)
    assert np.array_equal(a.get(7)[0][:, 0], sc.gen_demand_kwh[:, 7])
