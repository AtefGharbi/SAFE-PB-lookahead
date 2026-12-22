"""Matched experiments. usage: v31_experiments.py ACTORS_DIR OUT CONFIG[,CONFIG..] SEED [SEED..]
Each (config, seed) writes OUT/<config>/seed<k>.json and skips itself if that file exists."""
import os, sys, json, time
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
torch.set_num_threads(1)
from safe_pb.data_loader import build_tier_a_scenario
from safe_pb.environment import EnvConfig
from safe_pb.safety_projection import ac_corrected_project
from safe_pb.feeder_model import build_feeder
from safe_pb.episode_metrics import summarize_episode
from safe_pb.sac_networks import GaussianActor
from safe_pb.horizon_safety import HorizonEnv, LayerConfig, Forecaster
YAML = str(ROOT / "config" / "tier_a_wan2022.yaml")
KAPPA = float(os.environ.get("V31_KAPPA", "8"))
R, F = dict(reserve=True), dict(kappa=KAPPA)
BIND, NOM = (0.25, 4.0), (0.35, 1.0)

class SingleEnv(HorizonEnv):
    """Per-step lexicographic AC-corrected projection, timed."""
    def _project_hook(self, *a, **k):
        t0 = time.perf_counter(); r = ac_corrected_project(*a, **k)
        self.log.append(dict(t=self.t, ms=1e3 * (time.perf_counter() - t0), corr=r["corrections_used"], fallback=False))
        return r

CONFIGS = {"none": None, "single": "single",
           "H3": dict(H=3), "H3R": dict(H=3, **R), "H3F": dict(H=3, **F), "H3RF": dict(H=3, **R, **F)}
for H in (6, 12, 24):
    CONFIGS[f"H{H}"] = dict(H=H); CONFIGS[f"H{H}RF"] = dict(H=H, **R, **F)
for H in (3, 6, 12, 24): CONFIGS[f"H{H}RF_pf"] = dict(H=H, scale=0.0, **R, **F)
for H in (3, 24): CONFIGS[f"H{H}RF_x2"] = dict(H=H, scale=2.0, **R, **F)
CONFIGS["H3RF_resfirst"] = dict(H=3, reserve_first=True, **R, **F)
CONFIGS["H3RF_plain"] = dict(H=3, plain_slack=True, **R, **F)
CONFIGS["H3RF_skipbad"] = dict(H=3, skip_bad=True, **R, **F)
CONFIGS["H3R_skipbad"] = dict(H=3, skip_bad=True, **R); CONFIGS["H24RF_skipbad"] = dict(H=24, skip_bad=True, **R, **F)
CONFIGS["H3RF_resev"] = dict(H=3, reserve_on="ev", **R, **F); CONFIGS["H3RF_resbat"] = dict(H=3, reserve_on="battery", **R, **F)
CONFIGS["nominal_single"] = "single"; CONFIGS["nominal_H3RF"] = dict(H=3, **R, **F)

for h in ("3.0", "3.5"):
    CONFIGS[f"load{h}_single"] = "single"; CONFIGS[f"load{h}_H3RF"] = dict(H=3, **R, **F); CONFIGS[f"load{h}_H24RF"] = dict(H=24, **R, **F)

def load_actors(d, s):
    ck = torch.load(Path(d) / f"actors_seed{s}.pt", weights_only=True)
    u, h = GaussianActor(9, 3, 64), GaussianActor(8, 1, 64)
    u.load_state_dict(ck["utility_actor"]); h.load_state_dict(ck["household_actor"]); return u, h

def run_day(name, conf, actors, topo, day_seed):
    prof = NOM if name.startswith("nominal") else BIND
    if name.startswith("load"): prof = (0.25, float(name[4:7]))
    sc = build_tier_a_scenario(YAML, random_seed=day_seed)
    ec = EnvConfig(base_scale=prof[0], homes_per_bus=prof[1], enable_safety_projection=conf is not None)
    lay, scale = {}, 1.0
    if isinstance(conf, dict):
        lay = dict(conf); scale = lay.pop("scale", 1.0)
    env = (HorizonEnv if isinstance(conf, dict) else SingleEnv)(sc, topo, ec)
    env.attach(LayerConfig(**lay), Forecaster(sc, day_seed, scale), actors)
    P = env.plant; pf, qf = P.fixed(sc.nondispatch_demand_kwh, sc.pv_profiles_kw)
    low = np.hstack([(sc.gen_demand_kwh * P.lof[:, None]).T, P.reach_lower(0, P.E0, 24)])
    unprev = (P.volts(pf, qf, low).min(1) < P.vmin - 1e-6).tolist()
    u, _ = env.reset(); infos, done = [], False
    while not done:
        with torch.no_grad():
            x = actors[0].sample(torch.as_tensor(u).unsqueeze(0), deterministic=True)[0]
            h = env.utility_announce_price(x.squeeze(0).numpy())
            y = actors[1].sample(torch.as_tensor(h), deterministic=True)[0]
        u, _, _, done, i = env.household_step(y.numpy()); infos.append(i)
    m = summarize_episode(infos, sc)
    g = lambda k: [np.asarray(i[k]).tolist() for i in infos]
    m.update(unprev=unprev, day_seed=day_seed, steps=len(infos), log=env.log, soc_bat=g("battery_soc"), soc_ev=g("pev_soc"),
             violated=g("ac_safety_violated"), authority=g("authority_feasible"), vmin_ac=g("min_voltage_ac"),
             auth_vmin=g("authority_best_min_v_ac"), p_non=g("p_non"), prices=g("prices"), disc=g("fairness_discomfort"),
             gen_demand=sc.gen_demand_kwh.tolist(),
             bus={k: int(env.bus_map[k]) for k in env.household_ids})
    return m

if __name__ == "__main__":
    adir, out, cfgs, seeds = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(","), [int(s) for s in sys.argv[4:]]
    topo = build_feeder()
    for c in cfgs:
        (out / c).mkdir(parents=True, exist_ok=True)
        for s in seeds:
            f = out / c / f"seed{s}.json"
            if f.exists(): continue
            t0 = time.time(); A = load_actors(adir, s)
            rows = [run_day(c, CONFIGS[c], A, topo, 9_000_000 + s * 10_000 + d) for d in range(10)]
            for d, r in enumerate(rows): r.update(config=c, seed=s, day=d)
            tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(rows)); os.replace(tmp, f)
            print(c, s, f"{time.time()-t0:.0f}s", "viol", np.mean([r["voltage_violation_minutes"] for r in rows]),
                  "ctrl", np.mean([r["controllable_violation_minutes"] for r in rows]),
                  "jain", round(np.mean([r["jain_discomfort"] for r in rows]), 4), flush=True)
