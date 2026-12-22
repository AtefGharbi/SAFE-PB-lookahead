"""Retrain SAFE-PB (published settings), save the actors, re-evaluate the baseline.
usage: v31_reproduce.py OUT seed [seed ...]   (each seed skips itself if done)"""
import os, sys, json, time
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
import run_v17_experiments as R
STRESS = dict(nominal_base_scale=0.35, nominal_homes_per_bus=1.0, nominal_v_min=0.95,
              base_scale=0.25, homes_per_bus=4.0, v_min=0.95)
ARGS = SimpleNamespace(batch_size=64, replay_capacity=100_000, beta_r=0.2, beta_f=2000.0, cvar_alpha=0.9,
                       risk_warmup=40, train_episodes=400, updates_per_episode=16, save_checkpoints=False,
                       eval_days=10, eval_seed_base=9_000_000)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for s in map(int, sys.argv[2:]):
    done = out / f"eval_seed{s}.json"
    if done.exists(): continue
    t0 = time.time(); topo = R.build_feeder()
    tr, _ = R.train_one(s, "SAFE-PB", ARGS, topo, out, STRESS)
    torch.save({"utility_actor": tr.utility_actor.state_dict(), "household_actor": tr.household_actor.state_dict()},
               out / f"actors_seed{s}.pt")
    rows = R.evaluate_learned(tr, s, "SAFE-PB", ARGS, topo, STRESS, ["nominal", "binding_voltage"])
    tmp = done.with_suffix(".tmp"); tmp.write_text(json.dumps(rows)); os.replace(tmp, done)
    print("seed", s, round(time.time() - t0), "s", flush=True)
