"""Sampling test of the AC monotonicity assumption (Section 4.1).
usage: v31_monotonicity.py [samples_per_hour=200]
For each hour of the 100 evaluation days, sample device powers between the lowest powers reachable
from midnight and the upper bounds; half of the samples are concentrated near the lowest powers.
Reports (i) samples in which any AC bus voltage exceeds its value at the lowest reachable powers and
(ii) samples that meet the 0.95 p.u. floor in an hour classified as unpreventable."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import v31_replay as R

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = np.random.default_rng(2026); total = above = met = unprev = 0; worst = -np.inf
for s in range(10):
    for d in range(10):
        D = R.Day(9_000_000 + s * 10_000 + d); P = D.P
        up = np.hstack([(D.gen * P.hif[:, None]).T, np.array([P.storage_rate(t) for t in range(24)])])
        v0 = P.volts(D.pf, D.qf, D.low); unprev += int(D.unprev.sum())
        for k in range(n):
            u = rng.uniform(size=D.low.shape)
            if k % 2: u = u ** 8                      # concentrated near the lowest powers
            v = P.volts(D.pf, D.qf, D.low + u * (up - D.low))
            ex = (v - v0).max(1); worst = max(worst, ex.max()); total += 24
            above += int((ex > 1e-9).sum()); met += int(((v.min(1) >= P.vmin - R.TOL) & D.unprev).sum())
print(f"samples {total}; unpreventable hours {unprev}; samples raising a bus voltage {above}; "
      f"samples meeting the floor in an unpreventable hour {met}; largest voltage excess {worst:.2e} p.u.")
