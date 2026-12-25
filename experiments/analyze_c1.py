"""C1 early-warning analysis from a completed run (results/results.json).

Reports, over the SGD-baseline seeds:
  * contemporaneous Pearson corr(per-task PRI, per-task error)
  * the lead (lag, in tasks) at which PRI best predicts future error, via
    cross-correlation argmax, and the correlation at that lag
  * the brittle onset-gap metric, for contrast

Run after `run_main.py`:  python experiments/analyze_c1.py
"""
from __future__ import annotations

import json
import os
import sys
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_main import _pearson, _smooth, lead_time  # noqa: E402


def best_lag(pri, err, lmax: int = 40):
    pri, err = _smooth(pri, 5), _smooth(err, 5)
    n = len(pri)
    best = (0, 0.0)
    for L in range(0, min(lmax, n - 3) + 1):
        c = _pearson(pri[:n - L], err[L:])
        if c < best[1]:
            best = (L, c)
    return best


def main():
    path = os.path.join(os.path.dirname(__file__), "..", "results", "results.json")
    d = json.load(open(os.path.abspath(path)))
    r0, cc_lag, cc_corr, onset = [], [], [], []
    for r in d["runs"]["sgd"]:
        log = r["log"]
        r0.append(_pearson(log["task_pri"], log["task_mse"]))
        L, c = best_lag(log["task_pri"], log["task_mse"])
        cc_lag.append(L); cc_corr.append(c)
        onset.append(lead_time(log)["lead_tasks"])

    def ms(xs):
        xs = [x for x in xs if x is not None]
        return (round(mean(xs), 3), round(pstdev(xs), 3)) if xs else (None, None)

    out = {
        "contemporaneous_corr_mean_std": ms(r0),
        "cross_corr_best_lag_tasks_mean_std": ms(cc_lag),
        "cross_corr_at_best_lag_mean_std": ms(cc_corr),
        "onset_gap_tasks_per_seed": onset,
        "note": "cross-correlation lag is the robust early-warning estimate; "
                "onset-gap is seed-variable and reported only for contrast.",
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(os.path.dirname(os.path.abspath(path)), "c1_analysis.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
