"""Ablations and threshold-sensitivity for the PRI controller, on the same
collapse regime as the main experiment (src/train.py::Config defaults).

Ablations (vs the full PRI controller):
  signal_erank   : trigger on effective rank alone
  signal_active  : trigger on active fraction alone
  level_only     : disable the predictive slope term (delta -> inf)
  slope_only     : disable the level term (kappa -> 0)
  random_reset   : reset random units instead of lowest-utility

Sensitivity: sweep kappa, delta, rho one axis at a time around the default.

Writes results/ablations.json.
"""
from __future__ import annotations

import json
import os
import sys
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train import Config, run_experiment  # noqa: E402

FULL = dict(steps=120_000, control_every=200, log_every=400)
SEEDS = [0, 1]


def final_mse(r):
    return mean(r["log"]["task_mse"][-10:])


def run(pri_kwargs, seeds=SEEDS):
    rs = [run_experiment(Config(intervention="pri", seed=s, pri_kwargs=pri_kwargs, **FULL))
          for s in seeds]
    fin = [final_mse(r) for r in rs]
    return {
        "final_task_mse_mean": round(mean(fin), 4),
        "final_task_mse_std": round(pstdev(fin) if len(fin) > 1 else 0.0, 4),
        "total_resets_mean": round(mean(r["log"]["cum_resets"][-1] for r in rs), 1),
        "triggers_mean": round(mean(r.get("triggers", 0) for r in rs), 1),
    }


def main():
    out = {}
    ablations = {
        "full":          {},
        "signal_erank":  {"signal": "erank"},
        "signal_active": {"signal": "active"},
        "level_only":    {"delta": 1e9},
        "slope_only":    {"kappa": 0.0},
        "random_reset":  {"targeted": False},
    }
    out["ablations"] = {}
    for name, kw in ablations.items():
        print(f"[ablation] {name} {kw}", flush=True)
        out["ablations"][name] = run(kw)
        print("   ->", out["ablations"][name], flush=True)

    out["sensitivity"] = {"kappa": {}, "delta": {}, "rho": {}}
    for k in (0.6, 0.7, 0.8):
        print(f"[sens] kappa={k}", flush=True)
        out["sensitivity"]["kappa"][str(k)] = run({"kappa": k}, seeds=[0])
    for d in (0.005, 0.01, 0.02):
        print(f"[sens] delta={d}", flush=True)
        out["sensitivity"]["delta"][str(d)] = run({"delta": d}, seeds=[0])
    for rho in (0.02, 0.05, 0.1):
        print(f"[sens] rho={rho}", flush=True)
        out["sensitivity"]["rho"][str(rho)] = run({"rho": rho}, seeds=[0])

    outdir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(os.path.abspath(outdir), "ablations.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== ABLATIONS ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
