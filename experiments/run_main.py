"""Main experiment runner.

Runs every method across seeds on the Slowly-Changing Regression stream,
aggregates results, computes the headline numbers (final online error,
total reinitialisation budget, PRI early-warning lead-time), writes a JSON
results file, and renders figures.

Usage
-----
    python experiments/run_main.py --preset smoke   # ~1-2 min, CPU
    python experiments/run_main.py --preset full    # paper-scale
    python experiments/run_main.py --preset full --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from statistics import mean, pstdev

# allow `python experiments/run_main.py` from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import Config, run_experiment  # noqa: E402

METHODS = ["sgd", "cbp", "shrink_perturb", "pri"]

# The default regime (collapse-inducing) lives in src/train.py::Config.
# Presets only set horizon + logging cadence.
PRESETS = {
    "smoke": dict(steps=40_000, control_every=200, log_every=400),   # ~100 tasks
    "full": dict(steps=120_000, control_every=200, log_every=400),   # ~300 tasks
}


def _onset(series, ref, rising: bool, frac: float):
    """First index after the extremum where `series` has moved by `frac`.

    rising=True  : error-style, extremum is the min, onset = first >(1+frac)*min
    rising=False : PRI-style, extremum is the max, onset = first <(1-frac)*max
    Returns the index, or None.
    """
    if not series:
        return None
    if rising:
        i0 = min(range(len(series)), key=lambda i: series[i])
        thr = series[i0] * (1 + frac)
        for i in range(i0, len(series)):
            if series[i] > thr:
                return i
    else:
        i0 = max(range(len(series)), key=lambda i: series[i])
        thr = series[i0] * (1 - frac)
        for i in range(i0, len(series)):
            if series[i] < thr:
                return i
    return None


def _smooth(x, w: int = 5):
    if len(x) < w:
        return list(x)
    out = []
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out.append(mean(x[lo:i + 1]))
    return out


def _pearson(a, b):
    n = min(len(a), len(b))
    if n < 3:
        return float("nan")
    a, b = a[:n], b[:n]
    ma, mb = mean(a), mean(b)
    num = sum((ai - ma) * (bi - mb) for ai, bi in zip(a, b))
    da = sum((ai - ma) ** 2 for ai in a) ** 0.5
    db = sum((bi - mb) ** 2 for bi in b) ** 0.5
    return num / (da * db) if da > 0 and db > 0 else float("nan")


def lead_time(log) -> dict:
    """How far PRI's sustained decline precedes the error rise, measured on
    the per-TASK envelopes (task_mse, task_pri) -- NOT the raw windowed online
    error, whose per-task sawtooth correlates with nothing.

    We smooth each per-task series, find the first sustained departure from its
    early extremum, and report the gap in *tasks*. Also reports Pearson
    corr(task PRI, task error) across the run (should be strongly negative if
    PRI tracks plasticity loss).
    """
    err = _smooth(log["task_mse"])
    pri = _smooth(log["task_pri"])
    e_i = _onset(err, None, rising=True, frac=0.2)
    p_i = _onset(pri, None, rising=False, frac=0.1)
    out = {
        "error_onset_task": e_i,
        "pri_onset_task": p_i,
        "lead_tasks": (e_i - p_i) if (e_i is not None and p_i is not None) else None,
        "pearson_pri_vs_error": round(_pearson(log["task_pri"], log["task_mse"]), 3),
    }
    return out


def final_mean(series, k: int = 10) -> float:
    return mean(series[-k:]) if series else float("nan")


def aggregate(runs):
    """runs: list of per-seed result dicts for one method. Scored on the
    per-TASK error envelope, which is what reveals plasticity loss."""
    fin = [final_mean(r["log"]["task_mse"], 10) for r in runs]       # last 10 tasks
    early = [mean(r["log"]["task_mse"][:5]) for r in runs]            # first 5 tasks
    res = [r["log"]["cum_resets"][-1] for r in runs]
    trig = [r.get("triggers") for r in runs if r.get("triggers") is not None]
    out = {
        "final_task_mse_mean": round(mean(fin), 4),
        "final_task_mse_std": round(pstdev(fin) if len(fin) > 1 else 0.0, 4),
        "early_task_mse_mean": round(mean(early), 4),
        "plasticity_loss_ratio": round(mean(fin) / mean(early), 3),  # >1 => lost plasticity
        "total_resets_mean": mean(res),
    }
    if trig:
        out["triggers_mean"] = mean(trig)
    return out


def plot(all_runs, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f"[plot] skipped ({e})")
        return

    # Fig 1: online error over time, one line per method (seed 0)
    plt.figure(figsize=(7, 4.5))
    for m in METHODS:
        r = all_runs[m][0]
        plt.plot(r["log"]["step"], r["log"]["online_mse"], label=m)
    plt.xlabel("training step")
    plt.ylabel("online MSE (lower = more plasticity retained)")
    plt.title("Plasticity loss and remedies on Continual Regression Tasks")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig1_online_error.png"), dpi=140)
    plt.close()

    # Fig 2: per-task PRI vs per-task error for the SGD baseline (the C1 claim)
    r = all_runs["sgd"][0]
    tid = r["log"]["task_id"]
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(tid, r["log"]["task_mse"], color="tab:red", label="per-task MSE")
    ax1.set_xlabel("task index")
    ax1.set_ylabel("per-task MSE", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(tid, r["log"]["task_pri"], color="tab:blue", label="per-task PRI")
    ax2.set_ylabel("Plasticity Reserve Index", color="tab:blue")
    plt.title("PRI falls before per-task error rises (SGD baseline)")
    fig.tight_layout()
    plt.savefig(os.path.join(outdir, "fig2_pri_early_warning.png"), dpi=140)
    plt.close()
    print(f"[plot] wrote figures to {outdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    outdir = os.path.abspath(args.out)
    os.makedirs(outdir, exist_ok=True)
    preset = PRESETS[args.preset]

    all_runs = {m: [] for m in METHODS}
    t0 = time.time()
    for m in METHODS:
        for s in args.seeds:
            cfg = Config(intervention=m, seed=s, **preset)
            print(f"[run] method={m:14s} seed={s} steps={cfg.steps} ...", flush=True)
            all_runs[m].append(run_experiment(cfg))
    dt = time.time() - t0

    summary = {m: aggregate(all_runs[m]) for m in METHODS}
    summary["_lead_time_sgd_seed0"] = lead_time(all_runs["sgd"][0]["log"])
    summary["_preset"] = args.preset
    summary["_seeds"] = args.seeds
    summary["_wall_seconds"] = round(dt, 1)

    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump({"summary": summary, "runs": all_runs}, f, indent=2)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot(all_runs, outdir)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nwall time: {dt:.1f}s   results -> {outdir}")


if __name__ == "__main__":
    main()
