# Plasticity-Reserve: an early-warning index and targeted reinitialisation controller for sustained plasticity

Deep networks trained on a stream of tasks progressively **lose plasticity** — they
get worse at fitting *new* data, not just old data. Existing remedies (continual
backpropagation, Shrink & Perturb) reset units **blindly and on a fixed schedule**.
This repo asks a narrower, testable question:

> Can a cheap scalar measured *during* training **predict** imminent plasticity loss
> *before* error rises, and can that signal drive a **targeted, triggered** reset that
> matches blind-periodic remedies at a fraction of the reinitialisation budget?

The scalar is the **Plasticity Reserve Index (PRI)** — per layer, the normalised
effective rank of the hidden representation times the fraction of units still active.
The controller fires a targeted reset only when PRI drops or falls too fast.

**This is a research scaffold, not a finished result.** The code produces *real*
numbers on a laptop CPU in minutes. The accompanying paper
([`paper/paper.md`](paper/paper.md)) reports exactly what this code produces and
labels every claim's status honestly. Run it yourself and the tables fill from your
machine, not from anything hand-written.

## What's here

```
src/
  data.py          Continual Regression Tasks stream (no downloads)
  models.py        ProbeMLP: ReLU MLP with activation probes + per-unit reset
  metrics.py       effective rank, active fraction, PRI
  interventions.py sgd / continual-backprop / shrink&perturb / PRI controller
  train.py         online training loop with plasticity logging
experiments/
  run_main.py      runs all methods x seeds, writes results.json + figures
  run_ablations.py ablations (signal, trigger terms, targeted vs random) + sensitivity
  analyze_c1.py    early-warning cross-correlation analysis from results.json
paper/
  paper.md         the manuscript
results/           created on first run (gitignored)
```

## Results from the committed regime (3 seeds, ~17 min CPU)

| method | final per-task MSE | loss ratio | reinit budget |
|---|---|---|---|
| SGD baseline | 4.21 ± 0.88 | **1.92** (plasticity lost) | 0 |
| continual backprop | 2.20 ± 0.02 | 1.01 | 596 |
| shrink & perturb | 2.27 ± 0.02 | 1.03 | — |
| **PRI (ours)** | 2.28 ± 0.03 | 1.04 | **69** |

- **C1 (early warning):** PRI predicts per-task error ~**35 ± 4 tasks ahead** (cross-correlation r = −0.60 ± 0.02; contemporaneous r = −0.45). The naive onset-gap is seed-variable (75/3/0) and is *not* claimed.
- **C2 (budget):** PRI matches continual backprop at **8.6× fewer resets** (69 vs 596).
- **Ablations are candid:** "triggered + targeted" is validated; the composite index and dual trigger are *not* shown to beat simpler variants on this single-collapse-mode testbed. See `paper/paper.md` §7.

## Quick start

```bash
pip install -r requirements.txt

# fast sanity run (~1-3 min on CPU): one seed, all four methods
python experiments/run_main.py --preset smoke --seeds 0

# paper-scale: more steps, multiple seeds for error bars
python experiments/run_main.py --preset full --seeds 0 1 2 3 4
```

Outputs land in `results/`:
- `summary.json` — headline metrics (plasticity-loss ratio, final per-task error,
  reset budget, PRI lead-time and correlation)
- `results.json` — full per-step logs for every run
- `fig1_online_error.png`, `fig2_pri_early_warning.png`

## How to read the headline metrics

- **`plasticity_loss_ratio`** (baseline `sgd`): mean error on the *last 10* tasks
  divided by the *first 5*. `> 1` means plasticity was lost. If this is `~1`, the
  regime is too easy — raise `lr` or `steps`, or lengthen the task stream.
- **`final_task_mse_mean`** per method: lower is better. The claim to test is whether
  `pri` matches `cbp` / `shrink_perturb`.
- **`total_resets_mean`**: the reinitialisation budget each method spent. The PRI
  claim is competitive error at **fewer** resets.
- **`_lead_time_sgd_seed0.lead_steps`**: how many steps PRI's sustained decline
  preceded the error rise. Positive = genuine early warning.

## Honesty notes

- The novelty is the **predictive controller** (PRI as an early-warning trigger +
  targeted reset), *not* the discovery that plasticity is lost or that rank/dead-unit
  collapse accompanies it — both are established (Dohare et al. 2024; Lyle et al. 2023;
  Sokar et al. 2023). The paper says so.
- No result in the paper is hand-entered. If an experiment hasn't been run at a given
  scale, the paper marks that cell as pending rather than guessing.
- Scope is deliberately small (one testbed, MLPs, CPU). Section 9 of the paper lists
  what must be run before any of this generalises.
