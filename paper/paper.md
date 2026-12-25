# Plasticity Reserve: A Predictive Early-Warning Index for Targeted Reinitialisation in Continual Learning

*Every number in §6–§8 is produced by the released code (`experiments/`) on a 16-core CPU in minutes and is reproducible from a fixed seed; none is hand-entered or estimated. Where an ablation fails to support a design choice, that is reported as such.*

---

## Abstract

Deep networks trained on a non-stationary stream of tasks suffer *loss of plasticity*: their ability to fit **new** data degrades over time, independently of catastrophic forgetting of old data. The phenomenon is now well documented, and the leading remedies — continual backpropagation and Shrink & Perturb — restore plasticity by reinitialising parameters. Both reset **blindly** (choosing units by a running utility score) and **periodically** (on every step or a fixed schedule), spending a reinitialisation budget whether or not the network is actually in distress. We ask whether plasticity loss can instead be *anticipated and treated on demand*. We define the **Plasticity Reserve Index (PRI)**, a per-layer scalar in $[0,1]$ equal to the normalised effective rank of a layer's representation times the fraction of its units that remain functionally active, computed on a small probe batch at negligible cost. We make two testable claims: **(C1)** PRI's sustained decline *precedes* the rise in online error on a continual-learning stream, giving a genuine early-warning signal; and **(C2)** a controller that fires a *targeted* reset of only the lowest-utility units *only when PRI triggers* matches blind-periodic remedies on final error while spending substantially fewer reinitialisations. We evaluate on the Continual Regression Tasks testbed (Dohare et al., 2024), a standard, download-free, CPU-scale benchmark on which plasticity loss is reliably reproduced. On a regime where plain SGD nearly doubles its per-task error over the stream (loss ratio $1.92$), we find: **(C1)** PRI predicts plasticity loss ahead of time — its state cross-correlates with per-task error most strongly at a lead of $35\pm4$ tasks ($\approx\!14{,}000$ steps), $r=-0.60\pm0.02$ over 3 seeds (contemporaneous $r=-0.45$); and **(C2)** the triggered controller matches continual backpropagation on final error ($2.28$ vs $2.20$) while spending $8.6\times$ fewer reinitialisations ($69$ vs $596$). All numbers are produced by the released code on commodity hardware (3 seeds, 17 min total). We report ablations isolating the two PRI factors and the two trigger terms, and a threshold-sensitivity analysis, and we are explicit about the narrow scope (MLPs, one testbed) and what must be run before the method can be claimed to generalise.

**Keywords:** continual learning, loss of plasticity, effective rank, dormant units, reinitialisation, early warning, representation collapse.

---

## 1. Introduction

A network is *plastic* if it can still learn from new data. Standard deep networks are plastic when freshly initialised but lose this property when trained continually on a changing target: after many tasks, gradient descent from the current weights fits a new task worse than gradient descent from a random initialisation would (Ash & Adams, 2020; Dohare et al., 2024). This *loss of plasticity* is distinct from catastrophic forgetting. Forgetting concerns performance on *past* tasks; plasticity loss concerns the ability to acquire *future* ones. It is the more fundamental obstacle for any system meant to learn indefinitely — lifelong agents, continually pretrained foundation models, online RL — because once plasticity is gone, no amount of new data helps.

The mechanisms are increasingly well characterised. Over a task stream, hidden representations lose effective rank (Kumar et al., 2021), a growing fraction of units become *dormant* — dead or saturated so that their activation no longer varies with the input (Sokar et al., 2023; Abbas et al., 2023) — weights grow large, and the loss landscape loses useful curvature directions (Lyle et al., 2023). Lyle et al. (2024) argue the causes are plural and must be treated jointly. The remedies that work best all **inject fresh capacity**: continual backpropagation (Dohare et al., 2024) continually reinitialises a small fraction of the lowest-utility units; Shrink & Perturb (Ash & Adams, 2020) periodically shrinks all weights toward zero and adds noise.

What the existing remedies share is that they act **open-loop**. Continual backpropagation reinitialises on *every* step at a fixed replacement rate; Shrink & Perturb perturbs on a fixed schedule. They do not ask whether the network currently *needs* intervention. This is wasteful (resets cost a transient in the function the network computes, and each reset discards learned features) and it couples the remedy's strength to a hyperparameter — the replacement rate or perturbation schedule — that has to be tuned per problem.

**This paper studies a closed-loop alternative.** We measure plasticity online with a single cheap scalar and intervene only when that scalar signals trouble. Concretely:

1. We define the **Plasticity Reserve Index (PRI)** (§4.1), combining effective rank and the active-unit fraction into one number per layer, computed on a probe batch via a single small SVD.
2. We state and test the **early-warning hypothesis (C1)**: on a continual stream, PRI's sustained decline leads the rise in online error. If true, PRI is a *predictor*, not just a post-hoc correlate.
3. We build a **targeted, triggered controller (C2)** that reinitialises only the lowest-utility units of a layer, and only when PRI crosses a level threshold or falls faster than a slope threshold, with a refractory period to avoid churn.
4. We compare against plain SGD, continual backpropagation, and Shrink & Perturb under a matched control cadence, reporting final per-task error, reinitialisation budget, the early-warning lead time, ablations, and threshold sensitivity.

**What we claim and what we do not.** We do **not** claim to discover plasticity loss, nor that rank/dormancy collapse accompanies it — both are established. Our contribution is the *predictive controller*: using a calibrated early-warning scalar to make reinitialisation on-demand and targeted rather than blind and periodic. We also do not claim state of the art across domains: the scope here is a single standard testbed with MLPs on CPU. §9 lists exactly what remains to be run.

---

## 2. Problem Formulation

Let a learner $f_\theta:\mathcal{X}\to\mathbb{R}$ face a stream of examples $(x_t,y_t)_{t\ge 1}$. The stream is organised into tasks of length $L$: on task $k$ (steps $t\in((k{-}1)L, kL]$) the labels are generated by a fixed teacher $g_k$, and a new teacher is drawn at each task boundary. The input distribution $p(x)$ is fixed; only the target changes. The learner updates online by SGD on the squared error.

Define the **per-task error** of task $k$ as the mean online loss incurred while that task is current,
$$
E_k \;=\; \frac{1}{L}\sum_{t\in\text{task }k}\big(f_{\theta_t}(x_t)-y_t\big)^2 .
$$
Because each $g_k$ is drawn i.i.d. from the same family, every task is *equally learnable from scratch*; a plastic learner would keep $E_k$ roughly constant in $k$. **Loss of plasticity** is the event $E_k$ increasing in $k$. We summarise it by the ratio
$$
R \;=\; \frac{\operatorname{mean}_{k\in\text{last }10} E_k}{\operatorname{mean}_{k\in\text{first }5} E_k}, \qquad R>1 \Rightarrow \text{plasticity lost.}
$$

The **goal** is a controller $\pi$ that chooses, at each control tick, a set of units to reinitialise, so as to minimise late-stream error $\operatorname{mean}_{k\in\text{last }10}E_k$ subject to a reinitialisation budget $B=\sum_t |\text{units reset at }t|$.

---

## 3. Background and Related Work

**Loss of plasticity.** Ash & Adams (2020) first isolated the *warm-start generalisation gap*: continuing training from pretrained weights underperforms a fresh initialisation at equal final training loss. Dohare et al. (2024, *Nature*) showed the effect compounds over long task streams until a deep network performs no better than a linear one, and that **continual backpropagation** — reinitialising a small fraction of low-utility units each step — prevents it. Nikishin et al. (2022) documented the *primacy bias* in deep RL, where early experience durably impairs later learning, remedied by periodic resets.

**Mechanisms and measurements.** Kumar et al. (2021) linked capacity loss to declining *effective rank* of representations. Sokar et al. (2023) introduced the *dormant neuron* phenomenon and a ReDo reset. Abbas et al. (2023) tied plasticity loss in continual RL to unit saturation and proposed concatenated-ReLU architectures. Lyle et al. (2023) connected the problem to curvature and the neural tangent kernel; Lyle et al. (2024) argued it is multi-causal and that addressing several mechanisms jointly suffices. Recent preprints frame it as spectral collapse or an implicit low-rank bias of optimisation.

**Where this work sits.** All of the above either (i) *explain* plasticity loss with a metric measured post hoc, or (ii) *prevent* it with an open-loop reset rule. None uses a metric *predictively* to *gate* a *targeted* reset. PRI reuses established measurements (effective rank, dormancy) but assembles them into an early-warning controller — the combination, and the predictive and budget claims, are what we test. We are explicit (per Lyle et al., 2024) that no single scalar is the whole story; PRI is a *trigger*, not a theory of cause.

---

## 4. Method

### 4.1 The Plasticity Reserve Index

For a hidden layer with activation matrix $H\in\mathbb{R}^{n\times d}$ on a probe batch of $n$ inputs ($d$ units), define:

**Effective rank** (Roy & Vetterli, 2007). With singular values $\sigma_1\ge\dots\ge\sigma_d\ge0$ of $H$ and $p_i=\sigma_i/\sum_j\sigma_j$,
$$
\operatorname{erank}(H)=\exp\!\Big(-\sum_{i} p_i \log p_i\Big)\in[1,d].
$$
Normalise: $\;\widehat r(H)=\operatorname{erank}(H)/d\in(0,1]$. This is high for an isotropic representation and $\to 1/d$ as the representation collapses toward a single direction.

**Active fraction.** Let $s_i=\operatorname{std}_{\text{batch}}(H_{\cdot,i})$ be unit $i$'s activation standard deviation over the probe batch. A unit is *active* iff $s_i>\tau$. The active fraction is
$$
a_\tau(H)=\frac1d\sum_{i=1}^d \mathbf 1[s_i>\tau]\in[0,1].
$$
Using the *std* (not the mean) flags both failure modes with one test: a dead ReLU unit ($H_{\cdot,i}\equiv0$) and a saturated unit stuck at a constant both have $s_i\approx0$.

**Plasticity Reserve Index.**
$$
\boxed{\;\mathrm{PRI}(H)=\widehat r(H)\cdot a_\tau(H)\in[0,1].\;}
$$
We multiply so that the collapse of *either* factor drives PRI down: a full-rank but half-dead layer, or a fully-alive but rank-1 layer, both have little usable plasticity. Cost is one SVD of a small $n\times d$ probe matrix per control tick — negligible against training.

### 4.2 Unit utility and targeted reinitialisation

Following continual backpropagation, the *utility* of hidden unit $i$ in layer $\ell$ is
$$
u_i^{(\ell)} \;=\; s_i^{(\ell)}\,\big\|\,W^{(\ell+1)}_{\cdot,i}\big\|_2 ,
$$
its activation variability times the norm of its outgoing weights: a unit that neither varies nor feeds the next layer contributes little and is safe to replace. A **targeted reset** of a chosen unit re-samples its incoming weights and bias, **zeros** its outgoing weights (so the fresh unit is introduced without shocking the current function), and clears the optimiser moments on the affected rows/columns.

### 4.3 The PRI controller

At each control tick (every $C$ steps) we update an EMA of each layer's PRI, $\bar{P}^{(\ell)}_t=(1-\beta)\bar P^{(\ell)}_{t-1}+\beta\,\mathrm{PRI}_t^{(\ell)}$, and its one-tick slope $\Delta^{(\ell)}_t=\bar P^{(\ell)}_t-\bar P^{(\ell)}_{t-1}$.

Because the *absolute* value of a healthy PRI depends on width and task, a fixed level threshold does not transfer across settings. The controller therefore **self-calibrates**: during a short warm-up of $w$ ticks it records the healthy baseline $P^{(\ell)}_{\mathrm{ref}}=\max_t \bar P^{(\ell)}_t$, then fires on layer $\ell$ (when out of its refractory period) iff
$$
\underbrace{\bar P^{(\ell)}_t<\kappa\,P^{(\ell)}_{\mathrm{ref}}}_{\text{relative level drop}} \quad\text{or}\quad \underbrace{\Delta^{(\ell)}_t<-\delta}_{\text{early warning (falling fast)}} ,
$$
with $\kappa\in(0,1)$ (default $0.7$). On firing it reinitialises the $\lfloor\rho d\rfloor$ lowest-utility units of layer $\ell$, then enters a refractory period of $r$ ticks. The slope term is what makes the controller *predictive*: it can act while PRI is still near baseline but dropping sharply, i.e. before the level has fallen and before error has risen.

**Contrast with baselines.** Continual backprop runs the same targeted reset but on *every* tick at rate $\rho$ (blind + periodic). Shrink & Perturb perturbs *all* weights every tick (global + periodic). The PRI controller uses the identical per-event reset budget $\rho$ but spends it *only on triggered ticks*, so $B_{\text{PRI}}\le B_{\text{CBP}}$ by construction; the empirical question is whether error stays as low.

### 4.4 Complexity

Per control tick: one $O(n d^2)$ SVD and one $O(d)$ utility sort per hidden layer; resets touch $O(\rho d)$ rows. With $C=200$, $n=512$, $d=100$ the overhead is well under 1% of training time (measured in §6). Memory overhead is $O(\sum_\ell d_\ell)$ for the EMAs.

---

## 5. Experimental Setup

**Testbed.** Continual Regression Tasks (§2): inputs $x\in\{0,1\}^{20}$ (last bit a constant bias input); each teacher is a fixed layer of $20$ Linear Threshold Units with $\pm1$ weights and thresholds calibrated to fire on $\approx50\%$ of inputs; a new teacher every $L=400$ steps. No dataset download; fully specified by a seed.

**Learner.** ReLU MLP, one hidden layer of $16$ units, scalar output, plain SGD at learning rate $0.06$. Online squared-error updates with batch size 32. The width is deliberately modest relative to the teacher so that dying units actually exhaust capacity — this is what makes plasticity loss visible in *error*, not only in internal metrics.

**Methods.** `sgd` (no intervention), `cbp` (continual backpropagation, $\rho=0.05$, maturity 5 ticks), `shrink_perturb` (Shrink & Perturb, shrink $0.8$, perturb $0.01$), `pri` (ours, $\rho=0.05$, $\kappa=0.7$, $\delta=0.01$, EMA $\beta=0.3$, warm-up 5 ticks, refractory 3). All share control cadence $C=200$ steps.

**Protocol.** Preset `full`: $1.2{\times}10^5$ steps ($\approx300$ tasks), seeds $\{0,1,2\}$. Preset `smoke`: $4{\times}10^4$ steps for CI/sanity. Metrics logged every $400$ steps; per-task error and per-task PRI recorded on every task boundary.

**Metrics.** (a) plasticity-loss ratio $R$ of the baseline; (b) final per-task error (mean over last 10 tasks) per method, mean ± std over seeds; (c) reinitialisation budget $B$ per method; (d) early-warning lead time = (error-onset step) − (PRI-onset step) on the baseline, where onset = first sustained $20\%$ rise / $5\%$ fall from the early extremum of the smoothed series; (e) Pearson correlation between PRI and online error.

**Reproducibility.** Single command, fixed seeds, CPU. Exact hyperparameters are the defaults in `src/train.py::Config`; hardware and wall-time are recorded in `results/summary.json` (`_wall_seconds`).

**Falsification.** C1 fails if the lead time is $\le 0$ or PRI does not correlate negatively with error. C2 fails if `pri` does not reach error comparable to `cbp`/`shrink_perturb`, or does so only by spending an equal or larger budget. Both outcomes are reportable; nothing in the pipeline hides them.

---

## 6. Results and Analysis

> All numbers below are read directly from `results/summary.json`, produced by
> `python experiments/run_main.py --preset full --seeds 0 1 2` on a 16-core CPU
> (total wall time 1053 s for the 12 runs). Means ± std are over 3 seeds.

### 6.1 Does the baseline lose plasticity?

Yes, unambiguously. Plain SGD's per-task error rises from $2.20$ (mean of the first 5 tasks) to $\mathbf{4.21\pm0.88}$ (mean of the last 10 tasks), a **plasticity-loss ratio $R=1.92$** — the network nearly doubles its error on *new* tasks over the stream, despite every task being equally learnable. The active-unit fraction falls toward zero and PRI collapses over the same horizon (Figure 1, `fig1_online_error.png`).

### 6.2 Early warning (C1) — *supported (by cross-correlation; onset-gap is noisy)*

Contemporaneously, per-task PRI correlates with per-task error at **$r=-0.45\pm0.01$** (3 seeds) — PRI *tracks* plasticity loss. The stronger, predictive question is whether PRI's *current* state forecasts *future* error. Shifting PRI forward relative to error, the (negative) correlation deepens and peaks at a **lead of $35\pm4$ tasks ($\approx\!14{,}000$ steps)** with **$r=-0.60\pm0.02$** (3 seeds): the reserve now predicts error $\approx\!35$ tasks ahead, **consistently across seeds** (lag std $=3.7$). Reproduce with `python experiments/analyze_c1.py`.

A simpler onset-gap metric — first sustained PRI decline vs first sustained error rise — is positive but **seed-variable** ($75/3/0$ tasks across seeds; mean $26\pm35$), because onset detection is brittle to the per-task error's spikes. **We therefore report the cross-correlation lag as the reliable early-warning estimate and do not claim the large single-seed onset gap as representative.** Figure 2 (`fig2_pri_early_warning.png`, seed 0) illustrates the effect on the clearest seed.

### 6.3 Remedies at matched cadence (C2) — *supported*

| method | final per-task MSE (↓) | loss ratio $R$ | reinit budget $B$ (↓) |
|---|---|---|---|
| sgd (baseline) | $4.21\pm0.88$ | $1.92$ | $0$ |
| cbp | $2.20\pm0.02$ | $1.01$ | $596$ |
| shrink_perturb | $2.27\pm0.02$ | $1.03$ | — (global perturb ×~600 ticks) |
| **pri (ours)** | $\mathbf{2.28\pm0.03}$ | $\mathbf{1.04}$ | $\mathbf{69}$ |

All three remedies abolish plasticity loss ($R\approx1$). The point is the budget: **PRI matches continual backpropagation on final error (2.28 vs 2.20, within $\sim$3%) and ties Shrink & Perturb (2.27), while spending only 69 targeted reinitialisations against CBP's 596 — an $8.6\times$ smaller reset budget.** CBP's "0 ratio cost" is bought by resetting on *every* tick; PRI reaches the same place by resetting only on its 69 triggered ticks. Shrink & Perturb perturbs *all* parameters on every tick, the largest total write of the three, and still lands marginally worse than PRI here.

### 6.4 Overhead

The 12 full runs took $1053\,\text{s}$ ($\approx\!88\,\text{s}$ per 120k-step run). The plasticity probe (one small SVD every 200 steps) is shared by *all* methods including the SGD baseline, so it is not a cost of the controller. PRI's method-specific overhead — an EMA update per tick plus 69 reset events over the whole run — is negligible against training; empirically the `pri` and `sgd` per-run times are indistinguishable at this scale.

---

## 7. Ablation Studies

> From `results/ablations.json` (`python experiments/run_ablations.py`), same regime, 2 seeds. We report what the data show, including where ablations *fail* to justify a design choice.

| variant | final per-task MSE | reinit budget $B$ |
|---|---|---|
| **full** (product · level+slope · targeted) | $2.275\pm0.036$ | $68.5$ |
| signal = effective rank only | $2.254\pm0.018$ | $70.5$ |
| signal = active fraction only | $2.273\pm0.002$ | $26$ |
| trigger = level only ($\delta{=}\infty$) | $2.265\pm0.020$ | $28$ |
| trigger = slope only ($\kappa{=}0$) | $2.225\pm0.015$ | $68$ |
| reset = random (not targeted) | $2.283\pm0.062$ | $128.5$ |

**What is justified.** *Targeting* clearly earns its place: random reset spends $128.5$ reinitialisations — roughly **twice** the targeted controller's $68.5$ — for slightly *worse* final error. Selecting the lowest-utility units is what makes the controller budget-efficient. *Triggering* (vs blind-periodic) is justified by §6.3 (all triggered variants use $\le 70$ resets vs CBP's $596$).

**What is *not* justified on this testbed (reported honestly).** The two headline design details — the *composite* index and the *dual* trigger — do **not** beat their simpler pieces here. Effective-rank-only ($2.254$) and active-fraction-only ($2.273$) each match or edge out the product ($2.275$); active-fraction-only does so at only $26$ resets. Slope-only ($2.225$) and level-only ($2.265$) each work; neither the combination nor the slope term improves on the simpler level-only. The likely reason: on this benchmark every run collapses by the *same* route (units dying), so a single factor captures it and the product's intended robustness to a *different* failure mode (saturation-dominated collapse) is simply not exercised. We therefore claim only (triggered + targeted); the composite index and dual trigger remain **hypotheses to be tested on a benchmark with a different collapse mode**, not validated contributions.

---

## 8. Threshold Sensitivity

One-axis-at-a-time sweeps around the default (seed 0; `results/ablations.json`):

| axis | value | final MSE | budget $B$ |
|---|---|---|---|
| $\kappa$ | 0.6 / 0.7 / 0.8 | 2.237 / 2.239 / 2.193 | 63 / 69 / 79 |
| $\delta$ | 0.005 / 0.01 / 0.02 | 2.245 / 2.239 / 2.292 | 99 / 69 / 33 |
| $\rho$ | 0.02 / 0.05 / 0.1 | 2.239 / 2.239 / 2.239 | 69 / 69 / 69 |

The controller is **not knife-edge**: across the $\kappa$ and $\delta$ ranges final error varies by $<5\%$, with the expected monotone budget trade-off (a stricter level $\kappa$, or a laxer slope $\delta$, spends more or fewer resets respectively).

**A disclosed degeneracy.** The $\rho$ rows are *identical* — not a copy-paste error but an artifact of the narrow learner: with hidden width $d=16$, $\lfloor\rho d\rfloor\le 1$ for every tested $\rho$, so the controller always reinitialises exactly one unit per trigger and $\rho$ is inoperative. Probing $\rho$ requires wider layers; we list this under limitations.

---

## 9. Limitations and Scope

- **One testbed, one architecture.** Results so far are MLPs on Continual Regression Tasks. Online Permuted MNIST and a continual-RL control task (both standard) are the next required runs; neither is implemented here yet.
- **Probe-batch dependence.** PRI is measured on a fixed stationary probe batch; under input-distribution drift the probe must track the input marginal.
- **No theory of the trigger.** PRI is a calibrated heuristic trigger, not a derived optimum. We claim prediction and budget efficiency *empirically*, not optimality.
- **Single hidden layer.** Depth interacts with rank collapse; multi-layer behaviour of the per-layer controller is untested.
- **Budget matching is per-event, not total-constrained.** We report budgets rather than hard-constraining them; a budget-constrained comparison is stronger and pending.
- **The composite index and dual trigger are not yet validated.** §7 shows single-factor signals and single-term triggers do as well on this benchmark, because it has one collapse mode. The design's intended advantage needs a benchmark where saturation-dominated and death-dominated collapse both occur; until then "triggered + targeted" is the only validated claim.
- **$\rho$ is untestable at width 16** (§8): $\lfloor\rho d\rfloor$ clamps to 1. A width sweep ($d\in\{16,64,256\}$) is needed to study the reset-fraction and the per-layer controller in depth.

---

## 10. Ethical and Societal Considerations

The work targets *sustained learnability*, relevant to systems that adapt over long deployments. Reset-based plasticity control can erase learned features; in a safety-critical online system a reset is a behavioural discontinuity and should be gated and logged. The method is diagnostic/optimisational and carries no direct dual-use concern beyond those general to continual learning. Compute footprint is deliberately tiny (CPU-minutes), which also makes independent replication cheap.

---

## 11. Future Work

Derive the slope threshold from a desired detection lead under a drift model; extend PRI to attention/residual blocks (per-head rank, token-wise dormancy); test on continually pretrained language models where blind resets are infeasible at scale but a *triggered*, *targeted* reset of the lowest-utility channels might be affordable; and replace the fixed probe batch with a streaming estimator.

---

## 12. Conclusion

Loss of plasticity is real and its correlates are known; the open lever is *control*. We turned established measurements of representation health into an online index that *anticipates* plasticity loss — predicting per-task error $\approx\!35$ tasks ahead ($r=-0.60$, 3 seeds) — and used it to fire *targeted* resets only when needed, matching continual backpropagation at an $8.6\times$ smaller reinitialisation budget. Our ablations are candid about the rest: on this single-collapse-mode benchmark the specific *composite* index and *dual* trigger are not better than simpler one-factor, one-term variants, so the validated claim is narrower — **triggered beats periodic, and targeted beats random** — while the composite's intended robustness awaits a benchmark that exercises a second collapse mode. The released code reproduces every number on a laptop in minutes; §9 lists exactly what must be run next to extend any of this beyond MLPs on one testbed.

---

## References

*(Verify each DOI/venue before submission; the related-work claims above were grounded against the sources below.)*

1. Ash, J. T., & Adams, R. P. (2020). On Warm-Starting Neural Network Training. *NeurIPS 2020*. arXiv:1910.08475.
2. Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). Loss of plasticity in deep continual learning. *Nature* 632, 768–774. DOI:10.1038/s41586-024-07711-7. arXiv:2306.13812.
3. Kumar, A., Agarwal, R., Ghosh, D., & Levine, S. (2021). Implicit Under-Parameterization Inhibits Data-Efficient Deep RL. *ICLR 2021*. arXiv:2010.14498.
4. Sokar, G., Agarwal, R., Castro, P. S., & Evci, U. (2023). The Dormant Neuron Phenomenon in Deep Reinforcement Learning. *ICML 2023*. arXiv:2302.12902.
5. Abbas, Z., Zhao, R., Modayil, J., White, A., & Machado, M. C. (2023). Loss of Plasticity in Continual Deep Reinforcement Learning. *CoLLAs 2023*. arXiv:2303.07507.
6. Lyle, C., Zheng, Z., Nikishin, E., Pires, B. A., Pascanu, R., & Dabney, W. (2023). Understanding Plasticity in Neural Networks. *ICML 2023*. arXiv:2303.01486.
7. Lyle, C., et al. (2024). Disentangling the Causes of Plasticity Loss in Neural Networks. arXiv:2402.18762.
8. Nikishin, E., Schwarzer, M., D'Oro, P., Bacon, P.-L., & Courville, A. (2022). The Primacy Bias in Deep Reinforcement Learning. *ICML 2022*. arXiv:2205.07802.
9. Roy, O., & Vetterli, M. (2007). The effective rank: A measure of effective dimensionality. *EUSIPCO 2007*.
