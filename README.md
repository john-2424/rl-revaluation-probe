# Vision-Based RL as a Probe of Reward and Transition Revaluation

**Does an agent adapt for the reason we think it does?** Three deep-RL agents (PPO, a deep successor-representation agent and a Dyna-style replay DQN) are tested against neuroscience predictions on an 8×8 image gridworld, with linear probes on their encoders. A per-action successor-feature fix raised reward-change success from **0.00 to 0.89** (Cohen's d = 4.6, 3/3 seeds) while falsifying the mechanism it was predicted to work through.

Shrikrishna Rajule · course project, Spring 2026 · simulation only (gridworld, CPU, 3 seeds)

![Few-shot adaptation curves per agent and condition](results/figures/adaptation_grid.png)

*Few-shot adaptation: return and greedy success per (agent, changed condition), mean over 3 seeds.*

---

## The question

Cognitive-neuroscience theory makes specific predictions about which learning architecture should adapt fastest to which kind of change:

| ID | Prediction | Basis |
|---|---|---|
| H1 | The successor representation (SR) adapts fastest when the **reward** moves | SR factorizes value into an occupancy map ψ and reward weights **w**, so revaluation needs only a new **w** (Momennejad et al., 2017) |
| H2 | Replay adapts fastest when the **transitions** change | Dyna-style replay propagates new transitions directly (Sutton, 1990) |
| H3 | H1 and H2 together give a crossover dissociation | the critical test |
| H4 | A graded change in appearance (rate-remapping analog) costs zero-shot success but recovers quickly | state identity is preserved (Sanders, Wilson & Gershman, 2020) |
| H5 | Permuting the observation channels (global-remapping analog) is strictly harder than H4 | the observation-to-state map must be relearned |

## Method

- **Environment** (`src/envs/gridworld.py`): a deterministic 8×8 gridworld written as a TorchRL `EnvBase`. Observations are 3-channel 8×8 images (agent, goal, walls); 4 actions; +1 at the goal, −0.01 per step, 50-step limit. Five conditions on two orthogonal axes:
  - layout: `stable`, `reward_change` (goal moves), `transition_change` (a wall moves);
  - observation: `obs_visual` (low-intensity distractor pixels), `obs_remap` (fixed channel permutation).
- **Agents**, all with the same small CNN encoder; only the head differs:
  - **PPO** (TorchRL, on-policy actor-critic);
  - **SR**: deep successor features, Q(s,a) = ⟨ψ(s,a), **w**⟩ with ℓ2-normalized φ(s);
  - **Replay**: DQN with a large replay buffer and 2 Q-updates per environment step (Dyna-style).
- **Protocol**, per agent and seed ∈ {0, 1, 2}: train on `stable` → zero-shot evaluation on all five conditions (20 greedy episodes per checkpoint) → few-shot adaptation on each changed condition (20 PPO batches or 60 SR/Replay episodes). For SR on `reward_change`, a `wonly` variant freezes the encoder and ψ head and updates only **w**.
- **Metrics**: greedy success (end of phase = mean of the last 3 evaluation points), normalized AUC of the success curve over the adaptation window, time to first cross 0.5, and 5-fold cross-validated linear probes on encoder features over 122 walkable states (agent row, agent column, goal column, Manhattan distance to goal).
- **Statistics** (`scripts/stats_summary.py`): per-seed paired differences, paired Cohen's d, bootstrap intervals, sign and Wilcoxon tests. With n = 3 seeds the smallest achievable two-sided p is 0.25, so direction, effect size and per-seed values are reported side by side.

## Results

All numbers are mean ± std over 3 seeds and are read from `results/summary_table.csv`, `results/adaptation_metrics.csv`, `results/extensions_summary.csv`, `results/stats_summary.csv` and `results/csv/probe_results.csv`.

**Few-shot adaptation, end-of-phase greedy success**

| Agent | Reward change | Transition change | Obs visual | Obs remap |
|---|---|---|---|---|
| PPO | 0.11 ± 0.19 | 1.00 ± 0.00 | 0.56 ± 0.51 | 0.56 ± 0.51 |
| SR (full) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.19 |
| Replay | 0.78 ± 0.38 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.50 ± 0.71 |

**Adaptation AUC / median steps to 0.5 success**

| Agent | Reward change | Transition change | Obs visual | Obs remap |
|---|---|---|---|---|
| PPO | 0.15 / 2 | 1.00 / 2 | 0.83 / 2 | 0.28 / 13 |
| SR (full) | 0.12 / 5 | 0.14 / 10 | 0.08 / 10 | 0.08 / 35 |
| SR (`wonly`) | 0.38 / 5 | - | - | - |
| Replay | 0.44 / 25 | 0.97 / 5 | 0.98 / 5 | 0.30 / 25 |

**Hypothesis readout**

- **H1, partly supported.** End-of-phase snapshots rank Replay > PPO > SR, but the AUC view recovers the predicted SR direction: SR-`wonly` 0.38 > PPO 0.15 > SR-full 0.12 on `reward_change`, short of Replay's 0.44.
- **H2, directionally supported.** Replay and PPO both reach 1.00 on `transition_change` (near ceiling, so the gap is small).
- **H3, not supported across agents.** Replay leads on both changes. Within SR, reward-change AUC (`wonly`, 0.38) is 2.7× its transition-change AUC (0.14).
- **H4, clean for Replay** (zero-shot 0.67 → adapted 1.00); PPO regressed from 1.00 to 0.56 when fine-tuned at its training learning rate.
- **H5, supported for Replay** (0.50 on `obs_remap` vs 1.00 on `obs_visual`); PPO ties numerically; SR is near floor on both.

**What the encoders represent** (linear probes, mean over seeds; `results/figures/representation_probe.png`)

| Probe target | PPO | SR | Replay |
|---|---|---|---|
| agent row (R²) | 0.79 | 0.68 | 0.69 |
| agent column (R²) | 0.73 | −0.15 | 0.70 |
| goal column (accuracy, chance 0.5) | 0.59 | 0.94 | 0.37 |
| Manhattan distance to goal (R²) | −3.1 | +0.50 | −1.4 |

The SR encoder is the only one that linearly encodes goal identity and distance to goal, and it loses agent column. That points at policy extraction (Q-values that tie along the column actions) rather than representation collapse as the reason SR finds the goal transiently but does not hold a greedy policy.

## Three predicted fixes, tested

| Fix | Prediction | Outcome |
|---|---|---|
| #1 PPO adaptation learning rate ÷ 10 | removes the `obs_visual` fine-tuning regression | end-of-phase success 0.56 → 1.00 on `obs_visual`; AUC 0.83 → 1.00 |
| #2 Q-margin hinge on SR | forces a confident argmax | **negative result**: 0.00 AUC on every condition |
| #3 Action-conditioned features φ(s, a) (Barreto et al., 2017) | per-action features restore column discrimination, so the greedy policy holds | `reward_change` end-of-phase success **0.00 → 0.89** vs SR-full (paired Cohen's d = 4.6, 3/3 seeds improved; sign-test p = 0.25, the floor at n = 3); AUC 0.12 → 0.58; `obs_remap` 0.11 → 0.56 |

**The mechanism was wrong.** Fix #3 worked, but not for the predicted reason: probed directly, the action-conditioned features did not linearly encode agent column on any seed (R² below zero on all three; `results/csv/probe_results.csv`, `feature_kind = action_conditioned`). The improvement is real; the representational story that motivated it is falsified, and the actual route is left open.

## Other negative and limiting results

- SR-full end-of-phase success sits at or near 0 on every changed condition, although per-seed peaks reach 1.00 during adaptation; only the AUC view shows this.
- Without φ-normalization, the SR loss exceeded 10⁷ within 100 episodes (`results/figures/ablation_sr_no_norm.png`), consistent with the representation collapse in deep successor features described by Chua et al. (2024).
- Extending SR training from 300 to 500 episodes and rebalancing its reward loss changed what the encoder represents but did not make the greedy policy persist.

## Scope

- Simulation only: a small 8×8 deterministic gridworld on one CPU machine. No claim about scale or about physical systems.
- 3 seeds per agent and condition; every test is underpowered (minimum p = 0.25), so effects are reported as direction, effect size and per-seed values.
- The observation conditions are computational analogs of rate and global remapping, not models of hippocampal dynamics.
- Model checkpoints are not included (they are regenerated by training); the probe script and the adaptation-only stages need them.

## How to run

Python 3.10, CPU only.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter          # only for the analysis notebook

export PYTHONPATH="."        # run everything from the repository root
python scripts/check_env.py  # environment sanity check

python run.py                                     # PPO, SR, Replay, SR no-norm ablation, notebook
python run.py --only ppo_lr10x sr_qmargin sr_ac   # the three fixes
python scripts/probe_representations.py           # linear probes (needs checkpoints)
python scripts/analyze_extensions.py              # fix-vs-baseline tables and figures
python scripts/stats_summary.py                   # per-claim statistics
```

Approximate wall time from the original runs on a laptop CPU: PPO ~20 min, SR ~60 min, Replay ~60 min, ablation ~5 min; the baseline pipeline is about 2.5 h serial.

## Repository map

```
src/            environment, agents (PPO, SR, SR action-conditioned, replay), models, evaluation
scripts/        training, adaptation, probes, statistics
configs/        environment and agent configs
notebooks/      analysis.ipynb (figures and summary tables; outputs cleared)
results/        figures/, csv/ (per-run logs), summary CSVs
report.md       full write-up of the baseline study (hypotheses, methods, results, discussion)
run.py          single entry point
```

`report.md` covers the baseline study; the three fixes are documented in this README and in `results/extensions_summary.csv` and `results/stats_summary.csv`.

## Credits

Built on PyTorch, TorchRL, TensorDict, Gymnasium, NumPy, pandas, Matplotlib, SciPy and scikit-learn.

Key references: Dayan (1993); Sutton (1990); Barreto et al. (2017), *Successor features for transfer in reinforcement learning*, NeurIPS; Momennejad et al. (2017), *Nature Human Behaviour*; Russek et al. (2017), *PLoS Computational Biology*; Sanders, Wilson & Gershman (2020), *eLife*; Chua et al. (2024), *Learning successor features the simple way*, NeurIPS, arXiv:2410.22133. Full list in `report.md`.

## License

Apache License 2.0 (see `LICENSE`).
