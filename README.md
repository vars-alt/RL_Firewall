# RL Firewall: Evaluating Learned Defensive Policies in a Controlled Simulator

**A fully offline, synthetic policy-learning experiment. It does not inspect network traffic, modify firewall rules, connect to a network, or implement a deployable firewall.**

RL Firewall explores whether tabular Q-learning can learn useful decisions in a deliberately abstract environment with simulated threat batches, response costs and availability trade-offs. It is a research/engineering prototype for comparing policy behavior—not a real-world efficacy claim.

## What is implemented

- Synthetic batch environment with prevalence variation and gradual within-episode drift.
- Discrete observation: estimated-risk bin, simulated-load bin, and recent risk trend.
- Three abstract action levels: allow, rate-limit, quarantine (no real controls).
- Tabular Q-learning with epsilon-greedy exploration.
- Comparisons against a validation-tuned threshold policy, fixed threshold, always-restrictive policy and random policy.
- Separate seed ranges for training, baseline tuning and final evaluation.
- Episode metrics: reward, precision, recall, false-positive rate, miss rate, and policy action proportions.
- Bootstrap 95% confidence interval for mean episode reward (episode-level resampling).
- CSV/JSON outputs, training reward trace, Q-table, and run configuration.
- Optional Streamlit results dashboard and pytest tests.

## Environment and reward

The environment produces generated batch labels and score values. Action effects are represented as synthetic flags/restrictions and costs. The state is a coarse summary, so the environment is intentionally small and partially informative. Reward weights are assumptions, not operational firewall priorities; these weights materially affect policy behavior and results.

## Install and run

Python 3.9+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e '.[test,dashboard]'
pytest -q
python -m rl_firewall.cli --episodes 1200 --validation-episodes 80 --eval-episodes 100 --steps 100 --seed 7
```

Outputs are written to `results/` (see `results/README.md`). Change the seed or experiment counts to rerun. A run configuration is recorded for each experiment.

## Dashboard

After generating results:

```bash
streamlit run dashboard/app.py
```

The dashboard visualizes result files from the simulator. It is not a control panel for a real firewall.

## Experimental discipline

The baseline tuning uses its own validation seed range. Final policies are compared on a separate evaluation seed range. Do not select reward weights, state features or hyperparameters based on final evaluation results and then report those same results as untouched test performance. For a more rigorous study, repeat the entire train/tune/evaluate process over multiple independent experiment seeds and report between-run variation.

## Limitations

- The environment is synthetic and is not calibrated against observed network data.
- The state is coarse and omits many variables; it is not necessarily Markov in a real-world sense.
- The generated scores are simplistic; prevalence, score separation, load and reward assumptions determine outcomes.
- The tuned threshold baseline is tuned on one validation sample and may not be optimal.
- Reward confidence intervals are episode bootstrap intervals for a single training run, not uncertainty across independent training runs.
- The project demonstrates implementation and evaluation mechanics, not RL superiority or deployability.

## Repository structure

```text
src/rl_firewall/    simulator, policies, training and evaluation
 dashboard/         optional Streamlit dashboard
 tests/             automated tests
 results/           example output artifacts
 docs/              methodology notes
```

## License

MIT.
