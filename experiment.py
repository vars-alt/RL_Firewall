"""Train, tune and evaluate policies using disjoint seeded episode sets."""
import csv, json, os
import numpy as np
from .env import FirewallSim, EpisodeConfig
from .agents import QAgent, ThresholdAgent, StaticRestrictiveAgent, RandomAgent


def make_config(seed, steps, prevalence_range, drift_range, quality_range=(0.50, 0.65)):
    rng = np.random.default_rng(seed)
    return EpisodeConfig(steps=steps, seed=seed,
        threat_rate=float(rng.uniform(*prevalence_range)),
        drift=float(rng.uniform(*drift_range)),
        score_quality=float(rng.uniform(*quality_range)))


def train(episodes=1200, steps=100, seed=7):
    agent = QAgent(seed=seed)
    rewards = []
    for ep in range(episodes):
        env = FirewallSim(make_config(seed + ep, steps, (0.08, 0.42), (-0.12, 0.12)))
        s = env.reset(); total = 0.0
        while True:
            a = agent.act(s, True); ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done); total += r; s = ns
            if done: break
        rewards.append(total)
        agent.epsilon = max(0.04, agent.epsilon * 0.995)
    return agent, rewards


def evaluate(agent, method, episodes=50, steps=100, seed=9000,
             prevalence_range=(0.08, 0.42), drift_range=(-0.12, 0.15), quality_range=(0.50, 0.65)):
    rows = []
    for ep in range(episodes):
        cfg = make_config(seed + ep, steps, prevalence_range, drift_range, quality_range)
        env = FirewallSim(cfg); s = env.reset()
        totals = {k: 0 for k in ('reward','tp','fp','missed','restricted_threat','restricted_benign','malicious','benign')}
        action_counts = [0, 0, 0]
        while True:
            a = agent.act(s, False) if method == 'RL' else agent.act(s)
            ns, r, done, info = env.step(a); totals['reward'] += r
            for k in totals:
                if k != 'reward': totals[k] += info[k]
            action_counts[a] += 1; s = ns
            if done: break
        rows.append({'method': method, 'episode': ep, **totals,
                     'allow_steps': action_counts[0], 'rate_limit_steps': action_counts[1],
                     'quarantine_steps': action_counts[2]})
    return rows


def tune_threshold(episodes=80, steps=100, seed=5000):
    """Select a simple threshold baseline on a validation seed range only."""
    candidates = [ThresholdAgent(l, q) for l in range(1, 4) for q in range(max(2, l + 1), 5)]
    scores = []
    for idx, agent in enumerate(candidates):
        rows = evaluate(agent, f'candidate_{idx}', episodes, steps, seed)
        scores.append(float(np.mean([r['reward'] for r in rows])))
    best_idx = int(np.argmax(scores))
    return candidates[best_idx], {'validation_mean_reward': scores[best_idx],
        'selected_limit_at': candidates[best_idx].limit_at,
        'selected_quarantine_at': candidates[best_idx].quarantine_at,
        'candidates_tested': len(candidates)}


def summarize(rows):
    result = []
    for method in sorted(set(r['method'] for r in rows)):
        rr = [r for r in rows if r['method'] == method]
        sums = {k: sum(r[k] for r in rr) for k in ('tp','fp','missed','restricted_threat','restricted_benign','malicious','benign')}
        tp, fp, missed, benign = sums['tp'], sums['fp'], sums['missed'], sums['benign']
        rewards = np.array([r['reward'] for r in rr], dtype=float)
        # Episode-level bootstrap CI for mean reward, reproducibly seeded per method.
        rng = np.random.default_rng(7331 + sum(map(ord, method)))
        boot = np.array([np.mean(rng.choice(rewards, len(rewards), replace=True)) for _ in range(2000)])
        result.append({'method': method, 'mean_reward': float(np.mean(rewards)),
          'reward_sd': float(np.std(rewards, ddof=1)) if len(rewards)>1 else 0.0,
          'reward_ci95_low': float(np.quantile(boot, .025)), 'reward_ci95_high': float(np.quantile(boot, .975)),
          'precision': tp/(tp+fp) if tp+fp else 0.0,
          'recall': tp/(tp+missed) if tp+missed else 0.0,
          'false_positive_rate': fp/benign if benign else 0.0,
          'miss_rate': missed/(tp+missed) if tp+missed else 0.0,
          'action_allow_fraction': sum(r['allow_steps'] for r in rr)/(len(rr)*max(1,rr[0]['allow_steps']+rr[0]['rate_limit_steps']+rr[0]['quarantine_steps'])),
          'action_rate_limit_fraction': sum(r['rate_limit_steps'] for r in rr)/(len(rr)*max(1,rr[0]['allow_steps']+rr[0]['rate_limit_steps']+rr[0]['quarantine_steps'])),
          'action_quarantine_fraction': sum(r['quarantine_steps'] for r in rr)/(len(rr)*max(1,rr[0]['allow_steps']+rr[0]['rate_limit_steps']+rr[0]['quarantine_steps'])),
          'episodes': len(rr)})
    return result


def run(outdir='results', episodes=1200, eval_episodes=100, steps=100, seed=7, validation_episodes=80):
    os.makedirs(outdir, exist_ok=True)
    rl, curve = train(episodes, steps, seed)
    tuned, tune_details = tune_threshold(validation_episodes, steps, seed + 30000)
    policies = [('RL', rl), ('Tuned_threshold', tuned), ('Default_threshold', ThresholdAgent()),
                ('Always_quarantine', StaticRestrictiveAgent()), ('Random', RandomAgent(seed+3))]
    rows = []
    for name, policy in policies:
        rows += evaluate(policy, name, eval_episodes, steps, seed + 60000)
    summary = summarize(rows)
    with open(os.path.join(outdir, 'evaluation_episodes.csv'), 'w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    with open(os.path.join(outdir, 'summary.json'), 'w') as f: json.dump(summary, f, indent=2)
    with open(os.path.join(outdir, 'training_rewards.csv'), 'w', newline='') as f:
        w=csv.writer(f); w.writerow(['episode','reward']); w.writerows(enumerate(curve))
    np.save(os.path.join(outdir, 'q_table.npy'), rl.q)
    with open(os.path.join(outdir, 'validation_tuning.json'), 'w') as f: json.dump(tune_details, f, indent=2)
    with open(os.path.join(outdir, 'experiment_config.json'), 'w') as f:
        json.dump({'training_episodes': episodes, 'validation_episodes': validation_episodes,
                   'evaluation_episodes': eval_episodes, 'steps_per_episode': steps,
                   'seed': seed, 'evaluation_seed_start': seed+60000,
                   'validation_seed_start': seed+30000}, f, indent=2)
    return summary, curve
