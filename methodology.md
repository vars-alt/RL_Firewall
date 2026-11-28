# Methodology notes

The simulation is a small synthetic environment for learning and comparing abstract response policies. It is deliberately not a network, traffic replay system or operational firewall.

## State, action, reward

State is a discretized summary of smoothed synthetic score risk, simulated service load, and recent risk trend. The actions represent three abstract response intensities. Reward combines threat mitigation, missed-threat penalties, benign disruption costs and a small intervention cost. These weights are choices made by the experiment author and should be sensitivity-tested before making conclusions.

## Evaluation design

The code uses distinct seeded ranges for agent training, threshold-policy tuning, and final evaluation. The threshold baseline is selected using validation episodes; the final comparison does not use those same episode seeds. Final episode metrics are aggregated and mean reward is accompanied by a bootstrap interval resampling episodes.

## Limitations and next research questions

- Score distributions and label generation are synthetic and not calibrated to real systems.
- State discretization is coarse; omitted variables may make the problem partially observable.
- Reward weights can change the policy ranking. Sensitivity analysis is needed.
- The bootstrap interval reflects episodes from one learned policy, not multiple training runs.
- Additional work should repeat the complete training and tuning pipeline across independent seeds, compare matched evaluation scenarios, and examine reward-weight sensitivity.
- Policy ranking here cannot support deployment or efficacy claims.
