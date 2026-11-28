from rl_firewall.experiment import train,evaluate,summarize,tune_threshold
from rl_firewall.agents import ThresholdAgent

def test_small_training_and_evaluation():
    agent,curve=train(episodes=3,steps=5,seed=2)
    assert len(curve)==3 and agent.q.shape==(5,4,3,3)
    rows=evaluate(ThresholdAgent(),'Threshold',episodes=2,steps=5,seed=4)
    assert len(rows)==2 and rows[0]['method']=='Threshold'
    assert len(summarize(rows))==1

def test_threshold_tuning_returns_valid_policy():
    policy,details=tune_threshold(episodes=2,steps=3,seed=10)
    assert 1<=policy.limit_at<=3 and policy.quarantine_at>=policy.limit_at+1
    assert details['candidates_tested']>0
