from rl_firewall.agents import QAgent,ThresholdAgent,StaticRestrictiveAgent,RandomAgent

def test_baselines_actions_valid():
    s=(2,1,1)
    assert ThresholdAgent().act(s) in range(3)
    assert StaticRestrictiveAgent().act(s)==2
    assert RandomAgent(1).act(s) in range(3)

def test_qagent_update_changes_value():
    a=QAgent(seed=1);s=(1,2,1);ns=(2,1,2)
    before=a.q[s][1];a.update(s,1,3,ns,True)
    assert a.q[s][1]!=before

def test_agent_state_shape():
    a=QAgent(seed=2)
    assert a.q.shape==(5,4,3,3)
