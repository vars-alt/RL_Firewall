from rl_firewall.env import FirewallSim, EpisodeConfig
import pytest

def test_reproducible_episode():
    e1=FirewallSim(EpisodeConfig(steps=12,seed=44)); e2=FirewallSim(EpisodeConfig(steps=12,seed=44))
    s1=e1.reset();s2=e2.reset(); assert s1==s2
    for _ in range(12):
        a1=e1.step(1);a2=e2.step(1)
        assert a1[0]==a2[0] and a1[1]==a2[1] and a1[3]==a2[3]

def test_state_bounds_and_step_shape():
    e=FirewallSim(EpisodeConfig(steps=1,seed=1)); s=e.reset()
    ns,r,d,info=e.step(0)
    assert all(0<=v<=bound for v,bound in zip(ns,(4,3,2)))
    assert isinstance(r,float) and d and {'tp','fp','missed','malicious','benign'}<=set(info)

def test_invalid_action_rejected():
    e=FirewallSim(EpisodeConfig(steps=1,seed=1));e.reset()
    with pytest.raises(ValueError):e.step(9)

def test_invalid_config_rejected():
    with pytest.raises(ValueError): FirewallSim(EpisodeConfig(steps=0))
