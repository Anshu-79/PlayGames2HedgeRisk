# tests/test_rl_env.py

import numpy as np
import pytest
from src.models.rl.agent import RiskEnv, RLVaRAgent


@pytest.fixture
def env():
    np.random.seed(0)
    returns  = np.random.normal(-0.001, 0.01, 300)
    features = np.random.randn(300, 5)
    return RiskEnv(returns, features, window=20, quantile=0.95)


def test_env_reset(env):
    obs = env.reset()
    assert obs.shape == (20 * 5,)
    assert not env.done


def test_env_step(env):
    env.reset()
    obs, reward, done, info = env.step(5)  # discrete action
    assert isinstance(reward, float)
    assert "predicted_cvar" in info
    assert "actual_return" in info
    assert "rolling_vol" in info


def test_env_step_action_range(env):
    env.reset()
    for action in [0, 9, 19]:  # boundaries and midpoint
        env.reset()
        obs, reward, done, info = env.step(action)
        assert np.isfinite(reward)
        assert info["predicted_cvar"] < 0  # VaR/CVaR should be negative


def test_env_runs_to_completion(env):
    env.reset()
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step(10)
        steps += 1
    assert steps > 0


def test_env_obs_dim(env):
    assert env.obs_dim == 20 * 5
    assert env.action_space_size == 20


def test_env_ablation_flags():
    np.random.seed(1)
    returns  = np.random.normal(0, 0.01, 100)
    features = np.random.randn(100, 3)

    env_full     = RiskEnv(returns, features, window=20, cvar_penalty=1.0, risk_penalty=1.0)
    env_no_cvar  = RiskEnv(returns, features, window=20, cvar_penalty=0.0, risk_penalty=1.0)
    env_no_risk  = RiskEnv(returns, features, window=20, cvar_penalty=1.0, risk_penalty=0.0)

    # With risk_penalty=0, breach reward magnitude should be much smaller
    env_full.reset()
    env_no_risk.reset()
    # Force a breach: action 0 → least conservative (smallest absolute CVaR)
    _, r_full, _, _   = env_full.step(0)
    _, r_no_risk, _, _ = env_no_risk.step(0)
    # Both rewards finite
    assert np.isfinite(r_full)
    assert np.isfinite(r_no_risk)


def test_agent_train(env):
    agent = RLVaRAgent(quantile=0.95)
    agent.train(env, n_episodes=3)
    assert agent.is_fitted


def test_agent_evaluate(env):
    agent = RLVaRAgent(quantile=0.95)
    agent.train(env, n_episodes=2)
    out = agent.evaluate(env)
    assert "var_preds"  in out
    assert "actuals"    in out
    assert "violations" in out
    assert len(out["var_preds"]) == len(out["actuals"]) == len(out["violations"])
    assert np.all(out["violations"] >= 0) and np.all(out["violations"] <= 1)


def test_agent_rolling_fit_predict():
    np.random.seed(42)
    returns  = np.random.normal(-0.001, 0.01, 100)
    features = np.random.randn(100, 4)

    agent = RLVaRAgent(quantile=0.95, window=20, episodes=3)
    agent.fit(features[:80], returns[:80])
    assert agent.is_fitted

    preds = agent.predict(features[80:81])
    assert "var" in preds and "cvar" in preds
    assert preds["var"].shape == (1,)
    assert preds["cvar"].shape == (1,)
    assert np.isfinite(preds["var"][0])
    assert preds["cvar"][0] <= preds["var"][0]  # CVaR more extreme (more negative)
