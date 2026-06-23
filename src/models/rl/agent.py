# src/models/rl/agent.py
#
# IQN (Implicit Quantile Network) RL agent for VaR/CVaR estimation.
#
# Ported from research_VAR/05_rl_model.py and adapted to this framework.
#
# Reward (legacy, proven):
#   Breach    → −10 × |miss| / vol,  capped at −25
#   No-breach → +4 × exp(−10 × buffer)
#
# State:  rolling window of features, flattened  (obs_dim = window × n_feats)
# Action: discrete 0..n_actions-1 → vol multiplier ∈ [0.5, 4.5] → VaR
#
# Two usage modes:
#   Ablation/stability experiments  →  train(env)  /  evaluate(env)
#   Rolling window backtest         →  fit(X, y)   /  predict(X)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
from collections import deque

from src.models.base import BaseRLAgent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class RiskEnv:
    """
    RL environment for VaR/CVaR estimation with discrete actions.

    State:  rolling window of features, flattened  (window × n_features)
    Action: integer 0..n_actions-1  →  vol multiplier  →  CVaR prediction
    Reward: legacy smooth reward weighted by ablation flags
    """

    def __init__(
        self,
        returns: np.ndarray,
        features: np.ndarray,
        window: int = 20,
        quantile: float = 0.95,
        n_actions: int = 20,
        cvar_penalty: float = 1.0,
        risk_penalty: float = 1.0,
    ):
        self.returns = np.asarray(returns, dtype=np.float32)
        self.features = np.asarray(features, dtype=np.float32)
        self.window = window
        self.quantile = quantile
        self.n_actions = n_actions
        self.cvar_penalty = cvar_penalty  # ablation: weight on no-breach reward
        self.risk_penalty = risk_penalty  # ablation: weight on breach penalty
        self.t = window
        self.done = False

    def reset(self) -> np.ndarray:
        self.t = self.window
        self.done = False
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        return self.features[self.t - self.window : self.t].flatten()

    def step(self, action: int) -> tuple:
        rolling_vol = float(self.returns[self.t - self.window : self.t].std()) + 1e-8

        # Action → vol multiplier ∈ [0.5, 4.5] → CVaR prediction
        vol_multiplier = 0.5 + (action / self.n_actions) * 4.0
        predicted_cvar = -(rolling_vol * vol_multiplier)

        actual_return = float(self.returns[self.t])

        # Legacy reward (research_VAR), scaled by ablation flags
        if actual_return < predicted_cvar:
            raw = -10.0 * abs(actual_return - predicted_cvar) / rolling_vol
            reward = max(raw, -25.0) * max(self.risk_penalty, 0.01)
        else:
            buffer = actual_return - predicted_cvar
            reward = 4.0 * np.exp(-10.0 * buffer) * max(self.cvar_penalty, 0.01)

        self.t += 1
        self.done = self.t >= len(self.returns)
        obs = self._get_obs() if not self.done else np.zeros(self.obs_dim, dtype=np.float32)

        return obs, float(reward), self.done, {
            "predicted_cvar": predicted_cvar,
            "actual_return": actual_return,
            "rolling_vol": rolling_vol,
        }

    @property
    def obs_dim(self) -> int:
        return self.window * self.features.shape[1]

    @property
    def action_space_size(self) -> int:
        return self.n_actions


# ---------------------------------------------------------------------------
# Implicit Quantile Network
# ---------------------------------------------------------------------------


class _IQN(nn.Module):
    """Implicit Quantile Network (IQN) — distributional Q-learning backbone."""

    def __init__(self, state_size: int, action_size: int, embedding_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
        )
        self.phi = nn.Linear(embedding_dim, 128)
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, action_size)

    def forward(self, state: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """
        state : (B, state_dim)
        tau   : (B, N, 1)   — sampled quantile levels
        returns (B, N, action_size)
        """
        x = self.feature_layer(state).unsqueeze(1)  # (B, 1, 128)

        i_pi = np.pi * torch.arange(
            1, self.embedding_dim + 1, dtype=torch.float32, device=state.device
        )
        cos_tau = torch.cos(tau * i_pi.view(1, 1, -1))  # (B, N, embed)
        tau_emb = F.relu(self.phi(cos_tau))              # (B, N, 128)

        h = F.relu(self.fc1(x * tau_emb))   # (B, N, 128)
        return self.fc2(h)                   # (B, N, actions)


# ---------------------------------------------------------------------------
# Internal IQN training engine
# ---------------------------------------------------------------------------


class _IQNEngine:
    """Replay buffer + target network + quantile Huber update for IQN."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 32,
        memory_size: int = 2000,
        tau_steps: int = 8,
        lr: float = 5e-4,
    ):
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.tau_steps = tau_steps

        self.q_net = _IQN(state_size, action_size).to(DEVICE)
        self.target_net = _IQN(state_size, action_size).to(DEVICE)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        self.memory: deque = deque(maxlen=memory_size)

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        s = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        tau = torch.rand(1, 32, 1).to(DEVICE)
        with torch.no_grad():
            q = self.q_net(s, tau).mean(dim=1)
        return int(q.argmax(dim=1).item())

    def remember(self, s, a, r, s_next, done):
        self.memory.append((s, a, r, s_next, done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states      = torch.FloatTensor(np.array(states)).to(DEVICE)
        actions     = torch.LongTensor(np.array(actions)).unsqueeze(1).to(DEVICE)
        rewards     = torch.FloatTensor(np.array(rewards)).unsqueeze(1).to(DEVICE)
        next_states = torch.FloatTensor(np.array(next_states)).to(DEVICE)
        dones       = torch.FloatTensor(np.array(dones)).unsqueeze(1).to(DEVICE)

        B = self.batch_size
        N = self.tau_steps

        # Target quantiles
        tau_prime = torch.rand(B, N, 1).to(DEVICE)
        with torch.no_grad():
            next_q       = self.target_net(next_states, tau_prime)
            next_actions = next_q.mean(dim=1).argmax(dim=1, keepdim=True)
            next_a_exp   = next_actions.unsqueeze(1).expand(-1, N, -1)
            tgt_q        = next_q.gather(2, next_a_exp).squeeze(2)
            targets      = rewards + self.gamma * tgt_q * (1 - dones)
            targets      = targets.unsqueeze(1)  # (B, 1, N)

        # Current quantiles
        tau   = torch.rand(B, N, 1).to(DEVICE)
        cur_q = self.q_net(states, tau)
        a_exp = actions.unsqueeze(1).expand(-1, N, -1)
        cur_q = cur_q.gather(2, a_exp).squeeze(2).unsqueeze(2)  # (B, N, 1)

        # Quantile Huber loss
        td_err  = targets - cur_q
        huber   = F.huber_loss(
            cur_q.expand(-1, -1, N),
            targets.expand(-1, N, -1),
            reduction="none",
            delta=1.0,
        )
        tau_b   = tau.view(B, N, 1)
        weights = (tau_b - (td_err.detach() < 0).float()).abs()
        loss    = (weights * huber).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())


# ---------------------------------------------------------------------------
# Public RL Agent
# ---------------------------------------------------------------------------


class RLVaRAgent(BaseRLAgent):
    """
    IQN-based RL agent for VaR/CVaR estimation.

    Ablation/stability experiment interface (BaseRLAgent):
        agent.train(env, n_episodes=50)
        agent.evaluate(env)  →  {"var_preds", "actuals", "violations"}
        agent.predict_var(obs)  →  float

    Rolling window backtest interface (duck-typed, no BaseModel inheritance):
        agent.fit(X_train, y_train)
        agent.predict(X_test)  →  {"var": array, "cvar": array}
    """

    def __init__(
        self,
        quantile: float = 0.95,
        hidden_dim: int = 128,   # reserved for config compat; IQN uses 128 internally
        lr: float = 5e-4,
        gamma: float = 0.99,
        n_actions: int = 20,
        window: int = 20,
        episodes: int = 50,
        batch_size: int = 32,
        memory_size: int = 2000,
        tau_steps: int = 8,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        cvar_reward: bool = True,
        risk_penalty: bool = True,
    ):
        super().__init__(quantile)
        self.lr = lr
        self.gamma = gamma
        self.n_actions = n_actions
        self.window = window
        self.episodes = episodes
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.tau_steps = tau_steps
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.cvar_reward = cvar_reward
        self.risk_penalty = risk_penalty

        self._engine: _IQNEngine = None
        self._last_X_train: np.ndarray = None  # rolling context for predict
        self._last_y_train: np.ndarray = None  # rolling vol context
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_engine(self, obs_dim: int) -> None:
        if self._engine is None:
            self._engine = _IQNEngine(
                state_size=obs_dim,
                action_size=self.n_actions,
                gamma=self.gamma,
                epsilon=self.epsilon_start,
                epsilon_min=self.epsilon_min,
                epsilon_decay=self.epsilon_decay,
                batch_size=self.batch_size,
                memory_size=self.memory_size,
                tau_steps=self.tau_steps,
                lr=self.lr,
            )

    def _run_episode(self, env: RiskEnv) -> tuple[float, float]:
        state = env.reset()
        done = False
        total_reward = 0.0
        breaches = 0
        steps = 0

        while not done:
            action = self._engine.act(state)
            next_state, reward, done, info = env.step(action)
            self._engine.remember(state, action, reward, next_state, done)
            self._engine.train_step()
            state = next_state
            total_reward += reward
            steps += 1
            if info["actual_return"] < info["predicted_cvar"]:
                breaches += 1

        self._engine.sync_target()
        breach_rate = breaches / steps * 100 if steps > 0 else 0.0
        return total_reward, breach_rate

    # ------------------------------------------------------------------
    # BaseRLAgent interface  (ablation / stability experiments)
    # ------------------------------------------------------------------

    def train(self, env: RiskEnv, n_episodes: int = None) -> None:
        """Train IQN on env for n_episodes (resets epsilon each call)."""
        n_ep = n_episodes if n_episodes is not None else self.episodes
        self._ensure_engine(env.obs_dim)
        self._engine.epsilon = self.epsilon_start

        print(f"[IQN] Training for {n_ep} episodes on {DEVICE} …")
        for ep in range(1, n_ep + 1):
            total_reward, breach_rate = self._run_episode(env)
            if ep % 10 == 0 or ep == 1:
                print(
                    f"  Ep {ep:3d} | Reward: {total_reward:8.1f} | "
                    f"ε: {self._engine.epsilon:.3f} | Breach: {breach_rate:.1f}%"
                )

        self.is_fitted = True
        print("[IQN] Training complete.")

    def evaluate(self, env: RiskEnv) -> dict:
        """Greedy rollout; returns var_preds, actuals, violations arrays."""
        if self._engine is None:
            raise RuntimeError("Agent not trained — call train() or fit() first.")

        state = env.reset()
        done = False
        var_preds, actuals, violations = [], [], []

        while not done:
            action = self._engine.act(state, greedy=True)
            next_state, _, done, info = env.step(action)
            var_preds.append(info["predicted_cvar"])
            actuals.append(info["actual_return"])
            violations.append(float(info["actual_return"] < info["predicted_cvar"]))
            state = next_state

        return {
            "var_preds":  np.array(var_preds,  dtype=np.float32),
            "actuals":    np.array(actuals,    dtype=np.float32),
            "violations": np.array(violations, dtype=np.float32),
        }

    def predict_var(self, obs: np.ndarray) -> float:
        """Single-step VaR from a flattened obs vector (RL inference)."""
        if self._engine is None:
            raise RuntimeError("Agent not trained — call train() or fit() first.")
        action = self._engine.act(obs, greedy=True)
        rolling_vol = self._vol_from_context()
        vol_multiplier = 0.5 + (action / self.n_actions) * 4.0
        return -(rolling_vol * vol_multiplier)

    # ------------------------------------------------------------------
    # Rolling window backtest interface  (duck-typed, fits BaseModel protocol)
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train or incrementally update IQN on (X_train, y_train) window.
        First call: full training; subsequent calls: 1-episode fine-tune.
        """
        self._last_X_train = X.copy()
        self._last_y_train = y.copy()

        if len(y) <= self.window:
            return

        env = RiskEnv(
            returns=y,
            features=X,
            window=self.window,
            quantile=self.quantile,
            n_actions=self.n_actions,
            cvar_penalty=1.0 if self.cvar_reward else 0.0,
            risk_penalty=1.0 if self.risk_penalty else 0.0,
        )
        self._ensure_engine(env.obs_dim)

        # Full training on first call; 1-episode fine-tune on subsequent calls
        n_ep = self.episodes if not self.is_fitted else 1
        for _ in range(n_ep):
            self._run_episode(env)

        self.is_fitted = True

    def predict(self, X: np.ndarray) -> dict:
        """Return {'var': array(1,), 'cvar': array(1,)} for rolling backtest."""
        if self._engine is None or not self.is_fitted:
            return {"var": np.array([np.nan]), "cvar": np.array([np.nan])}

        obs = self._build_rolling_obs(X)
        action = self._engine.act(obs, greedy=True)
        rolling_vol = self._vol_from_context()
        vol_multiplier = 0.5 + (action / self.n_actions) * 4.0
        var = -(rolling_vol * vol_multiplier)

        # CVaR is more extreme than VaR; use ES scaling factor (~1.25 for normal)
        cvar = var * 1.25

        return {
            "var":  np.array([var],  dtype=np.float32),
            "cvar": np.array([cvar], dtype=np.float32),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        if self._engine is None:
            raise RuntimeError("Nothing to save — agent not trained.")
        torch.save(self._engine.q_net.state_dict(), path)
        print(f"[IQN] Saved → {path}")

    def load(self, path: str) -> None:
        if self._engine is None:
            raise RuntimeError("Call train() or fit() first to initialize architecture.")
        self._engine.q_net.load_state_dict(torch.load(path, map_location=DEVICE))
        self._engine.target_net.load_state_dict(self._engine.q_net.state_dict())
        self.is_fitted = True
        print(f"[IQN] Loaded ← {path}")

    # ------------------------------------------------------------------
    # Private utilities
    # ------------------------------------------------------------------

    def _vol_from_context(self) -> float:
        if self._last_y_train is not None and len(self._last_y_train) > 1:
            return float(self._last_y_train.std()) + 1e-8
        return 0.02  # fallback ~2% weekly vol

    def _build_rolling_obs(self, X_test: np.ndarray) -> np.ndarray:
        """Reconstruct a rolling-window obs from stored context + X_test (1 row)."""
        n_feats = X_test.shape[1] if X_test.ndim == 2 else 1
        expected = self.window * n_feats

        if self._last_X_train is None:
            return np.zeros(expected, dtype=np.float32)

        need = self.window - 1
        ctx = self._last_X_train[-need:] if len(self._last_X_train) >= need else self._last_X_train
        obs = np.vstack([ctx, X_test]).flatten().astype(np.float32)

        if len(obs) < expected:
            obs = np.pad(obs, (expected - len(obs), 0))
        return obs
