"""Train a deterministic portfolio policy by differentiating realised log returns."""

from pathlib import Path

import numpy as np
import torch

from scripts.data import load_training_splits
from scripts.env import Env
from scripts.policy import Policy


class PortfolioAgent:
    def __init__(
        self, n_neurons, T, learning_rate=1e-3, data_path="data/datasets",
        mode="training", model_path=None, lookback=30, device="cpu", seed=42,
    ):
        self.device = device
        if mode == "training":
            train, validation = load_training_splits(data_path)
            self.envs = {
                "train": Env(context="train", returns=train, T=T, lookback=lookback, seed=seed),
                "validation": Env(context="validation", returns=validation, T=T, lookback=lookback, seed=seed),
            }
            reference_env = self.envs["train"]
        elif mode == "predicting":
            self.env_test = Env(data_path=data_path, context="test", T=T, lookback=lookback, seed=seed)
            self.envs = {"test": self.env_test}
            reference_env = self.env_test
        else:
            raise ValueError("mode must be training or predicting")

        torch.manual_seed(seed)
        self.policy = Policy(reference_env.n_states, n_neurons, reference_env.n_actions).to(device)
        if model_path is not None and mode == "predicting":
            self.policy.load(model_path)
            self.policy.eval()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)

    def save_checkpoint(self, path, next_iteration, best_validation):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "next_iteration": next_iteration,
                "model_state": self.policy.state_dict(),
                "optim_state": self.optimizer.state_dict(),
                "best_validation": best_validation,
                "episode_rng": self.envs["train"].rng.getstate(),
            },
            temporary,
        )
        temporary.replace(path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if "best_validation" not in checkpoint:
            raise ValueError("This checkpoint predates validation-only selection. Start a fresh training run.")
        self.policy.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optim_state"])
        self.envs["train"].rng.setstate(checkpoint["episode_rng"])
        return checkpoint["next_iteration"], checkpoint["best_validation"]

    def select_action(self, state):
        inputs = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.policy(inputs).squeeze(0)

    def generate_episode(self, env_name, start=None):
        env = self.envs[env_name]
        states, actions, rewards = [], [], []
        portfolio_values, benchmark_values = [], []
        state = env.reset(start)

        for _ in range(env.T):
            weights = self.select_action(state)
            # The state only contains past returns. Use the realised return for the same
            # transition to compute a differentiable reward for these weights.
            realised = torch.as_tensor(env.current_returns(), dtype=weights.dtype, device=self.device)
            rewards.append(torch.log1p(torch.dot(weights, realised)))
            states.append(state)
            actions.append(weights.detach().cpu().numpy())
            state, _, _ = env.step(weights)
            portfolio_values.append(env.PV)
            benchmark_values.append(env.PV_balanced)

        return states, actions, rewards, portfolio_values, benchmark_values

    @staticmethod
    def get_policy_loss(rewards, gamma):
        """Negative discounted mean log return, without within-episode centring."""
        steps = torch.arange(len(rewards), device=rewards[0].device)
        return -(torch.stack(rewards) * (gamma ** steps)).mean()

    def evaluate_policy(self, n_validation_episodes):
        """Evaluate on the same validation starts at each training iteration."""
        env = self.envs["validation"]
        count = min(n_validation_episodes, env.max_start + 1)
        starts = np.linspace(0, env.max_start, count, dtype=int)
        with torch.no_grad():
            values = [self.generate_episode("validation", int(start))[3:] for start in starts]
        return (
            float(np.mean([agent[-1] for agent, _ in values])),
            float(np.mean([benchmark[-1] for _, benchmark in values])),
        )

    def train_agent(
        self, gamma=0.99, n_train_iterations=50, n_validation_episodes=5,
        n_train_trajectories=4, save_best_path="models/policy_network.pt",
        verbose=True, start_iteration=0, best_validation=-float("inf"),
        checkpoint_path="models/checkpoint.pt", n_test_episodes=None,
    ):
        # Keep the old keyword usable for existing callers. It now counts validation episodes.
        if n_test_episodes is not None:
            n_validation_episodes = n_test_episodes
        if n_validation_episodes < 1 or n_train_trajectories < 1 or n_train_iterations < 1:
            raise ValueError("Training iterations, trajectories, and validation episodes must be positive.")
        logs = {"iteration": [], "loss": [], "validation_value": [], "validation_equal_weight": []}
        self.policy.train()

        for iteration in range(start_iteration, start_iteration + n_train_iterations):
            losses = [
                self.get_policy_loss(self.generate_episode("train")[2], gamma)
                for _ in range(n_train_trajectories)
            ]
            loss = torch.stack(losses).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            validation_value, benchmark_value = self.evaluate_policy(n_validation_episodes)
            logs["iteration"].append(iteration)
            logs["loss"].append(loss.item())
            logs["validation_value"].append(validation_value)
            logs["validation_equal_weight"].append(benchmark_value)

            if validation_value > best_validation:
                best_validation = validation_value
                Path(save_best_path).parent.mkdir(parents=True, exist_ok=True)
                self.policy.save(save_best_path)
            self.save_checkpoint(checkpoint_path, iteration + 1, best_validation)

            if verbose:
                print(f"Iteration {iteration}: loss={loss.item():.5f}, "
                      f"validation={validation_value:.5f}, equal-weight={benchmark_value:.5f}")
        return logs


# Compatibility with notebooks that imported the original class name.
REINFORCE = PortfolioAgent
