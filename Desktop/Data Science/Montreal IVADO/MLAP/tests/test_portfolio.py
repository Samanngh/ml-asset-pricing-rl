import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.data import load_training_splits, read_returns, write_splits
from scripts.reinforce import PortfolioAgent


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        t = np.arange(60)
        self.returns = pd.DataFrame(
            {"A": 0.001 + 0.0003 * (t % 4), "B": -0.0004 + 0.0001 * (t % 5)},
            index=pd.date_range("2020-01-01", periods=60, freq="B"),
        )
        write_splits(self.returns, self.directory)

    def test_reward_matches_same_transition_and_has_gradient(self):
        agent = PortfolioAgent([6, 6, 6], T=4, lookback=2, data_path=self.directory)
        _, _, rewards, wealth, _ = agent.generate_episode("train", start=0)
        loss = agent.get_policy_loss(rewards, gamma=1)
        self.assertAlmostEqual(float(loss.detach()), -np.log(wealth[-1]) / len(rewards), places=7)
        loss.backward()
        gradient = agent.policy.out.bias.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 1e-6)

    def test_training_succeeds_without_a_test_file_and_checkpoint_resumes(self):
        test_file = self.directory / "test.csv"
        test = read_returns(test_file)
        train, validation = load_training_splits(self.directory)
        self.assertLess(train.index[-1], validation.index[0])
        self.assertLess(validation.index[-1], test.index[0])
        test_file.unlink()

        agent = PortfolioAgent([6, 6, 6], T=4, lookback=2, data_path=self.directory)
        model_path = self.directory / "best.pt"
        checkpoint = self.directory / "checkpoint.pt"
        logs = agent.train_agent(n_train_iterations=2, n_train_trajectories=1,
                                 n_validation_episodes=3, save_best_path=model_path,
                                 checkpoint_path=checkpoint, verbose=False)
        self.assertEqual(logs["iteration"], [0, 1])
        self.assertEqual(agent.load_checkpoint(checkpoint), (2, max(logs["validation_value"])))

        test.to_csv(test_file)
        predictions = PortfolioAgent([6, 6, 6], T=4, lookback=2, data_path=self.directory,
                                     mode="predicting", model_path=model_path)
        self.assertEqual(len(predictions.generate_episode("test", start=0)[3]), 4)

    def test_legacy_validation_comes_from_training_tail(self):
        (self.directory / "validation.csv").unlink()
        train, validation = load_training_splits(self.directory)
        self.assertLess(train.index[-1], validation.index[0])
        self.assertEqual(len(train) + len(validation), 36)


if __name__ == "__main__":
    unittest.main()
