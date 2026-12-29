"""Tests for the data, the network, the loss and the training code.

Run from the project folder:
    python -m unittest -v tests.test_project

They take about a minute on a CPU. No GPU is needed.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
np.ones((300, 300)) @ np.ones((300, 300))   # use NumPy's math library before torch (Windows OpenMP clash)
import torch

from data.dataloader import (steering_matrix, generate_snapshots, generate_batch, to_tensors,
                             snapshots_to_features, SnapshotDataset, MAX_SOURCES)
from models.network import AoANet, select_head
from training.utils import (Config, build_model, count_parameters, compute_loss, source_mask,
                            squared_errors_sorted, squared_errors_closest, evaluate,
                            save_checkpoint, load_checkpoint)
from training.trainer import train

M = 20                      # antennas
FOV = (-25.0, 25.0)
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "model.pt")


class TestData(unittest.TestCase):
    """The generator must follow the analytic ULA signal model."""

    def test_steering_matches_analytic_formula(self):
        angles = np.array([-25.0, -3.3, 0.0, 12.7, 25.0])
        ours = steering_matrix(M, angles[None, :])[0]          # (M, 5)
        expected = np.exp(-1j * np.pi * np.arange(M).reshape(-1, 1)
                          * np.sin(np.deg2rad(angles)))
        np.testing.assert_allclose(ours, expected, atol=1e-12)
        # every steering entry has unit magnitude
        np.testing.assert_allclose(np.abs(ours), 1.0, atol=1e-12)

    def test_steering_at_zero_degrees_is_all_ones(self):
        a = steering_matrix(M, np.zeros((1, 1)))[0, :, 0]
        np.testing.assert_allclose(a, np.ones(M), atol=1e-12)

    def test_power_matches_signal_model(self):
        # mean power per antenna should be K * gamma + 1 (sources + noise)
        k, snr = 2, 10.0
        gamma = 10 ** (snr / 10)
        rng = np.random.default_rng(0)
        y, _ = generate_snapshots(rng, 20000, k, M, np.full(20000, snr), FOV)
        ours = np.mean(np.abs(y) ** 2)
        expected = k * gamma + 1
        self.assertAlmostEqual(ours / expected, 1.0, delta=0.03)

    def test_paper_amplitudes_power(self):
        # paper amplitudes U[0.5, 1.5] have E[a^2] = 1 + 1/12
        k, snr = 3, 20.0
        rng = np.random.default_rng(1)
        y, _ = generate_snapshots(rng, 20000, k, M, np.full(20000, snr), FOV, paper_amplitudes=True)
        expected = k * (1 + 1 / 12) * 10 ** (snr / 10) + 1
        self.assertAlmostEqual(np.mean(np.abs(y) ** 2) / expected, 1.0, delta=0.03)

    def test_batch_shapes_and_labels(self):
        rng = np.random.default_rng(2)
        x, k_idx, angles, snr = generate_batch(rng, 4000, M, (0.0, 40.0), FOV)
        self.assertEqual(x.shape, (4000, 2 * M + 1))
        self.assertEqual(angles.shape, (4000, MAX_SOURCES))
        self.assertTrue(np.all((k_idx >= 0) & (k_idx < MAX_SOURCES)))
        self.assertEqual(set(np.unique(k_idx)), {0, 1, 2, 3})          # all 4 classes appear
        self.assertTrue(np.all((snr >= 0) & (snr <= 40)))
        self.assertTrue(np.all(np.isfinite(x)))
        for i in range(200):
            k = k_idx[i] + 1
            real = angles[i, :k]
            self.assertTrue(np.all(np.diff(real) >= 0), "angles must be sorted")
            self.assertTrue(np.all(np.abs(real) <= 1), "angles must be scaled to [-1, 1]")
            self.assertTrue(np.all(angles[i, k:] == 0), "padding must be zero")

    def test_features_are_normalised(self):
        rng = np.random.default_rng(3)
        y, _ = generate_snapshots(rng, 100, 2, M, np.full(100, 30.0), FOV)
        x = snapshots_to_features(y)
        power = np.mean(x[:, :M] ** 2 + x[:, M:2 * M] ** 2, axis=1)   # real^2 + imag^2
        np.testing.assert_allclose(power, 1.0, rtol=1e-5)

    def test_same_seed_gives_same_data(self):
        a = generate_batch(np.random.default_rng(5), 64, M, (0.0, 40.0), FOV)
        b = generate_batch(np.random.default_rng(5), 64, M, (0.0, 40.0), FOV)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)



class TestNetwork(unittest.TestCase):

    def test_parameter_count(self):
        self.assertEqual(count_parameters(AoANet(m_elems=M)), 3_341_134)

    def test_output_shapes_and_unused_outputs_are_zero(self):
        model = AoANet(m_elems=M).eval()
        logits, angles = model(torch.randn(8, 2 * M + 1))
        self.assertEqual(tuple(logits.shape), (8, 4))
        self.assertEqual(tuple(angles.shape), (8, 4, 4))
        for k in range(1, 5):                               # head k only fills k values
            self.assertTrue(torch.all(angles[:, k - 1, k:] == 0))

    def test_predict(self):
        model = AoANet(m_elems=M)
        k_hat, est = model.predict(torch.randn(16, 2 * M + 1), half_fov=25.0)
        self.assertTrue(torch.all((k_hat >= 1) & (k_hat <= 4)))
        self.assertEqual(tuple(est.shape), (16, 4))

    def test_select_head(self):
        angles = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)
        out = select_head(angles, torch.tensor([0, 3]))
        torch.testing.assert_close(out, torch.stack([angles[0, 0], angles[1, 3]]))


class TestLossAndMetrics(unittest.TestCase):

    def test_source_mask(self):
        mask = source_mask(torch.tensor([0, 1, 3]))
        torch.testing.assert_close(mask, torch.tensor([[1., 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]]))

    def test_perfect_angles_give_zero_mse(self):
        k_idx = torch.tensor([1, 2])
        target = torch.tensor([[-0.5, 0.3, 0, 0], [-0.2, 0.1, 0.9, 0]])
        angles = torch.zeros(2, 4, 4)
        angles[0, 1, :2] = target[0, :2]
        angles[1, 2, :3] = target[1, :3]
        angles[0, 3] = 5.0                                  # other heads must be ignored
        logits = torch.zeros(2, 4)
        for loss_type in ("sorted", "closest"):
            _, _, mse = compute_loss(logits, angles, k_idx, target, 10.0, loss_type)
            self.assertAlmostEqual(mse.item(), 0.0, places=6)

    def test_loss_is_ce_plus_weighted_mse(self):
        torch.manual_seed(0)
        logits, angles = torch.randn(32, 4), torch.randn(32, 4, 4)
        k_idx, target = torch.randint(0, 4, (32,)), torch.rand(32, 4)
        loss, ce, mse = compute_loss(logits, angles, k_idx, target, 10.0)
        self.assertAlmostEqual(loss.item(), ce.item() + 10.0 * mse.item(), places=5)

    def test_closest_error_never_larger_than_sorted(self):
        # every true angle is compared with its closest guess, so the error can only be smaller
        torch.manual_seed(1)
        pred, true = torch.randn(500, 4) * 20, torch.sort(torch.randn(500, 4) * 20, dim=1).values
        for k in range(1, 5):
            closest = squared_errors_closest(pred, true, k)
            sorted_ = squared_errors_sorted(pred, true, k)
            self.assertTrue(torch.all(closest <= sorted_ + 1e-6))


class TestTraining(unittest.TestCase):

    def test_short_training_lowers_the_loss(self):
        # a small network for 400 steps (a few seconds): it must already learn something
        cfg = Config(hidden=(128, 128), steps=400, batch_size=256, eval_every=100, val_size=1000,
                     warmup_steps=10, angle_weight=10.0, device="cpu")
        model, history = train(cfg, log=lambda s: None)
        self.assertEqual(len(history), 4)
        self.assertLess(history[-1]["val_loss"], history[0]["val_loss"])
        self.assertGreater(history[-1]["val_acc"], 0.35)    # clearly better than guessing (0.25)

    def test_save_and_load_give_the_same_model(self):
        cfg = Config(hidden=(32, 32), device="cpu")
        model = build_model(cfg).eval()
        x = torch.randn(10, 2 * M + 1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            save_checkpoint(path, model, cfg, history=[], results={})
            loaded, cfg2, _, _ = load_checkpoint(path)
        self.assertEqual(cfg2.hidden, cfg.hidden)
        for a, b in zip(model(x), loaded(x)):
            torch.testing.assert_close(a, b)


@unittest.skipUnless(os.path.exists(MODEL_PATH), "checkpoints/model.pt not found")
class TestFinalModel(unittest.TestCase):
    """The saved final model must load and still give its reported quality."""

    def test_final_model_quality(self):
        model, cfg, history, results = load_checkpoint(MODEL_PATH)
        self.assertEqual(count_parameters(model), 3_341_134)
        r = evaluate(model, cfg, snrs=[40], n_per_point=1000, seed=7)
        self.assertGreater(r["accuracy"][0], 0.85)          # reported: 88.4 %
        self.assertLess(r["rmse_sorted"][1][0], 0.5)        # reported: 0.12 degrees for 1 source


if __name__ == "__main__":
    unittest.main(verbosity=2)
