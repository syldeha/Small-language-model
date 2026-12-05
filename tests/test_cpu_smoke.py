import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data.dataset import MemTokenDataset
from model.Qwen3 import Qwen3Model
from model.utils import calc_loss_batch


class PretrainingCPUSmokeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(42)
        self.context_length = 16
        self.batch_size = 2
        self.device = torch.device("cpu")

    def make_model(self):
        return Qwen3Model(
            {
                "vocab_size": 64,
                "emb_dim": 32,
                "n_heads": 4,
                "n_layers": 2,
                "hidden_dim": 64,
                "head_dim": 8,
                "qk_norm": True,
                "n_kv_groups": 2,
                "rope_base": 1_000_000,
                "dtype": torch.float32,
                "context_length": self.context_length,
            }
        )

    def sample_batch(self, tokens):
        with tempfile.TemporaryDirectory() as directory:
            token_file = Path(directory) / "tokens.bin"
            tokens.astype(np.uint16).tofile(token_file)
            dataset = MemTokenDataset(token_file, self.context_length, self.batch_size)
            samples = iter(dataset)
            try:
                return next(samples)
            finally:
                samples.close()

    def test_token_windows_are_shifted(self):
        inputs, targets = self.sample_batch(np.arange(64))
        self.assertEqual(inputs.shape, (self.batch_size, self.context_length))
        self.assertEqual(inputs.dtype, torch.long)
        torch.testing.assert_close(targets, inputs + 1)

    def test_future_tokens_do_not_change_prefix_logits(self):
        model = self.make_model().eval()
        tokens = torch.arange(self.context_length).unsqueeze(0)
        changed_tokens = tokens.clone()
        prefix_length = self.context_length // 2
        changed_tokens[:, prefix_length:] += self.context_length

        with torch.no_grad():
            original_logits = model(tokens)
            changed_logits = model(changed_tokens)

        torch.testing.assert_close(
            original_logits[:, :prefix_length],
            changed_logits[:, :prefix_length],
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertFalse(
            torch.allclose(original_logits[:, prefix_length:], changed_logits[:, prefix_length:])
        )

    def test_tiny_model_can_overfit_one_batch(self):
        model = self.make_model()
        inputs, targets = self.sample_batch(np.tile(np.arange(16), 8))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        with torch.no_grad():
            initial_loss = calc_loss_batch(inputs, targets, model, self.device).item()

        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            loss = calc_loss_batch(inputs, targets, model, self.device)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
            optimizer.step()

        with torch.no_grad():
            final_loss = calc_loss_batch(inputs, targets, model, self.device).item()
        print(f"Fixed-batch loss after 30 updates: {initial_loss:.4f} to {final_loss:.4f} nats/token")
        self.assertLess(final_loss, initial_loss / 4)
