"""Prove zero future-token leakage across every decoder-only architecture (v2-v6a)."""

import importlib
import pytest
import torch

DECODER_MODELS = [
    "v2_2019_gpt2",
    "v3a_2021_rope",
    "v3b_2022_rmsnorm",
    "v3c_2023_swiglu",
    "v4a_2024_flash_fused",
    "v4b_2024_gqa",
    "v5a_2025_moe",
    "v5b_2025_mla",
    "v5c_2025_deepseek_v3",
    "v6a_2025_qknorm",
    "v6c_2026_deepseek_qknorm",
]


@pytest.mark.parametrize("model_name", DECODER_MODELS)
def test_strict_causal_invariance(model_name: str):
    """Perturbing tokens at t >= cut must have zero effect on logits at t < cut."""
    torch.manual_seed(0)
    mod = importlib.import_module(f"models.{model_name}.model")
    model = mod.build_model(vocab_size=256, seq_len=32)
    model.eval()

    x1 = torch.randint(0, 256, (2, 32))
    x2 = x1.clone()
    cut = 16
    x2[:, cut:] = (x2[:, cut:] + 13) % 256

    with torch.no_grad():
        logits1, loss1 = model(x1)
        logits2, loss2 = model(x2)

    assert loss1 is None and loss2 is None
    assert logits1.shape == (2, 32, 256)
    assert torch.isfinite(logits1).all()

    max_prefix_diff = (logits1[:, :cut, :] - logits2[:, :cut, :]).abs().max().item()
    assert max_prefix_diff < 1e-5, f"{model_name} leaked future tokens: max diff {max_prefix_diff:.2e}"

    max_suffix_diff = (logits1[:, cut:, :] - logits2[:, cut:, :]).abs().max().item()
    assert max_suffix_diff > 1e-4, f"{model_name} suffix logits did not respond to input perturbation"
