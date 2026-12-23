"""Verify autoregressive generation in scripts/sample.py across representative decoder eras."""

import importlib
import pytest
import torch

from scripts.sample import generate_tokens


@pytest.mark.parametrize(
    "model_name",
    ["v2_2019_gpt2", "v4a_2024_flash_fused", "v5c_2025_deepseek_v3", "v6a_2025_qknorm"],
)
def test_generate_tokens_shapes_and_determinism(model_name: str):
    torch.manual_seed(0)
    mod = importlib.import_module(f"models.{model_name}.model")
    model = mod.build_model(vocab_size=128, seq_len=32)
    prompt = torch.randint(0, 128, (1, 6))

    # Greedy decoding must be strictly deterministic and produce valid token IDs
    out1 = generate_tokens(model, prompt, max_new_tokens=5, seq_len=32, temperature=0.0)
    out2 = generate_tokens(model, prompt, max_new_tokens=5, seq_len=32, temperature=0.0)
    assert out1.shape == (1, 11)
    assert torch.equal(out1, out2)
    assert int(out1.min()) >= 0 and int(out1.max()) < 128

    # Stochastic top-k + top-p decoding must run cleanly and honor max_new_tokens
    torch.manual_seed(123)
    out_stoch = generate_tokens(
        model, prompt, max_new_tokens=4, seq_len=32, temperature=0.9, top_k=16, top_p=0.9
    )
    assert out_stoch.shape == (1, 10)
    assert int(out_stoch.min()) >= 0 and int(out_stoch.max()) < 128
