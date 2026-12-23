"""Verify parameter-budget parity, eval prefix masking, and MoE router telemetry."""

import importlib
import pytest
import torch

EXPECTED_PARAMS = {
    "v1_2017_vaswani": 13_156_352,
    "v2_2019_gpt2": 13_285_376,
    "v3a_2021_rope": 13_154_304,
    "v3b_2022_rmsnorm": 13_146_880,
    "v3c_2023_swiglu": 13_171_968,
    "v4a_2024_flash_fused": 13_171_968,
    "v4b_2024_gqa": 13_171_968,
    "v5a_2025_moe": 30_747_904,
    "v5b_2025_mla": 13_172_864,
    "v5c_2025_deepseek_v3": 30_748_800,
    "v6a_2025_qknorm": 13_172_864,
    "v6c_2026_deepseek_qknorm": 30_749_696,
}

DENSE_MODELS = [m for m in EXPECTED_PARAMS if "moe" not in m and "deepseek" not in m]
DECODER_MODELS = [m for m in EXPECTED_PARAMS if m != "v1_2017_vaswani"]


@pytest.mark.parametrize("model_name,expected", list(EXPECTED_PARAMS.items()))
def test_exact_parameter_counts(model_name: str, expected: int):
    mod = importlib.import_module(f"models.{model_name}.model")
    model = mod.build_model(vocab_size=8192, seq_len=512)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == expected, f"{model_name}: expected {expected:,}, got {actual:,}"

    if model_name in DENSE_MODELS:
        rel_err = abs(actual - 13_171_968) / 13_171_968
        assert rel_err <= 0.015, f"{model_name} drifted {rel_err:.2%} from dense parameter budget"


@pytest.mark.parametrize("model_name", DECODER_MODELS)
def test_eval_prefix_masking_contract(model_name: str):
    """In eval(), loss must score strictly on targets[:, eval_prefix_len:] to match v1 Prefix-LM."""
    torch.manual_seed(1)
    mod = importlib.import_module(f"models.{model_name}.model")
    model = mod.build_model(vocab_size=256, seq_len=32)
    model.eval()

    x = torch.randint(0, 256, (2, 32))
    y1 = torch.randint(0, 256, (2, 32))
    y_prefix_changed = y1.clone()
    y_prefix_changed[:, :16] = (y_prefix_changed[:, :16] + 1) % 256
    y_suffix_changed = y1.clone()
    y_suffix_changed[:, 16:] = (y_suffix_changed[:, 16:] + 1) % 256

    with torch.no_grad():
        _, loss_base = model(x, y1, eval_prefix_len=16)
        _, loss_prefix = model(x, y_prefix_changed, eval_prefix_len=16)
        _, loss_suffix = model(x, y_suffix_changed, eval_prefix_len=16)

    assert abs(loss_base.item() - loss_prefix.item()) < 1e-7
    assert abs(loss_base.item() - loss_suffix.item()) > 1e-4


def test_v5c_router_telemetry_contract():
    """DeepSeek-V3 Mini must accumulate and reset valid router load-balance telemetry."""
    torch.manual_seed(2)
    mod = importlib.import_module("models.v5c_2025_deepseek_v3.model")
    model = mod.build_model(vocab_size=256, seq_len=32)
    model.train()

    x = torch.randint(0, 256, (4, 32))
    y = torch.randint(0, 256, (4, 32))
    _, loss = model(x, y)
    assert torch.isfinite(loss)

    stats = model.get_router_stats(reset=True)
    assert stats is not None
    assert stats["ideal_load_pct"] == 12.5
    assert 0.0 < stats["norm_entropy"] <= 1.0
    assert abs(sum(stats["global_expert_pct"]) - 100.0) < 0.2
    # Calling again immediately after reset returns None until next train step
    assert model.get_router_stats(reset=False) is None

def test_model_summary_inspector_covers_all_models():
    """Ensure scripts/model_summary.py inspects all 11 architectures cleanly."""
    from scripts.model_summary import MODELS, inspect_model

    rows = [inspect_model(name, desc, seq_len=512) for name, desc in MODELS]
    assert len(rows) == 12
    by_name = {r["model"]: r for r in rows}
    assert by_name["v4b_2024_gqa"]["kv_compression_vs_mha"] == 4.0
    assert by_name["v5b_2025_mla"]["kv_compression_vs_mha"] == 6.4
    assert by_name["v5c_2025_deepseek_v3"]["active_params"] == 13_201_536
