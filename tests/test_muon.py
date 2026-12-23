"""Verify Newton-Schulz orthogonalization, parameter routing, and optimization step for Muon."""

import torch

from harness.muon import build_muon_optimizer, zeropower_via_newtonschulz5
from models.v6a_2025_qknorm.model import build_model


def test_newton_schulz_orthogonalizes_and_improves_conditioning():
    torch.manual_seed(0)
    # Build an ill-conditioned 64x128 gradient matrix (condition number ~100)
    u, _ = torch.linalg.qr(torch.randn(64, 64))
    v, _ = torch.linalg.qr(torch.randn(128, 64))
    s = torch.logspace(0.0, -2.0, 64)
    g = u @ torch.diag(s) @ v.T

    g_sv = torch.linalg.svdvals(g)
    x = zeropower_via_newtonschulz5(g, steps=5)
    x_sv = torch.linalg.svdvals(x)

    assert x.shape == g.shape
    assert torch.isfinite(x).all()
    assert 0.70 <= x_sv.median().item() <= 1.15
    assert x_sv.max().item() <= 1.30
    assert (x_sv.max() / x_sv.min()).item() < (g_sv.max() / g_sv.min()).item() * 0.25

    # Also verify transposed orientation (tall matrix)
    x_tall = zeropower_via_newtonschulz5(g.T, steps=5)
    assert x_tall.shape == g.T.shape
    assert torch.allclose(x_tall, x.T, atol=1e-5)


def test_muon_param_routing_and_step():
    torch.manual_seed(7)
    model = build_model(vocab_size=256, seq_len=32)
    opt = build_muon_optimizer(model, adam_lr=6e-4, muon_lr=0.02, weight_decay=0.1)

    muon_ids = {id(p) for pg in opt.param_groups if pg["use_muon"] for p in pg["params"]}
    adam_ids = {id(p) for pg in opt.param_groups if not pg["use_muon"] for p in pg["params"]}

    # Disjoint partition covering every unique trainable parameter
    assert muon_ids.isdisjoint(adam_ids)
    all_unique = {id(p) for p in model.parameters() if p.requires_grad}
    assert muon_ids | adam_ids == all_unique

    # Embeddings, lm_head, and 1D norms must never be routed to Muon
    assert id(model.tok_emb.weight) in adam_ids
    assert id(model.lm_head.weight) in adam_ids
    for name, p in model.named_parameters():
        if p.ndim < 2 or "emb" in name or "lm_head" in name:
            assert id(p) not in muon_ids, f"{name} erroneously routed to Muon"
        else:
            assert id(p) in muon_ids, f"2D hidden weight {name} missing from Muon"

    # Full forward/backward/step check
    before = model.blocks[0].attn.c_attn.weight.detach().clone()
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    _, loss = model(x, y)
    loss.backward()
    opt.step()

    after = model.blocks[0].attn.c_attn.weight.detach()
    assert torch.isfinite(after).all()
    assert (after - before).abs().max().item() > 1e-5

def test_muon_keeps_moe_router_in_aux_adam():
    from models.v6c_2026_deepseek_qknorm.model import build_model as build_v6c

    model = build_v6c(vocab_size=256, seq_len=32)
    opt = build_muon_optimizer(model, adam_lr=6e-4, muon_lr=0.02, weight_decay=0.1)
    muon_ids = {id(p) for pg in opt.param_groups if pg["use_muon"] for p in pg["params"]}
    for name, p in model.named_parameters():
        if "router" in name:
            assert id(p) not in muon_ids, f"MoE router {name} must stay in AuxAdam"
