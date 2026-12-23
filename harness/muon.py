import math
import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Quintic Newton-Schulz iteration to orthogonalize 2D gradient momentum matrices
    (Jordan et al., 2024; Moonlight / Kimi K2).
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Run in fp32 on CPU / bf16 or fp16 on CUDA; fp32 is fast for 256x688 matrices and avoids fp16 overflow
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonWithAuxAdam(Optimizer):
    """
    Single Optimizer subclass combining:
    - Muon (Nesterov momentum + Newton-Schulz orthogonalization) for 2D hidden weights
    - AdamW for embeddings, lm_head, and 1D norms/biases
    Works seamlessly with torch.amp.GradScaler, clip_grad_norm_, and checkpoint save/load.
    """

    def __init__(self, param_groups: list[dict]):
        defaults = dict(
            lr=6e-4,
            weight_decay=0.1,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            betas=(0.9, 0.95),
            eps=1e-8,
            use_muon=False,
            lr_scale=1.0,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]

            if group["use_muon"]:
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = g.add(buf, alpha=momentum) if nesterov else buf
                    ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Moonlight / Kimi K2 RMS-matched rectangular scaling
                    rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_muon_optimizer(
    model: torch.nn.Module,
    adam_lr: float = 6e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
) -> MuonWithAuxAdam:
    """Split parameters into Muon (2D hidden weights) and AdamW (embeddings, lm_head, 1D)."""
    muon_params = []
    adam_decay = []
    adam_no_decay = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = ("emb" in name) or ("lm_head" in name) or ("router" in name)
        if p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    lr_ratio = muon_lr / max(adam_lr, 1e-12)
    param_groups = [
        {
            "params": muon_params,
            "lr": muon_lr,
            "weight_decay": weight_decay,
            "use_muon": True,
            "lr_scale": lr_ratio,
        },
        {
            "params": adam_decay,
            "lr": adam_lr,
            "weight_decay": weight_decay,
            "use_muon": False,
            "lr_scale": 1.0,
        },
        {
            "params": adam_no_decay,
            "lr": adam_lr,
            "weight_decay": 0.0,
            "use_muon": False,
            "lr_scale": 1.0,
        },
    ]
    return MuonWithAuxAdam(param_groups)
