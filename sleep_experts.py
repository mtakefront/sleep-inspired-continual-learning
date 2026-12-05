"""
Parameter expansion for Stage 1 of "Language Models Need Sleep" (Behrouz et al.,
arXiv 2606.03979, Section 3.2 and Appendix B), applied to a dense Qwen3 model.

Each chosen decoder layer's MLP becomes

    out = MLP(x) + scale * sum_e gate_e(x) * B_e( SiLU( A_e x ) )

  - MLP is the original Qwen3 SwiGLU block. It stays frozen.
  - 5 low-rank experts, each A_e (hidden -> rank) and B_e (rank -> hidden), rank 64
    (Appendix B: "5 MLP blocks with dimension 64").
  - A router (hidden -> num_experts) picks the top-k experts for each token.
  - B starts at zero, so at step 0 the expanded model gives exactly the same outputs
    as the original model.

Switching the experts off (`with experts_off(model):`) gives back the original model.
The training script uses that as the teacher, so teacher and student share one copy
of the 4B weights on the GPU.

Choices the paper does not specify, made here: SiLU between A and B, top-2 routing,
scale = alpha / rank with alpha 128 (Table 5's LoRA alpha), experts in every layer.

Stage 2 (dreaming, Section 3.4) adds two things here, both off unless asked for:
  - `with random_expert(model):` each router also switches on one random extra expert
    per token, on top of its top-k ("random expert selection for dreaming").
  - A plain LoRA on the original MLP's linear layers (`add_probe_lora`), used to test
    each dream on an "isolated instance" of the model: reset it, fine-tune it on one
    dream, measure, reset again. Written here rather than taken from the peft library.
"""

import contextlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankExperts(nn.Module):
    def __init__(self, hidden, num_experts=5, rank=64, top_k=2, alpha=128.0):
        super().__init__()
        self.num_experts, self.top_k, self.scale = num_experts, min(top_k, num_experts), alpha / rank
        self.random_extra = False                                        # Stage 2 dreaming only
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.A = nn.Parameter(torch.empty(num_experts, hidden, rank))
        self.B = nn.Parameter(torch.zeros(num_experts, rank, hidden))   # zero: no change at start
        nn.init.normal_(self.router.weight, std=0.01)                    # small: near-uniform routing
        nn.init.uniform_(self.A, -hidden ** -0.5, hidden ** -0.5)        # same range as LoRA's A

    def forward(self, x):
        xf = x.float()                                      # experts are kept in float32
        probs = self.router(xf).softmax(-1)                 # (..., E)
        if self.top_k < self.num_experts and self.random_extra:
            # top-k plus one random other expert per token, gates renormalized over the chosen set
            _, top_i = probs.topk(self.top_k, dim=-1)
            chosen = torch.zeros_like(probs).scatter(-1, top_i, 1.0)
            noise = torch.rand_like(probs).masked_fill(chosen.bool(), -1.0)
            chosen = chosen.scatter(-1, noise.argmax(-1, keepdim=True), 1.0)
            sel = probs * chosen
            gates = sel / sel.sum(-1, keepdim=True)
        elif self.top_k < self.num_experts:
            top_v, top_i = probs.topk(self.top_k, dim=-1)
            gates = torch.zeros_like(probs).scatter(-1, top_i, top_v / top_v.sum(-1, keepdim=True))
        else:
            gates = probs
        h = F.silu(torch.einsum("...d,edr->...er", xf, self.A))           # (..., E, rank)
        out = torch.einsum("...er,erd->...d", gates.unsqueeze(-1) * h, self.B)
        return (out * self.scale).to(x.dtype)


class ExpandedMLP(nn.Module):
    """The original MLP plus the new experts. `experts_on=False` gives the original MLP."""

    def __init__(self, mlp, experts):
        super().__init__()
        self.mlp, self.experts, self.experts_on = mlp, experts, True

    def forward(self, x):
        out = self.mlp(x)
        return out + self.experts(x) if self.experts_on else out


def _layers(model):
    return model.model.layers                      # Qwen3ForCausalLM -> Qwen3Model -> layers


def add_experts(model, num_experts=5, rank=64, top_k=2, alpha=128.0, layers=None):
    """Freeze every existing weight, add experts to the MLPs, return the new (trainable) params."""
    for p in model.parameters():
        p.requires_grad_(False)
    all_layers = _layers(model)
    layers = list(range(len(all_layers))) if layers is None else list(layers)
    for i in layers:
        layer = all_layers[i]
        if isinstance(layer.mlp, ExpandedMLP):
            raise RuntimeError(f"layer {i} already has experts")
        dev = next(layer.mlp.parameters()).device
        experts = LowRankExperts(model.config.hidden_size, num_experts, rank, top_k, alpha).to(dev)
        layer.mlp = ExpandedMLP(layer.mlp, experts)
    model._sleep_expert_config = dict(num_experts=num_experts, rank=rank, top_k=top_k,
                                      alpha=alpha, layers=layers)
    return expert_parameters(model)


def expert_parameters(model):
    return [p for m in model.modules() if isinstance(m, LowRankExperts) for p in m.parameters()]


def expert_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".mlp.experts." in k}


@contextlib.contextmanager
def experts_off(model):
    """Temporarily run the original model (the teacher)."""
    mods = [m for m in model.modules() if isinstance(m, ExpandedMLP)]
    for m in mods:
        m.experts_on = False
    try:
        yield
    finally:
        for m in mods:
            m.experts_on = True


@contextlib.contextmanager
def random_expert(model):
    """Dreaming: every router also turns on one random extra expert per token."""
    mods = [m for m in model.modules() if isinstance(m, LowRankExperts)]
    for m in mods:
        m.random_extra = True
    try:
        yield
    finally:
        for m in mods:
            m.random_extra = False


# ----------------------------------------------------------------------------
# Probe LoRA for testing dreams (Stage 2)
# ----------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W x + (alpha / rank) * B A x, with W frozen. B = 0 means no change (the reset state)."""

    def __init__(self, base, rank=16, alpha=32.0):
        super().__init__()
        self.base, self.rank, self.scale = base, rank, alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))
        self.reset()

    @torch.no_grad()
    def reset(self, generator=None):
        bound = self.base.in_features ** -0.5
        self.A.copy_(torch.rand(self.A.shape, generator=generator).mul_(2 * bound).sub_(bound))
        self.B.zero_()

    def forward(self, x):
        out = self.base(x)
        delta = (x.float() @ self.A.t()) @ self.B.t()
        return out + (delta * self.scale).to(out.dtype)


PROBE_TARGETS = ("gate_proj", "up_proj", "down_proj")


def add_probe_lora(model, rank=16, alpha=32.0, targets=PROBE_TARGETS):
    """Wrap the original MLP's linear layers with a LoRA (B = 0, so no change yet). Returns its params."""
    for layer in _layers(model):
        mlp = layer.mlp.mlp if isinstance(layer.mlp, ExpandedMLP) else layer.mlp
        for name in targets:
            lin = getattr(mlp, name)
            if isinstance(lin, LoRALinear):
                raise RuntimeError("probe LoRA already added")
            setattr(mlp, name, LoRALinear(lin, rank, alpha))
    params = probe_parameters(model)
    for p in params:
        p.requires_grad_(True)
    return params


def probe_parameters(model):
    return [p for m in model.modules() if isinstance(m, LoRALinear) for p in (m.A, m.B)]


def reset_probe(model, seed=0):
    """Back to the reset state (B = 0): the model is exactly as before the probe was trained."""
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.reset(g)


def set_trainable(params, flag):
    for p in params:
        p.requires_grad_(flag)


def count_expert_params(model):
    return sum(p.numel() for p in expert_parameters(model))


def save_experts(model, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(expert_state_dict(model), out_dir / "experts.pt")
    (out_dir / "expert_config.json").write_text(json.dumps(model._sleep_expert_config, indent=2))


def load_experts(model, exp_dir):
    """Add experts with the saved config to a freshly loaded base model, then load their weights."""
    exp_dir = Path(exp_dir)
    cfg = json.loads((exp_dir / "expert_config.json").read_text())
    add_experts(model, **cfg)
    state = torch.load(exp_dir / "experts.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if ".mlp.experts." in k]
    if missing or unexpected:
        raise RuntimeError(f"expert weights don't match: missing={missing[:3]} unexpected={unexpected[:3]}")
    return cfg
