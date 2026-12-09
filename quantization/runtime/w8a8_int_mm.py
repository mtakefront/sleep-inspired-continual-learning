"""
W8A8 INT8 linear layer for compressed-tensors "int-quantized" W8A8 checkpoints (quantize_w8a8.py),
run with torch._int_mm (INT8 x INT8 -> INT32) instead of compressed-tensors' dequantize-to-BF16 path.

Activations follow the checkpoint's compressed-tensors rules (dynamic, symmetric, per token):
per-token min/max clamped to include 0, scale = max(|min|, |max|) / 127.5 computed in the
activation dtype (BF16), zero scale -> eps of that dtype, x / scale in BF16, clamp to
[-128, 127], torch.round. Weights are the saved INT8 values with their saved BF16
per-output-channel scales.

torch._int_mm needs more than 16 rows. Inputs with fewer rows (batch-1 decoding has M = 1)
are padded with zero INT8 rows; the padded output rows are discarded.
"""

import torch
import torch.nn as nn

INT_MM_MIN_ROWS = 17


def quantize_per_token(x):
    """x [M, K] (BF16) -> x_q INT8 [M, K], scale [M, 1] in x.dtype (compressed-tensors' rules)."""
    mn = torch.clamp(x.amin(dim=-1, keepdim=True), max=0)
    mx = torch.clamp(x.amax(dim=-1, keepdim=True), min=0)
    # Python scalar, not a new CUDA tensor: avoids a host-to-device copy + stream sync per call.
    # Bit-identical: 127.5 is exact in BF16 and the division is computed in float either way.
    s = torch.maximum(mn.abs(), mx.abs()) / 127.5
    s = torch.where(s == 0, torch.finfo(x.dtype).eps, s)
    x_q = torch.round(torch.clamp(x / s, -128, 127)).to(torch.int8)
    return x_q, s


def int_mm_padded(x_q, w_q_t):
    """INT32 [M, N] = x_q [M, K] @ w_q_t [K, N] with torch._int_mm; pads M up to 17 with zero rows."""
    m = x_q.shape[0]
    pad = max(0, INT_MM_MIN_ROWS - m)
    if pad:
        x_q = torch.cat([x_q, x_q.new_zeros(pad, x_q.shape[1])])
    acc = torch._int_mm(x_q, w_q_t)
    return (acc[:m] if pad else acc), pad


class W8A8Linear(nn.Module):
    """Drop-in for a bias-free nn.Linear, holding the checkpoint's INT8 weight and BF16 scales."""

    def __init__(self, weight_q, weight_scale, name=""):
        super().__init__()
        if weight_q.dtype != torch.int8 or weight_q.dim() != 2:
            raise ValueError(f"{name}: expected a 2-D INT8 weight, got {weight_q.dtype} {tuple(weight_q.shape)}")
        self.name = name
        self.out_features, self.in_features = weight_q.shape
        self.weight = nn.Parameter(weight_q, requires_grad=False)             # INT8 [N, K], as saved
        self.weight_scale = nn.Parameter(weight_scale, requires_grad=False)   # BF16 [N, 1], as saved
        self.register_buffer("scale_row", weight_scale.float().t().contiguous(), persistent=False)
        self.fallback = None
        if self.in_features % 8 or self.out_features % 8:
            self.fallback = "torch._int_mm needs in_features and out_features divisible by 8"
        self.reset_stats()

    def reset_stats(self):
        self.stats = {"calls": 0, "int_mm_calls": 0, "bf16_fallback_calls": 0, "padded_calls": 0,
                      "padded_rows": 0, "real_rows": 0, "io": set()}

    def forward(self, x):
        st = self.stats
        st["calls"] += 1
        if self.fallback:
            st["bf16_fallback_calls"] += 1
            w = (self.weight.float() * self.weight_scale.float()).to(x.dtype)
            return torch.nn.functional.linear(x, w)
        lead = x.shape[:-1]
        x_q, s_x = quantize_per_token(x.reshape(-1, self.in_features))
        acc, pad = int_mm_padded(x_q, self.weight.t())
        st["int_mm_calls"] += 1
        st["real_rows"] += x_q.shape[0]
        if pad:
            st["padded_calls"] += 1
            st["padded_rows"] += pad
        st["io"].add((str(x_q.dtype), str(self.weight.dtype), str(acc.dtype), str(s_x.dtype)))
        y = (acc.float() * s_x.float() * self.scale_row).to(x.dtype)
        return y.reshape(*lead, self.out_features)
