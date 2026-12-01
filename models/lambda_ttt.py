"""Channel-wise shaping of the TTT inner loss; original forward stays intact."""
import torch
from torch import nn
from torch.nn import functional as F

from .ttt_block import TTT


class LambdaTTT(TTT):
    def __init__(self, original, lambda_max=1.0, swiglu=True, conv=True,
                 centered=False, use_bias=False, use_lambda=True, b_max=None):
        # Reuse the loaded modules and weights without initializing a new model.
        nn.Module.__init__(self)
        self.dim = original.dim
        self.num_heads = original.num_heads
        self.scale = original.scale
        self.qkv, self.proj = original.qkv, original.proj
        self.w1, self.w2, self.w3 = original.w1, original.w2, original.w3
        self.lambda_max = lambda_max
        self.centered = centered
        self.use_bias = use_bias
        self.use_lambda = use_lambda
        self.b_max = b_max

        head_dim = self.dim // self.num_heads
        self.register_parameter("theta_swiglu", nn.Parameter(self.w1.new_zeros(
            1, self.num_heads, 1, head_dim)) if (swiglu and use_lambda) else None)
        self.register_parameter("theta_conv", nn.Parameter(self.w3.new_zeros(
            1, head_dim, 1, 1)) if (conv and use_lambda) else None)
        self.register_parameter("b_swiglu", nn.Parameter(self.w1.new_zeros(
            1, self.num_heads, 1, head_dim)) if (swiglu and use_bias) else None)
        self.register_parameter("b_conv", nn.Parameter(self.w3.new_zeros(
            1, head_dim, 1, 1)) if (conv and use_bias) else None)

    def _effective_bias(self, parameter):
        return self.b_max * parameter.tanh() if self.b_max is not None else parameter

    def inner_train_simplified_swiglu(self, k, v, w1, w2, lr=1.0):
        if self.theta_swiglu is None and self.b_swiglu is None:
            return super().inner_train_simplified_swiglu(k, v, w1, w2, lr)

        z1 = k @ w1
        z2 = k @ w2
        sig = F.sigmoid(z2)
        a = z2 * sig

        # d[-v_hat*(v+b) + 0.5*lambda*u^2] / d(v_hat), u = v_hat or v_hat - mean_t(v_hat).
        if self.theta_swiglu is not None:
            v_hat = z1 * a
            lam = self.lambda_max * self.theta_swiglu.tanh()
            target = v_hat - v_hat.mean(dim=2, keepdim=True) if self.centered else v_hat
            residual = lam * target - v
        else:
            residual = -v
        if self.b_swiglu is not None:
            residual = residual - self._effective_bias(self.b_swiglu)
        e = residual / float(v.shape[2]) * self.scale
        g1 = k.transpose(-2, -1) @ (e * a)
        g2 = k.transpose(-2, -1) @ (e * z1 * (sig * (1.0 + z2 * (1.0 - sig))))

        g1 = g1 / (g1.norm(dim=-2, keepdim=True) + 1.0)
        g2 = g2 / (g2.norm(dim=-2, keepdim=True) + 1.0)
        return w1 - lr * g1, w2 - lr * g2

    def inner_train_3x3dwc(self, k, v, w, lr=1.0, implementation="prod"):
        if self.theta_conv is None and self.b_conv is None:
            return super().inner_train_3x3dwc(k, v, w, lr, implementation)

        B, C, H, W = k.shape
        if self.theta_conv is not None:
            v_hat = F.conv2d(k, w, padding=1, groups=C)
            lam = self.lambda_max * self.theta_conv.tanh()
            target = v_hat - v_hat.mean(dim=(-2, -1), keepdim=True) if self.centered else v_hat
            residual = lam * target - v
        else:
            residual = -v
        if self.b_conv is not None:
            residual = residual - self._effective_bias(self.b_conv)
        e = residual / float(H * W) * self.scale

        if implementation == "conv":
            g = F.conv2d(k.reshape(1, B * C, H, W),
                         e.reshape(B * C, 1, H, W), padding=1, groups=B * C)
            g = g.transpose(0, 1)
        elif implementation == "prod":
            k = F.pad(k, (1, 1, 1, 1))
            outs = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ys, xs = 1 + dy, 1 + dx
                    outs.append((k[:, :, ys:ys + H, xs:xs + W] * e).sum(dim=(-2, -1)))
            g = torch.stack(outs, dim=-1).reshape(B * C, 1, 3, 3)
        else:
            raise NotImplementedError(implementation)

        g = g / (g.norm(dim=[-2, -1], keepdim=True) + 1.0)
        return w.repeat(B, 1, 1, 1) - lr * g


class QKBiasTTT(TTT):
    """Per-channel additive bias on q, k, or pre-proj output o; original inner rule stays intact."""
    def __init__(self, original, target, swiglu=True, conv=True, b_max=None):
        if target not in ("q", "k", "o"):
            raise ValueError("target must be 'q', 'k', or 'o'")
        nn.Module.__init__(self)
        self.dim = original.dim
        self.num_heads = original.num_heads
        self.scale = original.scale
        self.qkv, self.proj = original.qkv, original.proj
        self.w1, self.w2, self.w3 = original.w1, original.w2, original.w3
        self.target = target
        self.b_max = b_max

        head_dim = self.dim // self.num_heads
        self.register_parameter("b_swiglu", nn.Parameter(self.w1.new_zeros(
            1, self.num_heads, 1, head_dim)) if swiglu else None)
        self.register_parameter("b_conv", nn.Parameter(self.w3.new_zeros(
            1, head_dim, 1, 1)) if conv else None)

    def _effective_bias(self, parameter):
        return self.b_max * parameter.tanh() if self.b_max is not None else parameter

    def forward(self, x, h, w, rope=None):
        b, n, c = x.shape
        d = c // self.num_heads

        q1, k1, v1, q2, k2, v2 = torch.split(self.qkv(x), [c, c, c, d, d, d], dim=-1)
        if self.target == "q" and self.b_swiglu is not None:
            q1 = q1 + self._effective_bias(self.b_swiglu).reshape(1, 1, c)
        if self.target == "k" and self.b_swiglu is not None:
            k1 = k1 + self._effective_bias(self.b_swiglu).reshape(1, 1, c)
        if rope is not None:
            q1 = rope(q1.reshape(b, h, w, c)).reshape(b, n, self.num_heads, d).transpose(1, 2)
            k1 = rope(k1.reshape(b, h, w, c)).reshape(b, n, self.num_heads, d).transpose(1, 2)
        else:
            q1 = q1.reshape(b, n, self.num_heads, d).transpose(1, 2)
            k1 = k1.reshape(b, n, self.num_heads, d).transpose(1, 2)
        v1 = v1.reshape(b, n, self.num_heads, d).transpose(1, 2)
        q2 = q2.reshape(b, h, w, d).permute(0, 3, 1, 2)
        k2 = k2.reshape(b, h, w, d).permute(0, 3, 1, 2)
        v2 = v2.reshape(b, h, w, d).permute(0, 3, 1, 2)
        if self.target == "q" and self.b_conv is not None:
            q2 = q2 + self._effective_bias(self.b_conv)
        if self.target == "k" and self.b_conv is not None:
            k2 = k2 + self._effective_bias(self.b_conv)

        w1, w2 = self.inner_train_simplified_swiglu(k1, v1, self.w1, self.w2)
        w3 = self.inner_train_3x3dwc(k2, v2, self.w3, implementation="prod")

        x1 = (q1 @ w1) * F.silu(q1 @ w2)
        x1 = x1.transpose(1, 2).reshape(b, n, c)
        x2 = F.conv2d(q2.reshape(1, b * d, h, w), w3, padding=1, groups=b * d)
        x2 = x2.reshape(b, d, n).transpose(1, 2)

        if self.target == "o" and self.b_swiglu is not None:
            x1 = x1 + self._effective_bias(self.b_swiglu).reshape(1, 1, c)
        if self.target == "o" and self.b_conv is not None:
            x2 = x2 + self._effective_bias(self.b_conv).reshape(1, 1, d)

        x = torch.cat([x1, x2], dim=-1)
        x = self.proj(x)
        return x
