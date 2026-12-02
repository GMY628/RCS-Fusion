import torch
from torch import nn


class SharedTokenEncoder(nn.Module):
    """Appendix K's shared token encoder (Gshr)."""

    def __init__(self, embed_dim=256, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = embed_dim
        self.norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, z):
        return self.fc2(self.activation(self.fc1(self.norm(z))))

    def decompose(self, z):
        shared = self(z)
        return shared, z - shared

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """Load the frozen encoder while preserving gradients to its input."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        encoder = cls(**checkpoint["encoder_config"])
        encoder.load_state_dict(checkpoint["gshr"] if "gshr" in checkpoint else checkpoint["model"])
        return encoder.to(device).eval().requires_grad_(False)


def token_correlation(x, y, eps=1e-6):
    """Compute Eq. (33) across the channels of each token."""
    x = x - x.mean(dim=-1, keepdim=True)
    y = y - y.mean(dim=-1, keepdim=True)
    numerator = (x * y).sum(dim=-1)
    denominator = x.norm(dim=-1) * y.norm(dim=-1) + eps
    return numerator / denominator


def shared_encoder_loss(encoder, z_a, z_b):
    """Apply Eq. (34) to the aligned tokens of matched source pairs."""
    c_a, u_a = encoder.decompose(z_a)
    c_b, u_b = encoder.decompose(z_b)
    shared_cc = token_correlation(c_a, c_b)
    residual_cc_sq = token_correlation(u_a, u_b).square()
    return (1.0 - shared_cc + residual_cc_sq).mean()
