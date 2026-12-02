import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from net import Restormer_Decoder, Restormer_Encoder


class FusionNet(nn.Module):
    """The original dual-encoder Restormer fusion network."""

    def __init__(self, width=64, depth=4):
        super().__init__()
        if width < 8 or width % 8 or depth < 1:
            raise ValueError("Use a positive depth and a width divisible by 8.")
        self.config = {"backbone": "transformer", "width": width, "depth": depth}
        blocks = (depth, depth)
        self.encoder_a = Restormer_Encoder(dim=width, num_blocks=blocks)
        self.encoder_b = Restormer_Encoder(dim=width, num_blocks=blocks)
        self.decoder = Restormer_Decoder(dim=width, num_blocks=blocks)

    def forward(self, a, b):
        if self.training and a.is_cuda and torch.is_grad_enabled():
            a_features = checkpoint(self.encoder_a, a, use_reentrant=False)
            b_features = checkpoint(self.encoder_b, b, use_reentrant=False)
            fused, _ = checkpoint(self.decoder, b, a_features, b_features, use_reentrant=False)
        else:
            fused, _ = self.decoder(b, self.encoder_a(a), self.encoder_b(b))
        return fused

    @classmethod
    def from_checkpoint(cls, checkpoint, device):
        if "fusion" in checkpoint:
            config = checkpoint["fusion_config"]
            weights = checkpoint["fusion"]
            if config["backbone"] != "transformer" or "encoder_a.0.weight" in weights:
                raise ValueError("This release loads original Restormer checkpoints only.")
            model = cls(width=config["width"], depth=config["depth"])
            model.load_state_dict(weights)
        else:
            model = cls()
            model.encoder_a.load_state_dict(checkpoint["EncoderIR"])
            model.encoder_b.load_state_dict(checkpoint["EncoderVIS"])
            model.decoder.load_state_dict(checkpoint["Decoder"])
        return model.to(device)
