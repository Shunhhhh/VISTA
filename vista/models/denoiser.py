"""Load a frozen backbone and denoise both Bayer views in the stabilized domain."""

import torch
from torch import nn

from ..bayer import merge_views, split_views
from .drunet import DRUNet
from .ffdnet import FFDNet
from .vst import f_GAT, f_GAT_inv


class RawDenoiser(nn.Module):
    """Apply one frozen Gaussian denoiser to both stabilized green-channel views."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, packed, alpha, sigma2):
        def denoise_view(view):
            stabilized = f_GAT(view, alpha, sigma2)
            clean = self.backbone(stabilized, sigma=1.0, norm_equiv=True)
            return f_GAT_inv(clean, alpha, sigma2)

        first, second = split_views(packed)
        return merge_views(denoise_view(first), denoise_view(second))


def load_denoiser(name, checkpoint, device, channels=(64, 128, 256, 512), blocks=4):
    if name == "drunet":
        backbone = DRUNet(in_nc=3, nc=tuple(channels), nb=blocks)
    elif name == "ffdnet":
        backbone = FFDNet(color=True)
    else:
        raise ValueError(f"Unknown denoiser: {name}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("params", "state_dict", "model"):
        if key in state:
            state = state[key]
            break
    backbone.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return RawDenoiser(backbone).to(device).eval().requires_grad_(False)
