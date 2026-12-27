"""Frozen 3D CT encoders with a small trainable head (TN3, method B).

Both candidates see the same 1.5 mm isotropic volume in (z, y, x) order of an LPS image, which is
CT-FM's "SPL" orientation and the array order VoxelFM's own NIfTI loader produces. Only the input
scaling differs, as each model card states.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from torch import nn

from lungvfm.schemas import ModelInfo

SPACING_MM = 1.5
PATCH = 112  # divisible by 16 (CT-FM) and by 14 (VoxelFM)
PAD_HU = -1024.0
IGNORE = 2

CT_FM = {
    "repo": "project-lighter/ct_fm_feature_extractor",
    "revision": "527b0d1c262b433396c85ff2de84c427b26945a1",
    "file": "model.safetensors",
}
VOXELFM = {
    "repo": "rmaguado/VoxelFM",
    "revision": "7a58beab42c0ba213f40b9dbcaae43d3488416dd",
    "files": ["vitb_3d/checkpoints/129999.pth", "vitb_3d/config.yaml"],
    "code": "https://github.com/rmaguado/VoxelFM",
    "commit": "fba41a34c3e4dcfebbe902be5e2b2ce26db27d52",
}


@dataclass
class Extractor:
    info: ModelInfo
    channels: int
    network: nn.Module

    def features(self, hu: torch.Tensor) -> torch.Tensor:
        """(B, 1, D, H, W) in HU -> (B, C, d, h, w), without gradients."""
        with torch.no_grad():
            return self.network(hu)


class CtFm(nn.Module):
    """SegResNet encoder; the three coarsest levels, resampled to stride 4."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, hu):
        levels = self.encoder(((hu + 1024.0) / 3072.0).clamp(0, 1))[2:]
        size = levels[0].shape[2:]
        return torch.cat(
            [F.interpolate(v, size=size, mode="trilinear", align_corners=False) for v in levels], 1
        )


class VoxelFm(nn.Module):
    """ViT-B patch tokens of size 14."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit

    def forward(self, hu):
        x = (hu.clamp(-1000, 1900) + 573.8) / 461.3
        tokens = self.vit(x[:, 0])["x_norm_patchtokens"]  # its patch embedding takes (B, D, H, W)
        grid = [s // 14 for s in hu.shape[2:]]
        return tokens.transpose(1, 2).reshape(hu.shape[0], -1, *grid)


def build_ct_fm(folder: Path) -> Extractor:
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file

    encoder = SegResEncoder(
        spatial_dims=3, in_channels=1, init_filters=32, blocks_down=(1, 2, 2, 4, 4)
    )
    encoder.load_state_dict(load_file(folder / CT_FM["file"]))
    info = ModelInfo(name="CT-FM", version=CT_FM["revision"][:12])
    return Extractor(info, 128 + 256 + 512, CtFm(encoder))


def build_voxelfm(folder: Path) -> Extractor:
    from omegaconf import OmegaConf

    code = str(folder / "code")
    if code not in sys.path:
        sys.path.append(code)
    from dinov2.models import DinoVisionTransformer

    args = OmegaConf.load(folder / "vitb_3d" / "config.yaml").student
    names = ("embed_dim", "depth", "num_heads", "mlp_ratio", "patch_size", "rope_base",
             "rope_rescale_coords", "ffn_layer", "qkv_bias", "proj_bias", "ffn_bias",
             "num_register_tokens")  # fmt: skip
    vit = DinoVisionTransformer(init_values=args.layerscale, **{name: args[name] for name in names})
    state = torch.load(
        folder / "vitb_3d" / "checkpoints" / "129999.pth", map_location="cpu", weights_only=True
    )["teacher"]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    vit.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith(("dino_head", "ibot_head"))}
    )
    info = ModelInfo(name="VoxelFM-ViT-B", version=VOXELFM["revision"][:12])
    return Extractor(info, args.embed_dim, VoxelFm(vit))


BUILDERS = {"ct_fm": build_ct_fm, "voxelfm": build_voxelfm}


def load_extractor(name: str, models_dir: Path, device: str) -> Extractor:
    extractor = BUILDERS[name](Path(models_dir) / "fewshot" / name)
    extractor.network.eval().requires_grad_(False).to(device)
    return extractor


class Head(nn.Module):
    """The only trained part: a few 3D convolutions over the frozen features."""

    def __init__(self, channels: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(channels, width, 1),
            nn.InstanceNorm3d(width, affine=True),
            nn.GELU(),
            nn.Conv3d(width, width, 3, padding=1),
            nn.InstanceNorm3d(width, affine=True),
            nn.GELU(),
            nn.Conv3d(width, 2, 1),
        )

    def forward(self, features, size):
        return F.interpolate(self.net(features), size=size, mode="trilinear", align_corners=False)


def working_shape(shape: tuple, spacing_xyz) -> tuple[int, int, int]:
    return tuple(
        max(1, round(n * s / SPACING_MM)) for n, s in zip(shape, spacing_xyz[::-1], strict=True)
    )


def to_working(ct: np.ndarray, spacing_xyz) -> torch.Tensor:
    volume = torch.from_numpy(ct.astype(np.float32))[None, None]
    size = working_shape(ct.shape, spacing_xyz)
    return F.interpolate(volume, size=size, mode="trilinear", align_corners=False)[0, 0]


def working_labels(label: np.ndarray, done: list[int], spacing_xyz) -> torch.Tensor:
    """Labelled slices placed on the working grid; everything else is IGNORE.

    Each labelled slice is moved explicitly: resampling the whole array would drop most labelled
    slices of thin-slice scans.
    """
    size = working_shape(label.shape, spacing_xyz)
    out = torch.full(size, IGNORE, dtype=torch.long)
    for k in done:
        target = min(size[0] - 1, round(k * spacing_xyz[2] / SPACING_MM))
        plane = torch.from_numpy(label[k].astype(np.float32))[None, None]
        out[target] = F.interpolate(plane, size=size[1:], mode="nearest")[0, 0].long()
    return out


def sample_patch(volume, labels, rng) -> tuple[torch.Tensor, torch.Tensor]:
    """A PATCH^3 crop that contains a labelled slice."""
    pad = [max(0, PATCH - n) for n in volume.shape]
    widths = (0, pad[2], 0, pad[1], 0, pad[0])
    volume = F.pad(volume, widths, value=PAD_HU)
    labels = F.pad(labels, widths, value=IGNORE)
    known = torch.nonzero((labels != IGNORE).any(dim=2).any(dim=1)).flatten().tolist()
    z = int(rng.choice(known))
    plane = torch.nonzero(labels[z] != IGNORE)
    y, x = plane[int(rng.integers(len(plane)))].tolist()
    start = [
        int(np.clip(c - int(rng.integers(PATCH // 4, 3 * PATCH // 4)), 0, n - PATCH))
        for c, n in zip((z, y, x), volume.shape, strict=True)
    ]
    crop = tuple(slice(s, s + PATCH) for s in start)
    return volume[crop], labels[crop]


def loss_on_labelled(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross entropy plus soft Dice, over labelled voxels only."""
    valid = labels != IGNORE
    cross = F.cross_entropy(logits, labels, ignore_index=IGNORE)
    prob = logits.softmax(1)[:, 1][valid]
    truth = (labels[valid] == 1).float()
    dice = (2 * (prob * truth).sum() + 1) / (prob.sum() + truth.sum() + 1)
    return cross + 1 - dice


def autocast(device: str):
    return torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda"))


def train_head(extractor, cases, steps, lr, seed, device, width=64) -> Head:
    """cases: list of (volume, labels) on the working grid."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = Head(extractor.channels, width).to(device)
    optimiser = torch.optim.AdamW(head.parameters(), lr=lr)
    for _ in range(steps):
        volume, labels = sample_patch(*cases[int(rng.integers(len(cases)))], rng)
        x = volume[None, None].to(device)
        with autocast(device):
            logits = head(extractor.features(x).float(), x.shape[2:])
        loss = loss_on_labelled(logits.float(), labels[None].to(device))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return head.eval()


def predict(extractor, head, ct: np.ndarray, spacing_xyz, device) -> np.ndarray:
    """Fibrosis mask on the grid of the input volume (z, y, x)."""
    volume = to_working(ct, spacing_xyz)[None, None]

    def step(x):
        with autocast(device):
            return head(extractor.features(x).float(), x.shape[2:]).float()

    with torch.no_grad():
        logits = sliding_window_inference(
            volume, (PATCH,) * 3, 1, step, overlap=0.25, mode="gaussian",
            sw_device=device, device="cpu", padding_mode="constant", cval=PAD_HU,
        )  # fmt: skip
        difference = logits[:, 1:2] - logits[:, 0:1]
        full = F.interpolate(difference, size=ct.shape, mode="trilinear", align_corners=False)
    return (full[0, 0] > 0).numpy().astype(np.uint8)
