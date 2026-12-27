"""CT-CLIP zero-shot screening (Hamamci et al.; code and weights CC BY-NC-SA 4.0, research only).

Preprocessing follows the authors' scripts/data_inference_nii.py and scoring follows
scripts/zero_shot.py. Only their CT-ViT image encoder is imported (from a pinned clone under
DATA_DIR, see scripts/download_ct_clip.py); BERT and the two projection layers are rebuilt here so
their training dependencies are not needed.

The probability is a softmax over one "present" and one "not present" sentence, averaged over the
prompt pairs of configs/clip_prompts.yaml. It is not a calibrated probability.
"""

import hashlib
import importlib
import sys
import time
import types
from pathlib import Path
from typing import NamedTuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from lungvfm import schemas
from lungvfm.config import REPO_ROOT

NAME = "ct-clip"
CODE_REPO = "https://github.com/ibrahimethemhamamci/CT-CLIP"
CODE_COMMIT = "a2a155c601987820433c01db69b64d701d3d229d"
HF_REPO = "ibrahimhamamci/CT-RATE"
HF_REVISION = "7d13bc33e987314ed0fbf285ae324fbcab6c99b3"
CHECKPOINT = "models/CT-CLIP-Related/CT-CLIP_v2.pt"
TEXT_REPO = "microsoft/BiomedVLP-CXR-BERT-specialized"
TEXT_REVISION = "5157bdba1437a3aed316dacb1a5b68edf96b9902"
TEXT_FILES = ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json")
COMMIT_FILE = "COMMIT"
PROMPTS_FILE = REPO_ROOT / "configs" / "clip_prompts.yaml"

# Bump when load_volume changes what the model sees
PREPROCESS_REVISION = 1
TARGET_SPACING = (1.5, 0.75, 0.75)  # z, x, y in mm
TARGET_SHAPE = (480, 480, 240)  # x, y, z voxels
HU_RANGE = (-1000.0, 1000.0)


def root_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "ct_clip"


def source_dir(models_dir: Path) -> Path:
    return root_dir(models_dir) / "src"


def text_dir(models_dir: Path) -> Path:
    return root_dir(models_dir) / "text"


def weights_path(models_dir: Path) -> Path:
    return root_dir(models_dir) / "CT-CLIP_v2.pt"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_info(sha256: str | None = None) -> schemas.ModelInfo:
    version = "unavailable"
    if sha256:
        version = f"{CODE_COMMIT[:8]}+CT-CLIP_v2.pt+sha256-{sha256[:12]}"
    return schemas.ModelInfo(name=NAME, version=version)


def check_installed(models_dir: Path) -> None:
    """FileNotFoundError unless code (pinned commit), text files and weights are all there."""
    commit = source_dir(models_dir) / COMMIT_FILE
    files = [commit, weights_path(models_dir), *(text_dir(models_dir) / f for f in TEXT_FILES)]
    if not all(f.is_file() for f in files):
        raise FileNotFoundError("CT-CLIP not found: run scripts/download_ct_clip.py")
    if commit.read_text(encoding="utf-8").strip() != CODE_COMMIT:
        raise FileNotFoundError("CT-CLIP code is not at the pinned commit: download it again")


def load_prompts(path: Path = PROMPTS_FILE) -> dict[str, list[tuple[str, str]]]:
    """{abnormality: [(positive sentence, negative sentence), ...]}"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    prompts = {name: [(p, n) for p, n in pairs] for name, pairs in raw["abnormalities"].items()}
    if not prompts or not all(prompts.values()):
        raise ValueError("clip_prompts.yaml needs at least one prompt pair per abnormality")
    return prompts


def prompts_hash(path: Path = PROMPTS_FILE) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def _crop_or_pad(volume: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Centre crop, then centre pad with -1 (air), as the authors do."""
    slices = []
    for size, target in zip(volume.shape, shape, strict=True):
        start = max((size - target) // 2, 0)
        slices.append(slice(start, min(start + target, size)))
    volume = volume[tuple(slices)]
    padding = []
    for size, target in zip(reversed(volume.shape), reversed(shape), strict=True):
        before = (target - size) // 2
        padding += [before, target - size - before]
    return F.pad(volume, padding, value=-1)


def prepare_volume(
    hu: np.ndarray, spacing_xyz: tuple, target_shape: tuple = TARGET_SHAPE
) -> torch.Tensor:
    """(x, y, z) HU array -> (1, z, x, y) tensor in [-1, 1] at 0.75 x 0.75 x 1.5 mm."""
    x_spacing, y_spacing, z_spacing = (float(s) for s in spacing_xyz)
    if min(x_spacing, y_spacing, z_spacing) <= 0:
        raise ValueError("spacing must be positive")
    volume = torch.from_numpy(np.clip(hu, *HU_RANGE).astype(np.float32)).permute(2, 0, 1)
    current = (z_spacing, x_spacing, y_spacing)
    size = [int(n * c / t) for n, c, t in zip(volume.shape, current, TARGET_SPACING, strict=True)]
    volume = F.interpolate(volume[None, None], size=size, mode="trilinear", align_corners=False)
    volume = volume[0, 0].permute(1, 2, 0) / 1000.0
    return _crop_or_pad(volume, target_shape).permute(2, 0, 1)[None]


def load_volume(path: Path) -> tuple[torch.Tensor, dict]:
    """Model input of a NIfTI file whose values are already HU, in its stored voxel order (the
    authors' loader does not reorient). Returns the tensor and what was read."""
    image = nib.load(str(path))
    hu = image.get_fdata(dtype=np.float32)
    if hu.ndim != 3 or float(hu.min()) > -500:
        raise ValueError("not a 3D CT in Hounsfield units")
    spacing = image.header.get_zooms()[:3]
    seen = {
        "axcodes": "".join(nib.aff2axcodes(image.affine)),
        "spacing_xyz": [round(float(s), 4) for s in spacing],
    }
    return prepare_volume(hu, spacing), seen


class Screening(NamedTuple):
    probabilities: dict[str, float]
    peak_vram_mb: float | None
    runtime_s: float


def pair_probabilities(
    image_latent: torch.Tensor, text_latents: torch.Tensor, temperature: float
) -> torch.Tensor:
    """text_latents: (n_pairs, 2, d) as [positive, negative] -> (n_pairs,) probability."""
    logits = (text_latents @ image_latent) * temperature
    return torch.softmax(logits, dim=-1)[:, 0]


def score(encoder, image: torch.Tensor, prompts: dict) -> dict[str, float]:
    """`encoder` has image(volume) -> (d,), texts(list) -> (n, d) (both L2-normalized) and
    a `temperature`."""
    image_latent = encoder.image(image).float()
    result = {}
    for name, pairs in prompts.items():
        texts = encoder.texts([sentence for pair in pairs for sentence in pair]).float()
        probabilities = pair_probabilities(
            image_latent, texts.reshape(len(pairs), 2, -1), encoder.temperature
        )
        result[name] = float(probabilities.mean())
    return result


def _load_ctvit(models_dir: Path):
    """Import transformer_maskgit.ctvit without running the package's __init__ (it imports the
    authors' trainers and data loaders)."""
    package = source_dir(models_dir) / "transformer_maskgit" / "transformer_maskgit"
    stub = types.ModuleType("transformer_maskgit")
    stub.__path__ = [str(package)]
    sys.modules["transformer_maskgit"] = stub
    return importlib.import_module("transformer_maskgit.ctvit").CTViT


def key_mismatch(missing: list[str], unexpected: list[str]) -> tuple[list[str], list[str]]:
    """Checkpoint/model differences that matter. Ignored: the extra projections the authors
    always create but do not use for this model, the unused BERT pooler, and position buffers
    that differ between transformers versions."""
    unused = (
        "text_transformer.pooler.",
        "to_text_latent_extra.",
        "to_visual_latent_extra.",
    )
    buffers = ("position_ids", "token_type_ids")
    missing = [k for k in missing if not k.endswith(buffers)]
    unexpected = [k for k in unexpected if not (k.startswith(unused) or k.endswith(buffers))]
    return missing, unexpected


class CtClipEncoder:
    """The released weights: CT-ViT image encoder, CXR-BERT text encoder, two projections."""

    def __init__(self, models_dir: Path, device: str):
        from transformers import BertConfig, BertModel, BertTokenizer

        check_installed(models_dir)
        if not device.startswith("cuda"):
            raise RuntimeError("CT-CLIP needs a GPU (the authors' encoder is CUDA only)")
        self.device = device
        self.info = model_info(file_sha256(weights_path(models_dir)))
        state = torch.load(weights_path(models_dir), map_location="cpu", weights_only=True)
        visual = _load_ctvit(models_dir)(
            dim=512, codebook_size=8192, image_size=480, patch_size=20, temporal_patch_size=10,
            spatial_depth=4, temporal_depth=4, dim_head=32, heads=8,
        )  # fmt: skip
        folder = text_dir(models_dir)
        self.tokenizer = BertTokenizer.from_pretrained(folder, do_lower_case=True)
        config = BertConfig.from_json_file(folder / "config.json")
        config.vocab_size = state["text_transformer.embeddings.word_embeddings.weight"].shape[0]
        text = BertModel(config, add_pooling_layer=False)
        model = torch.nn.ModuleDict(
            {
                "visual_transformer": visual,
                "text_transformer": text,
                "to_visual_latent": torch.nn.Linear(294912, 512, bias=False),
                "to_text_latent": torch.nn.Linear(768, 512, bias=False),
            }
        )
        temperature = state.pop("temperature")
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing, unexpected = key_mismatch(missing, unexpected)
        if missing or unexpected:
            raise RuntimeError(
                f"CT-CLIP checkpoint does not match the model: {len(missing)} missing, "
                f"{len(unexpected)} unexpected keys"
            )
        self.temperature = float(temperature.exp())
        self.model = model.eval().to(device)

    @torch.inference_mode()
    def image(self, volume: torch.Tensor) -> torch.Tensor:
        # Full precision like the authors: rounding before the VQ layer can change codebook ids
        tokens = self.model["visual_transformer"](
            volume[None].to(self.device), return_encoded_tokens=True
        )
        features = tokens.mean(dim=1).reshape(1, -1)  # mean over the depth tokens
        latent = self.model["to_visual_latent"](features)
        return F.normalize(latent.float(), dim=-1)[0]

    @torch.inference_mode()
    def texts(self, sentences: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            sentences, return_tensors="pt", padding="max_length", truncation=True, max_length=512
        ).to(self.device)
        hidden = self.model["text_transformer"](
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask
        ).last_hidden_state
        return F.normalize(self.model["to_text_latent"](hidden[:, 0]).float(), dim=-1)


def screen(encoder, path: Path, prompts: dict) -> tuple[Screening, dict]:
    """Probability of each abnormality for one NIfTI file, plus what was read from it."""
    started = time.perf_counter()
    volume, seen = load_volume(path)
    cuda = getattr(encoder, "device", "cpu").startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats(encoder.device)
    probabilities = score(encoder, volume, prompts)
    peak = torch.cuda.max_memory_allocated(encoder.device) / 2**20 if cuda else None
    return Screening(probabilities, peak, time.perf_counter() - started), seen
