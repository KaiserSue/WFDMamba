from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn


class PreparedModel(NamedTuple):
    model_name: str
    model: nn.Module
    rep_fused_count: int


def _load_weights(name, path):
    if name == "MobileMamba":
        from model.mobilemamba.mobilemamba_o import MobileMamba_T2, CFG_MobileMamba_T2

        model = MobileMamba_T2(num_classes=100, distillation=False, fuse=False,
                               model_cfg=dict(CFG_MobileMamba_T2, img_size=224))
    elif name == "TinyViM":
        from model.tinyvim import TinyViM_S

        model = TinyViM_S(pretrained=False, num_classes=100, distillation=False)
    elif name == "WFDMamba_spilt_road":
        from model.wfdmamba_channel_split import WFDMambaChannelSplit

        # Epoch 120 has 38, 76 and 179 global channels after truncation.
        model = WFDMambaChannelSplit(num_classes=100, stage_depths=(1, 2, 2), global_ratio=(0.6, 0.6, 0.7))
    elif name == "WFDMamba":
        from model.wfdmamba_rep_local import WFDMambaRepLocal

        model = WFDMambaRepLocal(num_classes=100, stage_depths=(1, 2, 1))
    else:
        raise ValueError(f"Unknown model: {name}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model" if name == "TinyViM" else "net"], strict=True)
    return model.float().eval()


def _fuse(name, model):
    if name == "MobileMamba":
        return 0
    if name == "TinyViM":
        from model.tvimblock import RepDW, RepDW_Axias

        types = (RepDW, RepDW_Axias)
        layers = [(path, layer) for path, layer in model.named_modules() if isinstance(layer, types)]
        for path, layer in layers:
            parent, _, key = path.rpartition(".")
            conv = layer.fuse()
            if not isinstance(conv, nn.Conv2d):
                raise TypeError(f"{path} did not fuse to Conv2d")
            setattr(model.get_submodule(parent), key, conv)
        if len(layers) != 31 or any(isinstance(m, types) for m in model.modules()):
            raise RuntimeError(f"Expected 31 TinyViM Rep replacements, found {len(layers)}")
        return len(layers)

    from model.deployment import RepConv, fold_reparameterized_layers

    count = fold_reparameterized_layers(model)
    layers = [m for m in model.modules() if isinstance(m, RepConv)]
    expected = 19 if name == "WFDMamba_spilt_road" else 16
    if count != expected or len(layers) != count:
        raise RuntimeError(f"Expected {expected} {name} Rep conversions, got {count}")
    for layer in layers:
        if not layer.deploy or set(dict(layer.named_children())) != {"reparam"}:
            raise RuntimeError("Incomplete RepConv conversion")
    return count


def check_logits(logits, batch, device):
    if logits.shape != (batch, 100) or logits.dtype != torch.float32 or logits.device != device:
        raise ValueError(f"Invalid logits: {logits.shape}, {logits.dtype}, {logits.device}")
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")


@torch.no_grad()
def load_model(model_name: str, checkpoint_path: Path, device: torch.device,
               probe: torch.Tensor) -> PreparedModel:
    if device.type != "cuda" or probe.device.type != "cpu" or probe.dtype != torch.float32:
        raise ValueError("Expected a CUDA target and FP32 CPU probe")
    if probe.shape != (1, 3, 224, 224):
        raise ValueError(f"Invalid probe shape: {probe.shape}")
    model = _load_weights(model_name, checkpoint_path)
    image = probe.to(device)
    baseline = model.to(device)(image)
    check_logits(baseline, 1, image.device)
    if model_name == "MobileMamba":
        return PreparedModel(model_name, model, 0)

    count = _fuse(model_name, model.cpu())
    model.float().eval().to(device)
    if any(layer.training for layer in model.modules()):
        raise RuntimeError("Expected all layers in eval mode")
    fused = model(image)
    check_logits(fused, 1, image.device)
    if not torch.allclose(baseline, fused, atol=1e-3, rtol=1e-3):
        raise RuntimeError(f"Rep fusion changed logits, max error={(baseline - fused).abs().max().item()}")
    return PreparedModel(model_name, model, count)


def get_last_feature(prepared: PreparedModel, image: torch.Tensor) -> torch.Tensor:
    name, model, _ = prepared
    if not image.requires_grad or image.shape != (1, 3, 224, 224):
        raise ValueError("ERF needs one 224x224 RGB image with gradients enabled")
    if name == "MobileMamba":
        x = model.patch_embed(image)
        feature = model.blocks3(model.blocks2(model.blocks1(x)))
        channels = 368
    elif name == "TinyViM":
        feature = model.forward_tokens(model.patch_embed(image))
        channels = 224
    elif name in ("WFDMamba", "WFDMamba_spilt_road"):
        x = model.b1(model.stem(image))
        x = model.b2(model.down1(x))
        feature = model.b3(model.down2(x))
        channels = 256
    else:
        raise ValueError(f"Unknown model: {name}")
    if (feature.ndim != 4 or feature.shape[:2] != (1, channels) or not feature.numel()
            or feature.dtype != torch.float32 or not feature.is_cuda or not feature.requires_grad):
        raise ValueError(f"Invalid final feature: {feature.shape}, {feature.dtype}")
    return feature
