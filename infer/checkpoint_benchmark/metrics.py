import math
from functools import partial
from typing import NamedTuple

import torch
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape

from .model_adapter import check_logits


class ProfileResult(NamedTuple):
    parameter_count: int
    flops: float
    unsupported_ops: dict


def _shape(value):
    shape = get_shape(value)
    if shape is None or any(d <= 0 for d in shape):
        raise ValueError(f"Invalid FLOPs tensor shape: {shape}")
    return shape


def _scan_flops(inputs, outputs):
    b, d, length = _shape(inputs[0])
    channels, n = _shape(inputs[2])
    if channels != d:
        raise ValueError(f"Scan channel mismatch: {channels} vs {d}")
    return b * d * length * (9 * n + 1)


def _merge_flops(inputs, outputs):
    b, k, d, h, w = _shape(inputs[0])
    if k not in (2, 4):
        raise ValueError(f"Unexpected scan directions: {k}")
    return (k - 1) * b * d * h * w


def _fft_flops(inputs, outputs, inverse):
    b, c, h, w = _shape(outputs[0] if inverse else inputs[0])
    return 2.5 * b * c * h * w * (math.log2(h) + math.log2(w))


def _multiply_flops(inputs, outputs):
    value = outputs[0]
    dtype = value.type().scalarType()
    if dtype in ("Byte", "Char", "Short", "Int", "Long", "Bool"):
        return 0
    return math.prod(_shape(value)) * (6 if dtype.startswith("Complex") else 1)


@torch.no_grad()
def profile_model(model, probe) -> ProfileResult:
    param = next(model.parameters())
    if model.training or not param.is_cuda or param.dtype != torch.float32:
        raise ValueError("Profiling requires a CUDA FP32 eval model")
    analysis = FlopCountAnalysis(model, probe.to(param.device))
    analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    for name in ("SelectiveScanCuda", "SelectiveScan"):
        analysis.set_op_handle("prim::PythonOp." + name, _scan_flops)
    for suffix in ("", "F", "TritonF", "TritonFk2"):
        analysis.set_op_handle("prim::PythonOp.CrossScan" + suffix, lambda inputs, outputs: 0)
        analysis.set_op_handle("prim::PythonOp.CrossMerge" + suffix, _merge_flops)
    analysis.set_op_handle("aten::mul", _multiply_flops)
    analysis.set_op_handle("aten::fft_rfft2", partial(_fft_flops, inverse=False))
    analysis.set_op_handle("aten::fft_irfft2", partial(_fft_flops, inverse=True))
    flops = float(analysis.total())
    count = sum(p.numel() for p in model.parameters())
    if not math.isfinite(flops) or flops <= 0 or count <= 0:
        raise ValueError(f"Invalid profile: {count} parameters, {flops} FLOPs")
    return ProfileResult(count, flops, dict(analysis.unsupported_ops()))


class ClassificationResult(NamedTuple):
    top1_correct: int
    sample_count: int
    round_ms_per_image: list


def evaluate_classification(model, validation) -> ClassificationResult:
    times = []
    for i in range(5):
        count, correct, latency = _evaluate_round(model, validation, i == 0)
        if i == 0:
            top1 = correct
        times.append(latency)
        print(f"Round {i+1}/5: {count} images, {latency} ms/image", flush=True)
    return ClassificationResult(top1, count, times)


@torch.inference_mode()
def _evaluate_round(model, validation, collect_accuracy):
    device = next(model.parameters()).device
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    processed = 0
    correct = 0 if collect_accuracy else None
    elapsed = 0.0
    with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
        for images, labels in validation.loader:
            images = images.to(device, non_blocking=True)
            batch = len(images)
            if processed == 0:
                for _ in range(10):
                    check_logits(model(images), batch, device)
                torch.cuda.synchronize(device)
            start.record()
            logits = model(images)
            end.record()
            end.synchronize()
            elapsed += start.elapsed_time(end)
            check_logits(logits, batch, device)
            if collect_accuracy:
                correct += (logits.argmax(1).cpu() == labels).sum().item()
            processed += batch
    if processed != 10000 or processed != validation.sample_count:
        raise ValueError(f"Expected 10000 images, got {processed}")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"Invalid CUDA elapsed time: {elapsed}")
    return processed, correct, elapsed / processed
