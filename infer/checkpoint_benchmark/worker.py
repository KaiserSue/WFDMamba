"""Single model subprocess. Keep dependency errors inside the preflight stage."""
import argparse
import importlib
import json
import sys
from pathlib import Path
from statistics import mean


def _preflight(request):
    name = request["model_name"]
    if name not in ("MobileMamba", "TinyViM", "WFDMamba", "WFDMamba_spilt_road"):
        raise ValueError(f"Unknown model: {name}")
    for field in ("device", "workers", "erf_samples"):
        if type(request[field]) is not int or request[field] < 0:
            raise ValueError(f"Invalid {field}")
    if not 1 <= request["erf_samples"] <= 10000:
        raise ValueError("erf_samples must be in [1, 10000]")
    checkpoint = Path(request["checkpoint_path"])
    data = Path(request["data_root"])
    if not checkpoint.is_absolute() or not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not data.is_absolute() or not data.is_dir():
        raise FileNotFoundError(data)

    import torch

    index = request["device"]
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} unavailable")
    torch.cuda.set_device(index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    import fvcore

    print(f"{name}: cuda:{index} {torch.cuda.get_device_name(index)}, "
          f"torch {torch.__version__}, fvcore {fvcore.__version__}", flush=True)
    if fvcore.__version__ != "0.1.5.post20221221":
        raise RuntimeError("Requires fvcore==0.1.5.post20221221")
    importlib.import_module("selective_scan_cuda" if name == "TinyViM" else "selective_scan_cuda_oflex")
    return torch.device("cuda", index)


def evaluate(request):
    stage = "preflight"
    result = dict(model_name=request.get("model_name"), status="error", metrics=None,
                  rep_fused_count=None, validation_count=None, erf_count=None,
                  round_ms_per_image=None, unsupported_ops={}, error_stage=None, error_message=None)
    try:
        device = _preflight(request)
        from .data import build_validation
        from .erf import evaluate_erf
        from .metrics import evaluate_classification, profile_model
        from .model_adapter import load_model

        stage = "data"
        validation = build_validation(Path(request["data_root"]), request["workers"])
        probe = validation.dataset[0][0].unsqueeze(0)
        stage = "model"
        prepared = load_model(request["model_name"], Path(request["checkpoint_path"]), device, probe)
        stage = "profile"
        profile = profile_model(prepared.model, probe)
        stage = "classification"
        classification = evaluate_classification(prepared.model, validation)
        stage = "erf"
        erf = evaluate_erf(prepared, validation, request["erf_samples"])
        times = classification.round_ms_per_image
        metrics = dict(parameters_m=profile.parameter_count / 1e6, gflops=profile.flops / 1e9,
                       top1_acc=100 * classification.top1_correct / classification.sample_count,
                       inference_time_ms=mean(times), A20=erf.a20, A50=erf.a50, A75=erf.a75, A95=erf.a95)
        result.update(status="success", metrics=metrics, rep_fused_count=prepared.rep_fused_count,
                      validation_count=classification.sample_count, erf_count=erf.sample_count,
                      round_ms_per_image=times, unsupported_ops=profile.unsupported_ops)
    except Exception as exc:
        result.update(error_stage=stage, error_message=f"{type(exc).__name__}: {exc}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.request.is_absolute() or not args.result.is_absolute():
        parser.error("request and result must be absolute paths")
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = evaluate(request)
        args.result.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError, TypeError) as exc:
        print(f"Worker JSON error: {exc}", file=sys.stderr)
        return 1
    return int(result["status"] != "success")


if __name__ == "__main__":
    sys.exit(main())
