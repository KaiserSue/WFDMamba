"""Compare local CIFAR-100 checkpoints in their native Conda environments."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from infer.checkpoint_benchmark import CLASSIFICATION_BATCH_SIZE

WEIGHTS = ROOT / "experiemnt_best_ckpth"
FIELDS = ("parameters_m", "gflops", "top1_acc", "inference_time_ms", "A20", "A50", "A75", "A95")


class ModelSpec(NamedTuple):
    model_name: str
    repo_root: Path
    environment: str
    checkpoint_path: Path


MODELS = (
    ModelSpec("MobileMamba", ROOT.parent / "FMobileMamba", "MobileMamba",
              WEIGHTS / "MobileMamba/best_epoch289.pth"),
    ModelSpec("TinyViM", ROOT.parent / "TinyViM", "tinyvim-mamba",
              WEIGHTS / "TinyViM/checkpoint_best.pth"),
    ModelSpec("WFDMamba", ROOT, "WFDMamba", WEIGHTS / "WFDMamba/best_epoch284.pth"),
)


ROAD_MODELS = (
    MODELS[-1],
    ModelSpec("WFDMamba_spilt_road", ROOT, "WFDMamba", WEIGHTS / "WFDMamba_spilt_road/best_epoch120.pth"),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erf-samples", type=int, default=50, help="ERF images only (1-10000, default 50)")
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--workers", type=int, default=8, help="Classification loader workers")
    parser.add_argument("--output", type=Path, default=Path("outputs/checkpoint-benchmark/metrics.csv"))
    parser.add_argument("--compare-roads", action="store_true", help="Compare only full and split WFDMamba")
    args = parser.parse_args(argv)
    if not 1 <= args.erf_samples <= 10000:
        parser.error("--erf-samples must be between 1 and 10000")
    if args.workers < 0 or args.device < 0:
        parser.error("--workers and --device must be non-negative")
    args.output = (ROOT / args.output).resolve()
    return args


def _validate(result, name, samples, code):
    if result["model_name"] != name:
        raise ValueError("Worker model name mismatch")
    if result["status"] == "error" and result["error_stage"] and result["error_message"]:
        return
    if code or result["status"] != "success":
        raise RuntimeError(f"Worker failed with exit code {code}")
    if result["validation_count"] != 10000 or result["erf_count"] != samples:
        raise ValueError("Unexpected validation or ERF sample count")
    if result["rep_fused_count"] != {"MobileMamba": 0, "TinyViM": 31, "WFDMamba": 16, "WFDMamba_spilt_road": 19}[name]:
        raise ValueError("Unexpected Rep fusion count")
    times = result["round_ms_per_image"]
    if len(times) != 5 or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Invalid five-round timings")
    for op, count in result["unsupported_ops"].items():
        if not op or type(count) is not int or count <= 0:
            raise ValueError("Invalid unsupported operator counts")
    metrics = result["metrics"]
    if set(metrics) != set(FIELDS) or any(type(v) not in (int, float) or not math.isfinite(v)
                                          for v in metrics.values()):
        raise ValueError("Incomplete or non-finite metrics")
    params, flops, acc, latency, a, b, c, d = (metrics[key] for key in FIELDS)
    if params <= 0 or flops <= 0 or not 0 <= acc <= 100 or not 0 < a <= b <= c <= d <= 100:
        raise ValueError(f"Out-of-range metrics: {metrics}")
    if not math.isclose(latency, sum(times) / 5):
        raise ValueError("Mean latency inconsistent with measured rounds")


def run_checkpoint(spec, options, temporary_dir):
    name = spec.model_name
    stage = "preflight"
    try:
        if not spec.repo_root.is_dir():
            raise FileNotFoundError(spec.repo_root)
        if not spec.checkpoint_path.is_file():
            raise FileNotFoundError(spec.checkpoint_path)
        conda = shutil.which("conda")
        if not conda:
            raise FileNotFoundError("conda executable missing from PATH")
        stage = "process"
        request = dict(model_name=name, checkpoint_path=str(spec.checkpoint_path),
                       data_root=str(ROOT.parent / "data/cifar100"), workers=options.workers,
                       device=options.device, erf_samples=options.erf_samples)
        source = temporary_dir / f"{name}.request.json"
        target = temporary_dir / f"{name}.result.json"
        source.write_text(json.dumps(request), encoding="utf-8")
        command = [conda, "run", "--no-capture-output", "-n", spec.environment,
                   "python", "-m", "infer.checkpoint_benchmark.worker",
                   "--request", str(source), "--result", str(target)]
        process = subprocess.run(command, cwd=spec.repo_root, env=dict(os.environ, PYTHONPATH=str(ROOT)))
        if not target.is_file():
            raise RuntimeError(f"No worker result, exit code {process.returncode}")
        result = json.loads(target.read_text(encoding="utf-8"))
        _validate(result, name, options.erf_samples, process.returncode)
        return result
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        return dict(model_name=name, status="error", metrics=None, error_stage=stage,
                    error_message=f"{type(exc).__name__}: {exc}", unsupported_ops={},
                    rep_fused_count=None, validation_count=None, erf_count=None, round_ms_per_image=None)


def publish_results(results, output):
    rows = []
    print("GFLOPs: fvcore (1 MAC = 1), including scan and FFT estimates. Uncovered ops excluded.")
    for result in results:
        name = result["model_name"]
        if result["status"] == "error":
            print(f"{name} [{result['error_stage']}] {result['error_message']}", file=sys.stderr)
            continue
        print(f"{name}: fused Rep={result['rep_fused_count']}, uncovered={result['unsupported_ops']}")
        rows.append([name] + [f"{result['metrics'][key]:.3f}" for key in FIELDS])
    header = ["Model", "Params(M)", "GFLOPs", "Top-1(%)", "ms/image", "A20(%)", "A50(%)", "A75(%)", "A95(%)"]
    for row in [header] + rows:
        print(f"{row[0]:<14}" + "".join(f"{v:>11}" for v in row[1:]))
    if not rows:
        print("No successful measurements.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "metrics.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("model_name", *FIELDS))
            writer.writerows(rows)
        path.replace(output)
    print(f"CSV: {output}")


def main(argv=None):
    options = parse_args(argv)
    print(f"224x224 FP32, batch={CLASSIFICATION_BATCH_SIZE}, 5 rounds, 10 warmups/round, ERF n={options.erf_samples}", flush=True)
    try:
        with tempfile.TemporaryDirectory() as folder:
            results = [run_checkpoint(spec, options, Path(folder)) for spec in (ROAD_MODELS if options.compare_roads else MODELS)]
        publish_results(results, options.output)
        return int(any(r["status"] != "success" for r in results))
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print(f"Benchmark I/O failure [output]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
