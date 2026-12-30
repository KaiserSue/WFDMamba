"""Run with python -m infer.checkpoint_benchmark.road_sensitivity in the WFDMamba environment."""
from collections import Counter
import csv

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, Subset

from ..infer_checkpoints import ROAD_MODELS, ROOT
from model.deployment import fold_reparameterized_layers
from model.wfdmamba_channel_split import WFDMambaChannelSplit
from .data import build_validation
from .metrics import profile_model
from .model_adapter import load_model


def attenuate_branch(module, inputs, output):
    return 0.75 * output


def attenuate_block(module, inputs, output):
    return inputs[0] + 0.75 * (output - inputs[0])


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    dataset = build_validation(ROOT.parent / "data/cifar100", 0).dataset
    probe = dataset[0][0].unsqueeze(0)
    spec = ROAD_MODELS[1]
    model = load_model(spec.model_name, spec.checkpoint_path, device, probe).model
    folder = ROOT / "outputs/checkpoint-benchmark"
    folder.mkdir(parents=True, exist_ok=True)
    current = model.global_ratio
    with (folder / "road_costs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["global_ratio", "stage_depths", "params", "gflops"])
        for ratio, depths in [
            (current, (1, 2, 2)), (current, (1, 2, 1)), (current, (1, 3, 1)),
            (current, (1, 3, 2)), ((0.5, 0.6, 0.7), (1, 2, 2)),
            ((0.5, 0.5, 0.7), (1, 2, 2)), ((0.5, 0.625, 0.75), (1, 2, 2)),
        ]:
            candidate = WFDMambaChannelSplit(global_ratio=ratio, stage_depths=depths).eval()
            fold_reparameterized_layers(candidate)
            cost = profile_model(candidate.to(device), probe)
            writer.writerow([ratio, depths, cost.parameter_count, cost.flops / 1e9])

    # Keep the first 20 examples per class in val.txt order for every intervention.
    counts = Counter()
    indices = []
    for i, index in enumerate(dataset.indices):
        label = dataset.dataset.targets[index]
        if counts[label] < 20:
            indices.append(i)
            counts[label] += 1
    loader = DataLoader(Subset(dataset, indices), batch_size=64, num_workers=4)
    conditions = {"baseline": None}
    for stage in ("b1", "b2", "b3"):
        for i, block in enumerate(getattr(model, stage)):
            name = f"{stage}.{i}"
            conditions[name] = (block, attenuate_block)
            for branch in ("global_branch", "local_branch"):
                conditions[f"{name}.{branch}"] = (getattr(block, branch), attenuate_branch)
    results = {name: [] for name in conditions}
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        for name, condition in conditions.items():
            if condition is None:
                logits = model(images)
            else:
                module, hook = condition
                with module.register_forward_hook(hook):
                    logits = model(images)
            loss = cross_entropy(logits, labels, reduction="none")
            results[name].append(torch.stack((loss, logits.argmax(1) == labels)))
    baseline = torch.cat(results["baseline"], dim=1)[0]
    with (folder / "road_sensitivity.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", "samples", "top1_pct", "mean_ce", "delta_ce", "paired_se"])
        for name, batches in results.items():
            loss, correct = torch.cat(batches, dim=1)
            delta = loss - baseline
            writer.writerow([name, len(loss), (100 * correct.mean()).item(), loss.mean().item(),
                             delta.mean().item(), (delta.std() / len(loss)**0.5).item()])


if __name__ == "__main__":
    main()
