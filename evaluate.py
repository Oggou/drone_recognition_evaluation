"""Compare frame and temporal classifiers on grouped clip embeddings."""
import argparse
import json

import numpy as np
import torch
from heads import FrameHead, TemporalHead, scores, choose_threshold, metrics, bootstrap_comparison


def example(seed):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(24), 4)
    y = np.tile([1, 0, 0, 1], 24)
    label = np.tile(["drone", "bird", "plane", "drone"], 24)
    x = rng.standard_normal((len(group), 8, 12)).astype(np.float32)
    x[:, :, 0] += (2 * y[:, None] - 1) * np.linspace(-0.6, 0.6, 8)
    return dict(x=x, y=y, group=group, label=label,
                split=np.repeat(["fit", "calibration", "evaluation"], 32))


def evaluate(data, seed=17, epochs=10, recall=0.95):
    x, y, group, label, split = (np.asarray(data[k]) for k in ("x", "y", "group", "label", "split"))
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite [clips, frames, features] embeddings")
    if any(v.shape != (len(x),) for v in (y, group, label, split)):
        raise ValueError("Expected one target, group, label and split per clip")
    if epochs < 1 or not 0 < recall <= 1:
        raise ValueError("Invalid training or calibration settings")
    parts = [split == s for s in ("fit", "calibration", "evaluation")]
    if not np.logical_or.reduce(parts).all() or any(set(y[p]) != {0, 1} for p in parts):
        raise ValueError("Each split needs both binary classes")
    if len(set(group)) != sum(len(set(group[p])) for p in parts):
        raise ValueError("A source group occurs in more than one split")
    fit, cal, test = parts
    x = torch.as_tensor(x, dtype=torch.float32)
    x = (x - x[fit].mean((0, 1))) / x[fit].std((0, 1), unbiased=False).clamp_min(1e-6)
    target = torch.tensor(y[fit], dtype=torch.float32)
    lengths = sorted(set([1, max(1, x.shape[1] // 2), x.shape[1]]))
    summary, decisions = {}, {}
    for arm, cls in (("frame", FrameHead), ("gru", TemporalHead)):
        torch.manual_seed(seed)
        model = cls(x.shape[-1], 32, 0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(epochs):
            for ix in torch.randperm(len(target)).split(128):
                logits = model(x[fit][ix])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, target[ix, None].expand_as(logits))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        prob = scores(model, x, lengths, arm)
        summary[arm] = {}
        for j, length in enumerate(lengths):
            cutoff = choose_threshold(y[cal], prob[cal, j], recall)
            summary[arm][length] = metrics(y[test], prob[test, j], cutoff, label[test], group[test])
        decisions[arm] = prob[test, -1] >= cutoff
    summary["full_clip"] = bootstrap_comparison(y[test], decisions["frame"], decisions["gru"],
                                                  group[test], 500, seed)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Run a synthetic smoke test")
    source.add_argument("--npz", help="Arrays x, y, group, label and split, using Unicode text labels")
    args = parser.parse_args()
    if args.demo:
        result = evaluate(example(17))
    else:
        with np.load(args.npz, allow_pickle=False) as data:
            result = evaluate(data)
    print(json.dumps(dict(synthetic=args.demo, results=result), indent=2))
