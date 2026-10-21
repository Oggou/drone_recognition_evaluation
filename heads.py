import math
import numpy as np
import torch
from torch import nn

class FrameHead(nn.Module):

    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

class TemporalHead(nn.Module):

    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.input_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(d, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(self.input_dropout(x))
        return self.output(h).squeeze(-1)

def scores(model, x, prefixes, arm, pooling='mean', batch_size=256):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            prefix_values = []
            for n in prefixes:
                p = torch.sigmoid(model(x[start:start + batch_size, :n]))
                if arm == 'gru':
                    prefix_values.append(p[:, -1])
                elif pooling == 'mean':
                    prefix_values.append(p.mean(1))
                else:
                    prefix_values.append(p.max(1).values)
            out = torch.stack(prefix_values, dim=1)
            values.append(out.cpu().numpy())
    return np.concatenate(values)

def choose_threshold(y, p, target):
    positives = np.sort(p[y == 1])
    if not len(positives):
        raise ValueError('No validation positives.')
    required = int(math.ceil(target * len(positives)))
    return float(positives[len(positives) - required])

def metrics(y, p, threshold, classes, groups):
    pred = p >= threshold
    pos, neg = (y == 1, y == 0)
    tp, fn = (int(np.sum(pred & pos)), int(np.sum(~pred & pos)))
    fp, tn = (int(np.sum(pred & neg)), int(np.sum(~pred & neg)))

    def frac(a, b):
        return float(a / b) if b else None
    output = {'n': len(y), 'positive_n': int(pos.sum()), 'negative_n': int(neg.sum()), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'recall': frac(tp, tp + fn), 'false_positive_rate': frac(fp, fp + tn), 'accuracy': frac(tp + tn, len(y)), 'threshold': threshold, 'group_n': len(set(groups)), 'by_negative_class': {}}
    for name in sorted(set(classes[neg])):
        take = neg & (classes == name)
        count = int(take.sum())
        wrong = int(pred[take].sum())
        output['by_negative_class'][str(name)] = {'n': count, 'fp': wrong, 'false_positive_rate': frac(wrong, count)}
    birds = neg & np.array(['bird' in name for name in classes])
    for name, take in [('birds', birds), ('other_negatives', neg & ~birds)]:
        count = int(take.sum())
        wrong = int(pred[take].sum())
        output[name] = {'n': count, 'fp': wrong, 'false_positive_rate': frac(wrong, count)}
    return output

def bootstrap_comparison(y, frame_pred, gru_pred, groups, count, seed):
    names = sorted(set(groups))
    members = [np.flatnonzero(groups == g) for g in names]
    rng = np.random.default_rng(seed)
    samples = {'fpr_change_gru_minus_frame': [], 'recall_change_gru_minus_frame': [], 'relative_fp_reduction': []}
    for _ in range(count):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        pos, neg = (y[ix] == 1, y[ix] == 0)
        if neg.any():
            a, b = (float(frame_pred[ix][neg].mean()), float(gru_pred[ix][neg].mean()))
            samples['fpr_change_gru_minus_frame'].append(b - a)
            if a:
                samples['relative_fp_reduction'].append((a - b) / a)
        if pos.any():
            samples['recall_change_gru_minus_frame'].append(float(gru_pred[ix][pos].mean() - frame_pred[ix][pos].mean()))
    return {'method': 'paired unstratified percentile bootstrap resampling whole test groups; descriptive, conditional on recovered groups and split', 'replicates': count, 'group_n': len(names), 'intervals': {k: {'n_valid': len(v), 'p2_5': float(np.percentile(v, 2.5)) if v else None, 'p97_5': float(np.percentile(v, 97.5)) if v else None} for k, v in samples.items()}}
