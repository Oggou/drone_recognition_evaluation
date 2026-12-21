# Drone recognition from short video clips

When a clip starts with a distant moving object, how many frames help distinguish a drone from a bird? This experiment compares two classifiers on the same sequence of precomputed frame embeddings.

The **frame model** averages independent frame probabilities. The **GRU** reads the observed prefix in order and uses its last prediction. Both see one frame, half a clip and the full clip. Neither receives future frames at an early decision point.

## What the recurrent model traded away

At the two-second mark, the GRU reduced false positives in one of three seeds. On that seed it also missed 20% of the positive examples. No seed passed the joint screen at 16 frames.

| Seed | Frame false positives | GRU false positives | Frame recall | GRU recall |
|---|---:|---:|---:|---:|
| 17 | 15 | 16 | 100% | 86.7% |
| 29 | 12 | 14 | 100% | 100% |
| 43 | 23 | 8 | 100% | 80% |

[All four prefix lengths](results/prefixes.csv) · [Group bootstrap intervals](results/training_summary.json)

The evaluation used 42 sources in 25 proxy groups. Ground-truth crops bypass detection and tracking. The uncertainty estimates condition on fitted heads and this split.

## Run the comparison on CPU

```sh
python -m pip install -r requirements.txt
python evaluate.py --demo
```

The demo generates 96 synthetic clips across 24 groups. Look for `birds`, `other_negatives` and `full_clip` in the JSON output. The example exercises the measurement pipeline. Its scores have no bearing on real aircraft recognition.

## Evaluate your own embeddings

`python evaluate.py --npz clips.npz` reads a NumPy archive without pickled objects.

| Array | Expected contents |
|---|---|
| `x` | Finite floating-point embeddings shaped [clips, frames, features] |
| `y` | One binary target per clip, 1 for a drone |
| `label` | Unicode class names. Bird labels should contain lowercase `bird` |
| `group` | Source identifier shared by related clips |
| `split` | Unicode values `fit`, `calibration` or `evaluation` |

[The runner](evaluate.py) rejects overlapping source groups and computes normalization statistics on the fit split. Each model and prefix gets a calibration threshold targeting 95% recall. Report the **achieved recall** alongside false positives on the evaluation split.

[heads.py](heads.py) includes a paired bootstrap for the full-clip comparison. It resamples whole evaluation groups, preserving the correspondence between models. The intervals condition on this fitted pair of models and the chosen split.
