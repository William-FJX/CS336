"""Write a stand-alone report from a completed diagnostic run."""
import csv
import json
import statistics
from itertools import product

import yaml


def make_report(out):
    cfg = yaml.safe_load((out / 'setup.yaml').read_bytes())
    info = json.loads((out / 'details.json').read_text())
    rows = {}
    with (out / 'metrics.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = int(row.pop('seed')), row.pop('condition'), int(row.pop('update'))
            if key in rows:
                raise ValueError(f'Duplicate observation {key}')
            rows[key] = {k: float(v) for k, v in row.items()}
    seeds, conds, steps = cfg['seeds'], cfg['conditions'], cfg['measurement_updates']
    assert set(rows) == set(product(seeds, conds, steps))
    first, last = steps[0], steps[-1]
    metrics = ('rank_accuracy', 'mean_gap', 'validation_loss')
    for seed, cond in product(seeds, conds):
        assert all(rows[seed, cond, first][k] == rows[seed, 'baseline', first][k] for k in metrics)

    def avg(cond, step, key):
        return statistics.mean(rows[s, cond, step][key] for s in seeds)

    def rank_change(cond):
        return 100 * (avg(cond, last, 'rank_accuracy') - avg(cond, first, 'rank_accuracy'))

    def difference(left, right, key):
        return avg(left, last, key) - avg(right, last, key)

    def wins(left, right, key, direction):
        return sum(direction * (rows[s, left, last][key] - rows[s, right, last][key]) > 0 for s in seeds)

    init_rank = avg('baseline', first, 'rank_accuracy') * 100
    max_diff = {k: max(abs(rows[s, 'current', t][k] - rows[s, 'zero', t][k])
                       for s, t in product(seeds, steps)) for k in metrics}
    report = f"""# Does the graph teach the input embeddings anything new?

## Results at update {last}

Each row is the mean across the same {len(seeds)} training seeds. Rank accuracy is the percentage of probe triplets where the anchor is closer to its graph positive than to its negative. Higher rank accuracy and cosine gap are better for the graph task. Lower validation cross-entropy is better for next-token prediction.

| Condition | Graph weight | Graph ranking | Mean cosine gap | Triplets with gap below 0.1 | Validation loss |
|---|---:|---:|---:|---:|---:|
"""
    for c in conds:
        report += (f"| {c} | {conds[c]['weight']} | {avg(c,last,'rank_accuracy'):.2%} | "
                   f"{avg(c,last,'mean_gap'):.6f} | {avg(c,last,'below_point_one'):.2%} | "
                   f"{avg(c,last,'validation_loss'):.6f} |\n")
    report += f"""
## Experiment 1. Does ordinary training already learn the graph?

1. Initialize the same Transformer twice within each seed. Train one with next-token cross-entropy alone and one with cross-entropy plus ten times the current graph loss. This isolates the addition of the graph objective.
2. Measure both models before training and during training on the same {cfg['probe_size']:,} triplets. Compute gap = cosine(anchor, positive) − cosine(anchor, negative). Rank accuracy measures how often the sign is correct. Mean gap also detects changes when a pair already ranks correctly.
3. Compare the changes from initialization. Similar, substantial gains in both conditions would support the baseline already learning this relationship. A larger gain with the graph would show that it teaches additional structure. Check validation separately to see whether that helps predict the next token.

**Observed.** Mean initial ranking was {init_rank:.2f}%. Baseline ranking changed by {rank_change('baseline'):+.2f} percentage points. Current-margin ranking changed by {rank_change('current'):+.2f} points. The graph finished {100*difference('current','baseline','rank_accuracy'):+.2f} points relative to baseline and ranked positives better in {wins('current','baseline','rank_accuracy',1)}/{len(seeds)} seeds. The paired mean change in validation loss was {difference('current','baseline','validation_loss'):+.6f}, with lower loss in {wins('current','baseline','validation_loss',-1)}/{len(seeds)} seeds.

## Experiment 2. Does the current margin act like zero?

1. Keep graph weight 10 and use the exact same training triplets and optimizer batches for current, zero, and fixed margins within each seed. The current model from Experiment 1 doubles as a control here.
2. In all three conditions, train with the mean positive part of (margin − cosine gap). Current uses log(1 + (delta / {cfg['graph']['margin_scale']:g})²), where delta = (anchor–positive edge count − anchor–negative edge count) / total graph edge count, counting multiplicities. Zero requires correct ordering. Fixed 0.1 asks for a measurable separation and tests whether the model responds to a larger margin.
3. Compare current with zero across checkpoints. Similar trajectories indicate that the edge counts contribute very little through the margin under these settings. Next compare fixed with zero. A larger mean gap or fewer triplets below 0.1 demonstrates a response to the required separation. Use the same 0.1 threshold for this comparison across conditions. Their own training thresholds differ.

**Example.** Suppose the anchor has cosine similarity 0.30 with its positive and 0.24 with its negative. The gap is 0.06. The zero-margin loss is already 0. The 0.1-margin loss is still 0.04, so this triplet continues to push the embeddings apart in similarity. This is why the fixed-margin condition is a useful check.

**Observed.** Across probe triplets, the current margin had median {info['margin_median']:.3g}, 95th percentile {info['margin_p95']:.3g}, and maximum {info['margin_max']:.3g}. Across all recorded seeds and updates, the largest absolute current–zero differences were {100*max_diff['rank_accuracy']:.8g} percentage points for ranking, {max_diff['mean_gap']:.8g} for mean gap, and {max_diff['validation_loss']:.8g} for validation loss. Fixed 0.1 changed the final mean gap by {difference('fixed','zero','mean_gap'):+.6f} relative to zero, the fraction below 0.1 by {100*difference('fixed','zero','below_point_one'):+.2f} percentage points, and validation loss by {difference('fixed','zero','validation_loss'):+.6f}. Even at zero margin the graph still determines the positive token.

## Paired results by seed

| Seed | Condition | Ranking before | Ranking after | Gap after | Validation loss after |
|---:|---|---:|---:|---:|---:|
"""
    for s,c in product(seeds, conds):
        a,b = rows[s,c,first],rows[s,c,last]
        report += f"| {s} | {c} | {a['rank_accuracy']:.2%} | {b['rank_accuracy']:.2%} | {b['mean_gap']:.6f} | {b['validation_loss']:.6f} |\n"
    report += f"""
## Setup and interpretation limits

- TinyStories BPE, CPU. Train from scratch for {last} updates per model. Each update uses {cfg['trainer']['batch_size']} sequences × {cfg['model']['context_length']} predictions. This gives {last*cfg['trainer']['batch_size']*cfg['model']['context_length']:,} predictions per model from a {cfg['data']['train_token_limit']:,}-token pool.
- Build the undirected graph once from the first {cfg['graph']['token_limit']:,} training tokens. Two distinct targets earn one edge count per distinct shared two-token left context. The graph has {info['edge_count']:,} distinct edges, total edge weight {info['edge_count_sum']:,}, and {info['anchors']:,} possible anchors.
- Sample anchors uniformly and break ties among strongest neighbors uniformly. Draw {cfg['graph']['num_negatives']} uniform vocabulary negatives per anchor, excluding the anchor and chosen positive. Other neighbors are eligible. Model initialization and text draws are paired by seed. Graph training draws are pregenerated with seed = model seed + 1000.
- Use one fixed set of {cfg['probe_size']:,} unique ordered evaluation triplets across all models and checkpoints. Exact probe triples are excluded from all graph training draws. Anchor tokens and positive edges can recur in training, so this measures transfer to fresh triples on the same graph. Generalization to a new corpus or graph remains untested.
- Average validation cross-entropy over the same {cfg['trainer']['val_batches']} batches ({cfg['trainer']['val_batches']*cfg['trainer']['batch_size']*cfg['model']['context_length']:,} predicted positions) from the held-out {cfg['data']['val_token_limit']:,}-token pool for every model and checkpoint. This makes paired differences easier to see. Absolute values can differ from earlier runs that drew fresh validation batches.
- Training uses seeds {seeds}. Measurements are taken at updates {steps}. Compare paired differences by seed. Checkpoints along a curve are correlated. The evidence applies to these short runs and this validation sample.
- Software: Python {info['python']}, PyTorch {info['torch']}, NumPy {info['numpy']}. Each run uses the repository's Transformer, next-token cross-entropy, AdamW, clipping, and cosine schedule. Seeds and all numerical settings are below.

![Mean trajectories across seeds](curves.png)

[Per-seed measurements](metrics.csv) · [Probe token IDs](probe.csv) · [Exact settings](setup.yaml) · [Graph and environment details](details.json)

From the assignment1-basics directory, reproduce with `.venv/bin/python -m experiments.embedding_diagnostics.run`. Each invocation creates a new timestamped results folder.

## Exact run settings

```yaml
{(out/'setup.yaml').read_text().rstrip()}
```
"""
    (out / 'results.md').write_text(report)
