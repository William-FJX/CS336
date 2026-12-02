from statistics import mean
import csv

import yaml


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_report(out):
    config=yaml.safe_load((out/'setup.yaml').read_text())
    metrics=read(out/'metrics.csv')
    margins=read(out/'margins.csv')
    steps=config['measurement_updates']
    seeds=config['seeds']
    assert len(metrics)==len(config['conditions'])*len(seeds)*len(steps)
    data={(r['condition'],int(r['seed']),int(r['update'])):r for r in metrics}
    def final(name,metric):
        return [float(data[name,seed,steps[-1]][metric]) for seed in seeds]
    text=['# Calibrating the logarithmic triplet margin','',
          '## Experiment','',
          'Use m = ln(1 + (Δ/s)²), with Δ equal to the positive minus negative edge-count difference divided by the total edge count of the training graph. For a given positive Δ, a smaller s produces a larger margin. The hinge penalty is max(0, m − cosine gap).',
          '',
          '1. Build the shared-left-context graph from the first 5M training tokens. Reproduce the 256-anchor training batches from the previous study. Sample the strongest neighbor (uniform tie-breaking) and eight random negatives per anchor, excluding the anchor and chosen positive. Reserve the same 2,000 evaluation triples as before.',
          '2. Use all 1,228,800 training triplet draws across three seeds (including repetitions) to calibrate. Use bisection to choose s so the mean margin over those draws equals 0.05, 0.10, or 0.20. Freeze each scale before training. Evaluation triples and validation losses play no role in choosing s.',
          '3. Train each condition from scratch on CPU with seeds 0, 1, and 2. Within a seed all models share initialization, training text, graph draws, and validation passages. Train 200 updates at graph-loss weight 10, with 256 anchors per update. Each model predicts 51,200 training targets sampled from the 10M-token pool. The fixed validation set has 10,240 predicted positions.',
          '4. Compare the calibrated 0.10 mean with fixed 0.10 to isolate the effect of giving different margins to different edges. The other two means vary the strength. The original s = 10 is the same-formula control. A fresh fixed control is included in the paired comparison. Deviations from the archived control are recorded in prior_control_differences.csv.',
          '', '## Distribution of assigned training margins','',
          '| Condition | s | Mean | Median | 95th percentile | Maximum | Above 2 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in margins:
        scale=f"{float(r['scale']):.7g}" if r['scale'] else '—'
        text.append(f"| {r['condition']} | {scale} | "+' | '.join(f'{float(r[k]):.4g}' for k in ['mean','median','p95','maximum'])+f" | {float(r['fraction_above_two']):.2%} |")
    text.extend(['','## Results at update 200','',
                 'Ranking is the fraction of probe triples with positive cosine similarity greater than negative cosine similarity. The gap is the signed difference of those similarities. A higher rank and gap indicate more graph separation. Lower validation cross-entropy is better.',
                 '', '| Condition | Mean ranking | Ranking by seed (0 / 1 / 2) | Mean cosine gap | Mean validation loss | Loss by seed (0 / 1 / 2) |',
                 '|---|---:|---|---:|---:|---|'])
    for name in config['conditions']:
        ranks=final(name,'rank_accuracy')
        loss=final(name,'validation_loss')
        text.append(f"| {name} | {mean(ranks):.2%} | "+' / '.join(f'{v:.2%}' for v in ranks)+
                    f" | {mean(final(name,'mean_gap')):.6f} | {mean(loss):.6f} | "+' / '.join(f'{v:.5f}' for v in loss)+' |')
    differences=[x-y for x,y in zip(final('mean 0.1','rank_accuracy'),final('fixed 0.1','rank_accuracy'))]
    losses=[x-y for x,y in zip(final('mean 0.1','validation_loss'),final('fixed 0.1','validation_loss'))]
    text.extend(['','## Reading the comparison','',
                 f"At equal mean margin, the edge-dependent formula changed ranking by {100*mean(differences):+.2f} percentage points and validation loss by {mean(losses):+.5f} relative to fixed 0.1. It improved ranking in {sum(v>0 for v in differences)}/3 seeds and reduced validation loss in {sum(v<0 for v in losses)}/3.",
                 'The median describes a typical triplet, while the mean can be dominated by a small number of strong edges. The cosine gap is at most 2, so any margin above 2 is individually unattainable. The training objective used the uncapped formula throughout.',
                 'Differences here describe three short runs per setting on one graph, one fixed probe, and one validation sample. Training got the same triplets in all conditions. The maximum ranking across tested scales is exploratory.',
                 '', '[Learning curves](curves.png) · [Per-update results](metrics.csv) · [Margin statistics](margins.csv) · [Full settings](setup.yaml)',
                 '', 'Reproduce from assignment1-basics with `.venv/bin/python -m experiments.embedding_diagnostics.scale_sweep`.'])
    (out/'results.md').write_text('\n'.join(text)+'\n')
