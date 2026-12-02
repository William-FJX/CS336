"""Summarize the paired margin-by-batch comparison and verify its reference."""
import csv
from itertools import product
from statistics import mean

import yaml


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_report(out, reference):
    cfg = yaml.safe_load((out/'setup.yaml').read_bytes())
    rows = read_rows(out/'metrics.csv')
    coverage = read_rows(out/'coverage.csv')
    seeds, labels = cfg['seeds'], list(cfg['conditions'])
    a,b,c,d = labels
    steps = cfg['measurement_updates']
    assert (out/'probe.csv').read_bytes() == (reference/'probe.csv').read_bytes()
    data = {(int(r['seed']),r['condition'],int(r['update'])):r for r in rows}
    assert len(data)==len(rows)==len(seeds)*len(labels)*len(steps)
    assert set(data)==set(product(seeds,labels,steps))
    for r in read_rows(reference/'metrics.csv'):
        if r['condition']=='fixed':
            actual=data[int(r['seed']),a,int(r['update'])]
            for key in ['rank_accuracy','mean_gap','validation_loss']:
                assert r[key]==actual[key], (r,actual)
    for seed,label in product(seeds,labels):
        subset=[r for r in coverage if int(r['seed'])==seed and r['condition']==label]
        assert sum(int(r['probe_count']) for r in subset)==cfg['probe_size']
        correct=sum(int(r['correct']) for r in subset)
        assert abs(correct/cfg['probe_size']-float(data[seed,label,steps[-1]]['rank_accuracy']))<1e-7

    def values(label,key):
        return [float(data[s,label,steps[-1]][key]) for s in seeds]
    report = ['# Margin and anchor batch size on TinyStories', '',
              '## Results after 200 updates', '',
              'Mean across three paired training seeds. Higher graph ranking and cosine gap indicate better separation. Lower validation cross-entropy indicates better next-token prediction.', '',
              '| Condition | Ranking | Mean cosine gap | Validation loss | Ranking by seed (0 / 1 / 2) |',
              '|---|---:|---:|---:|---|']
    for label in labels:
        ranks=values(label,'rank_accuracy')
        per_seed=' / '.join(f'{v:.2%}' for v in ranks)
        report.append(f"| {label} | {mean(ranks):.2%} | {mean(values(label,'mean_gap')):.5f} | {mean(values(label,'validation_loss')):.5f} | {per_seed} |")
    report.extend(['','## Paired comparisons','',
                   'Differences are the second condition minus the first, using the same seed. A positive ranking difference and a negative loss difference favor the second condition.', '',
                   '| Change | Ranking difference (percentage points) | Seeds with higher ranking | Val loss difference | Seeds with lower loss |',
                   '|---|---:|---:|---:|---:|'])
    for left,right in [(a,b),(a,c),(b,d),(c,d),(a,d)]:
        def differences(key):
            return [y-x for x,y in zip(values(left,key),values(right,key))]
        rank,loss=differences('rank_accuracy'),differences('validation_loss')
        report.append(f"| {left} → {right} | {100*mean(rank):+.2f} | {sum(x>0 for x in rank)}/3 | {mean(loss):+.5f} | {sum(x<0 for x in loss)}/3 |")
    report.extend(['','## Does the number of anchor draws matter?','',
                   'Group each evaluation triplet by the number of draws of its anchor in that seed. Cells give ranking accuracy and the number of triplet observations pooled across the three seeds. The same probe is reused, and an anchor with zero draws may still be trained as a positive, negative, or input token.', '',
                   '| Condition | 0 draws | 1–2 draws | 3+ draws | Graph anchors drawn at least once (mean) |',
                   '|---|---:|---:|---:|---:|'])
    for label in labels:
        subset=[r for r in coverage if r['condition']==label]
        cells=[]
        for band in ['0','1-2','3+']:
            records=[r for r in subset if r['exposures']==band]
            total=sum(int(r['probe_count']) for r in records)
            correct=sum(int(r['correct']) for r in records)
            cells.append(f'{correct/total:.1%} ({total:,})' if total else 'No observations')
        proportion=sum(int(r['graph_anchors']) for r in subset if r['exposures']!='0')/sum(int(r['graph_anchors']) for r in subset)
        report.append('| '+ ' | '.join([label,*cells,f'{proportion:.2%}'])+' |')
    report.extend(['','## Design and reproduction','',
        '1. Use the original fixed 2,000 evaluation triplets and the same 40 validation batches (10,240 next-token targets). The triplets belong to the training graph, but the exact ordered test triples are excluded from all graph-training batches.',
        '2. Train four conditions at 200 updates each with seeds 0, 1, and 2. Match initial model parameters, text batches, and validation passages within each seed. Each model predicts 51,200 training tokens from the 10M-token pool. Build the two-token shared-left-context graph from the first 5M. Keep graph loss weight 10 and eight negatives per anchor.',
        '3. At each update the 256-anchor condition contains the same 64 draws as the reference plus 192 extra draws. Use identical triplets for both margins at each size. This separates the effect of increasing the margin from increasing the number of graph examples per update. The larger batch also averages over more samples and costs more graph compute.',
        '4. Evaluate ranking (fraction with positive cosine greater than negative cosine), mean cosine gap, and validation loss every 25 updates. Reproduce the earlier 0.1/64 results as a check: ranking, gap, and validation loss match at all nine measurements in all three seeds.',
        '5. Read the paired comparisons and exposure groups together. The groups are observational and their membership changes with batch size. Very small groups are noisy. Three seeds on one graph and one set of passages cannot establish a population-wide language-model gain.', '',
        '[Curves](curves.png) · [Full metrics](metrics.csv) · [Coverage counts](coverage.csv) · [Resolved settings](setup.yaml) · [Probe IDs](probe.csv)', '',
        'Reproduce from assignment1-basics with `.venv/bin/python -m experiments.embedding_diagnostics.margin_batch`. The condition-specific anchors setting determines each graph batch size. The text batch size stays at eight.', '',
        '## Full setup','', '```yaml',(out/'setup.yaml').read_text().rstrip(),'```',''])
    (out/'results.md').write_text('\n'.join(report))
