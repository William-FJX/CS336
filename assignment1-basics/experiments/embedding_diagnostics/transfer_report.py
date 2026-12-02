import numpy as np
from .margin_batch import save_csv


def write_report(out):
    obs=np.load(out/'observations.npz')
    seeds=range(3)
    base=np.stack([obs[f'loss_{s}_baseline'] for s in seeds])
    graph=np.stack([obs[f'loss_{s}_graph'] for s in seeds])
    diff=graph-base
    assert diff.shape==(3,4096,32) and np.isfinite(diff).all()
    freq=obs['frequencies'][obs['inputs']]
    member=obs['in_graph'][obs['inputs']]
    rows=[]
    rng=np.random.default_rng(3404)
    draws=rng.integers(4096,size=(1500,4096))
    def add(label,mask):
        count=mask.sum(axis=1)
        if not count.sum():
            rows.append(dict(group=label,positions=0,share=0,baseline=None,graph=None,delta=None,lo=None,hi=None,seed_deltas=''))
            return
        summed=(diff.astype('float64').mean(axis=0)*mask).sum(axis=1)
        totals=count[draws].sum(axis=1)
        sample=summed[draws].sum(axis=1)[totals>0]/totals[totals>0]
        lo,hi=np.quantile(sample,[.025,.975])
        rows.append(dict(group=label,positions=int(count.sum()),share=float(mask.mean()),
                         baseline=float(base[:,mask].mean(dtype='float64')),graph=float(graph[:,mask].mean(dtype='float64')),
                         delta=float(summed.sum()/count.sum()),lo=lo,hi=hi,
                         seed_deltas=' / '.join(f'{d:+.5f}' for d in diff[:,mask].mean(axis=1,dtype='float64'))))
    add('All',np.ones_like(member))
    bands=[('0–99',freq<100),('100–999',(freq>=100)&(freq<1000)),('1,000–9,999',(freq>=1000)&(freq<10000)),('10,000+',freq>=10000)]
    for label,mask in bands:
        add(label,mask)
    add('Graph neighbor',member)
    add('No graph neighbor',~member)
    for label,mask in bands:
        for sub,m in [('in graph',member),('outside graph',~member)]:
            add(label+' '+sub,mask&m)
    assert sum(r['positions'] for r in rows[1:5])==freq.size
    save_csv(out/'token_groups.csv',rows)
    ok=obs['hard']>=0
    report=['# Does better graph ranking transfer to next-token prediction?','',
            'Six CPU runs compare baseline with fixed margin 0.1, graph weight 10 and 256 anchors. Within each of three seeds the two models share initialization and train on identical text for 200 updates. Each model sees 51,200 predicted targets from the first 10M TinyStories training tokens. The two-token left-context graph uses the first 5M tokens.','',
            '## Experiment 2. Uniform versus plausible negatives','',
            'For each reserved anchor and positive, select one two-token training prefix that was observed immediately before both. The trained seed-0 baseline proposes its 20 most probable next tokens given just this prefix. Uniformly draw one eligible candidate from that list, excluding the anchor, positive, original random negative, training triples across all three seeds, and candidates tied for the strongest edge. A plausible negative can still be a weaker graph neighbor. All six models use the same triples. Both probes retain exactly the same eligible anchor–positive pairs. The score measures input-embedding distances, while the baseline output scores select candidates.','',
            f'{ok.sum():,} of {len(ok):,} pairs were eligible. Across them, median baseline next-token probability was {np.median(obs["random_probability"]):.5%} for the original negative and {np.median(obs["hard_probability"]):.3%} for the plausible negative. The baseline proposer is also one of the evaluated models, so this probe is conditional on its choices.','',
            '| Negative | Baseline ranking | Graph ranking | Gain, percentage points | Gain by seed (0 / 1 / 2) |','|---|---:|---:|---:|---|']
    gains={}
    for mode in ['uniform','plausible']:
        acc=lambda name: np.array([(obs[f'gaps_{s}_{name}_{mode}']>0).mean() for s in seeds])
        b,g=acc('baseline'),acc('graph')
        gains[mode]=100*(g-b)
        report.append(f'| {mode} | {b.mean():.2%} | {g.mean():.2%} | {gains[mode].mean():+.2f} | '+ ' / '.join(f'{x:+.2f}' for x in gains[mode])+' |')
    report+=['',f'The graph advantage changes by {(gains["plausible"]-gains["uniform"]).mean():+.2f} percentage points when the negative is plausible. This test measures whether the ordering transfers to stronger candidates. It does not measure whether the language model assigns the right next-token probability.','',
             '## Experiment 3. Paired validation loss by input-token frequency','',
             'Score 4,096 fixed, randomly selected nonoverlapping windows of 32 positions from the validation prefix (131,072 positions). Save both models’ next-token cross-entropies at each position. Group by the frequency of the **input token at that position** in the 10M-token training pool, and by whether it has a graph neighbor. Negative differences favor graph training. Frequency bins and graph membership overlap; see token_groups.csv for their intersections.','',
             '| Input group | Positions | Share | Graph − baseline loss | 95% window interval | Differences by seed |','|---|---:|---:|---:|---|']
    for r in rows[:7]:
        if r['positions']:
            report.append(f"| {r['group']} | {r['positions']:,} | {r['share']:.2%} | {r['delta']:+.5f} | [{r['lo']:+.5f}, {r['hi']:+.5f}] | {r['seed_deltas']} |")
        else:
            report.append(f"| {r['group']} | 0 | 0% | — | — | — |")
    report+=['', 'Intervals resample the same validation windows for both models (1,500 paired bootstrap draws, averaging the three seeds first). They describe passage sampling conditional on these seeds. Windows from one story can be correlated. Sparse groups and multiple exploratory comparisons warrant caution.','',
             '## Setup and reproducibility','',
             'The original fixed probe and paired graph batch streams come from the previous 256-anchor experiment. Random seeds for shared-prefix selection, validation windows, negative selection and bootstrap are 3401, 3402, 3403 and 3404. Model seeds are 0, 1 and 2. The auxiliary objective applies only to input embeddings. All comparisons above use final weights. The larger validation panel is separate from the 40 monitoring batches.','',
             '[Model and training settings](setup.yaml) · [Ranking by seed](ranking.csv) · [Frequency and membership groups](token_groups.csv) · [Per-position losses, probe IDs and samples](observations.npz)','',
             'Run from assignment1-basics with `.venv/bin/python -m experiments.embedding_diagnostics.transfer`.']
    (out/'results.md').write_text('\n'.join(report)+'\n')
