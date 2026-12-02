import csv
import numpy as np
from .margin_batch import save_csv


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_report(out):
    a=np.load(out/'paired_losses.npz')
    rank=read(out/'ranking.csv')
    grads=read(out/'gradient_check.csv')
    mask=a['prefix_mask']
    assert mask.shape==(4096,32) and not mask[:,0].any() and 0<mask.sum()<mask.size
    names=('baseline','input','output')
    losses={n:np.stack([a[f'{n}_{s}'] for s in range(3)]).astype('float64') for n in names}
    assert all(np.isfinite(v).all() for v in losses.values())
    sample=np.random.default_rng(6041).integers(len(mask),size=(1500,len(mask)))
    rows=[]
    text=['# Where should the graph loss act?', '',
          '## Design','',
          'Change the table used by the graph triplet loss. Train the same untied Transformer on TinyStories under three conditions: baseline (language-model loss alone), input graph loss, and output graph loss. Both graph conditions use fixed margin 0.1, weight 10, 256 anchors and 8 negatives per anchor. Pair model initialization, text and graph batches by seed (0, 1, 2). Train for 200 updates, 8 sequences × 32 predictions each, drawn from a 10M-token pool. Build the shared two-token left-context graph from its first 5M tokens.','',
          'Score all models on identical 4,096 held-out windows × 32 next-token targets. For the prefix subgroup, use only positions where two tokens are visible in the window and that prefix had at least two distinct successors in the graph corpus. First positions still count toward the overall loss. This rule uses only visible input and training statistics. Probe ranking uses the same 2,000 reserved ordered graph triples for both tables.','',
          '## What is structurally different?','',
          'There are two independent 10,000 × 64 parameter tables. Input is a lookup: x = E[token_id]. The Transformer turns the prefix into a contextual vector h. Output is a matrix multiplication: score(i) = h · W[i] for every possible next token i. The output row for a word judges whether it should come next. Its input row describes it after it appears.','',
          'For target y, next-token cross-entropy sends (p_i − 1[i=y])h to each output row as its gradient. Gradient descent raises the correct row’s alignment with h and reduces competing scores for that context. Gradients also travel back through h and the Transformer to the rows looked up in the input. The graph loss compares row directions within one table. When the positive–negative cosine gap falls below the margin, the auxiliary gradient favors increasing that gap. It has a direct gradient only for the chosen table; the language-model objective and subsequent updates can change both.','',
          '## Results at update 200','',
          '| Condition | Input ranking | Output ranking | Overall LM loss | Multiple-successor prefix loss |',
          '|---|---:|---:|---:|---:|']
    for n in names:
        def accuracy(t):
            return np.mean([float(r['accuracy']) for r in rank if r['model']==n and r['table']==t])
        text.append(f'| {n} | {accuracy("input"):.2%} | {accuracy("output"):.2%} | {losses[n].mean():.5f} | {losses[n][:,mask].mean():.5f} |')
    text+=['',f'The prefix subgroup contains {mask.sum():,} of {mask.size:,} positions ({mask.mean():.2%} of all). Lower cross-entropy means higher geometric-mean probability assigned to the true next token. Higher ranking means the graph positive is closer than a random negative in the table being evaluated.','',
           '| Paired change in loss | Positions | Mean change | Changes by seed | 95% interval over windows |','|---|---|---:|---|---|']
    for l,r in [('baseline','input'),('baseline','output'),('input','output')]:
        for label,m in [('all',np.ones_like(mask)),('prefix',mask)]:
            delta=losses[r]-losses[l]
            v=delta[:,m].mean(axis=1)
            numer=(delta.mean(axis=0)*m).sum(axis=1)
            denom=m.sum(axis=1)
            boot=numer[sample].sum(axis=1)/denom[sample].sum(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            per=' / '.join(f'{z:+.5f}' for z in v)
            text.append(f'| {r} − {l} | {label} | {v.mean():+.5f} | {per} | [{lo:+.5f}, {hi:+.5f}] |')
            rows.append(dict(condition=r,reference=l,positions=label,delta=v.mean(),seed_deltas=per,lo=lo,hi=hi))
    text+=['','The bootstrap resamples paired windows after averaging seeds. Its interval describes window variation conditional on these models. It does not estimate variation across future training seeds or corpora.','',
           '## Gradient check at initialization','',
           '| Table | Average row norm | Raw graph gradient norm, first batch | Direct graph gradient on other table |',
           '|---|---:|---:|---|']
    for n in names[1:]:
        g=[r for r in grads if r['placement']==n]
        text.append(f"| {n} | {np.mean([float(r['row_norm']) for r in g]):.4f} | {np.mean([float(r['raw_graph_grad_norm']) for r in g]):.4f} | None |")
    text+=['','The rows have different initialization scales. An identical graph-loss weight can produce different gradient magnitudes even with the same cosine-based margin. The gradient check uses the unweighted auxiliary loss before clipping or AdamW. An equal-weight comparison tests moving the existing loss as configured.','',
           '[Setup](setup.yaml) · [Per-seed rankings](ranking.csv) · [Paired loss differences](comparisons.csv) · [Gradient checks](gradient_check.csv) · [History](history.csv) · [Per-position losses](paired_losses.npz)','',
           'Reproduce from assignment1-basics with `.venv/bin/python -m experiments.embedding_diagnostics.placement`.']
    save_csv(out/'comparisons.csv',rows)
    (out/'results.md').write_text('\n'.join(text)+'\n')
