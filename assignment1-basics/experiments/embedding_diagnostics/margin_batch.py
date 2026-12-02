"""Paired margin and anchor-count experiment. Launch as a module from assignment1-basics."""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from .margin_batch_report import write_report
from .run import HERE, draw, plot, run_condition
from cs336_basics.graph import build_shared_pretext_graph
from cs336_basics.graph_loss import GraphTripletLoss
from cs336_basics.utils import get_batch
from train_loop import Config, load_token_prefix

REFERENCE = HERE / 'results' / '20261201-123534-239091'


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def paired_batches(graph, cfg, seed, held):
    batches = {}
    for size, stream in [(64,1000), (192,2000)]:
        torch.manual_seed(seed + stream)
        batches[size] = []
        for _ in range(cfg.trainer.max_iteration):
            anchors, positives, negatives = draw(graph, size, cfg.graph.num_negatives, cfg.model.vocab_size)
            for i,(x,y,ns) in enumerate(zip(anchors.tolist(), positives.tolist(), negatives.tolist())):
                for j,z in enumerate(ns):
                    while (x,y,z) in held:
                        assert size == 192, 'Reference batch differs from prior study'
                        z = graph.sample_negatives(anchors[i:i+1], positives[i:i+1], cfg.model.vocab_size, 1).item()
                        negatives[i,j] = z
            batches[size].append((anchors,positives,negatives))
    batches[256] = [tuple(torch.cat(pair) for pair in zip(s,e)) for s,e in zip(batches[64],batches[192])]
    return batches


def main():
    settings = yaml.safe_load((REFERENCE / 'setup.yaml').read_bytes())
    settings['conditions'] = {f'm={m}, anchors={b}': dict(weight=10, margin=m, anchors=b)
                              for b in [64, 256] for m in [0.1, 0.3]}
    out = HERE / 'results' / ('margin-batch-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    (out / 'setup.yaml').write_text(yaml.safe_dump(settings, sort_keys=False))
    cfg = Config(settings)
    print(out, flush=True)
    torch.set_num_threads(cfg.cpu_threads)
    train, _ = load_token_prefix(cfg.data.train_path, cfg.data.train_token_limit, cfg.model.context_length)
    val, _ = load_token_prefix(cfg.data.val_path, cfg.data.val_token_limit, cfg.model.context_length)
    rng = np.random.default_rng(cfg.validation_seed)
    valid = [get_batch(val, cfg.trainer.batch_size, cfg.model.context_length, cfg.device, rng=rng)
             for _ in range(cfg.trainer.val_batches)]
    graph = GraphTripletLoss(build_shared_pretext_graph(train[:cfg.graph.token_limit], cfg.graph.context_length,
                                                       max_successors=cfg.graph.max_successors))
    probe_bytes = (REFERENCE/'probe.csv').read_bytes()
    (out/'probe.csv').write_bytes(probe_bytes)
    ids = np.loadtxt(out/'probe.csv', delimiter=',', skiprows=1, dtype=int)
    a,p,n = torch.from_numpy(ids.T)
    probe = a,p,n[:,None]
    held = set(map(tuple,ids))
    rows, coverage = [], []
    for seed in cfg.seeds:
        batches = paired_batches(graph, cfg, seed, held)
        for name,cond in cfg.conditions.items():
            batch = batches[cond.anchors]
            counts = torch.bincount(torch.cat([v[0] for v in batch]), minlength=cfg.model.vocab_size)
            def summarize(gaps):
                for label,mask in [('0',counts==0),('1-2',(counts>=1)&(counts<=2)),('3+',counts>=3)]:
                    subset = gaps[mask[a]]
                    coverage.append(dict(seed=seed,condition=name,exposures=label,
                                         graph_anchors=mask[graph.anchors].sum().item(),probe_count=len(subset),
                                         correct=(subset>0).sum().item()))
            run = run_condition(seed,name,cfg,train,graph,batch,valid,probe,final_probe=summarize)
            rows.extend(run)
            save_csv(out/'metrics.csv',rows)
            save_csv(out/'coverage.csv',coverage)
            print(seed,name,run[-1]['rank_accuracy'],run[-1]['validation_loss'],flush=True)
    plot(rows,cfg,out/'curves.png')
    write_report(out, REFERENCE)


if __name__ == '__main__':
    main()
