"""Run from assignment1-basics with .venv/bin/python -m experiments.embedding_diagnostics.run."""
import csv
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from matplotlib.figure import Figure
from torch.nn import functional as F

from cs336_basics.graph import build_shared_pretext_graph
from cs336_basics.graph_loss import GraphTripletLoss
from cs336_basics.utils import cross_entropy_loss, get_batch, get_lr_cosine_schedule, gradient_clipping
from .report import make_report
from train_loop import Config, build_model, build_optimizer, load_token_prefix

HERE = Path(__file__).resolve().parent


def draw(graph, count, negatives, vocab):
    a = graph.sample_anchors(count)
    p = graph.choose_strongest_neighbors(a)
    n = graph.sample_negatives(a, p, vocab, negatives)
    return a, p, n


def cosine_gap(weights, a, p, n):
    anchor_vectors = weights[a]
    pos = F.cosine_similarity(anchor_vectors, weights[p], dim=-1)
    neg = F.cosine_similarity(anchor_vectors[:, None], weights[n], dim=-1)
    return pos[:, None] - neg


def prepare_triplets(graph, cfg):
    batches, seen = {}, set()
    for seed in cfg.seeds:
        torch.manual_seed(seed + 1000)
        batches[seed] = []
        for _ in range(cfg.trainer.max_iteration):
            a, p, n = draw(graph, cfg.graph.batch_size, cfg.graph.num_negatives, cfg.model.vocab_size)
            batches[seed].append((a, p, n))
            for anchor, pos, negs in zip(a.tolist(), p.tolist(), n.tolist()):
                seen.update((anchor, pos, neg) for neg in negs)
    torch.manual_seed(cfg.probe_seed)
    probe = []
    while len(probe) < cfg.probe_size:
        a, p, n = draw(graph, 128, 1, cfg.model.vocab_size)
        for triplet in zip(a.tolist(), p.tolist(), n.flatten().tolist()):
            if triplet not in seen:
                probe.append(triplet)
                seen.add(triplet)
                if len(probe) == cfg.probe_size:
                    break
    a, p, n = torch.tensor(probe).T
    return batches, (a, p, n[:, None])


@torch.no_grad()
def measure(model, valid_batches, probe, current_margin, margin, weights=None):
    model.eval()
    gap = cosine_gap(model.token_embeddings.weight if weights is None else weights, *probe)
    losses = [cross_entropy_loss(model(x), y) for x, y in valid_batches]
    model.train()
    threshold = current_margin if margin == 'current' else margin
    return dict(rank_accuracy=(gap > 0).float().mean().item(), mean_gap=gap.mean().item(),
                violation_rate=(gap < threshold).float().mean().item(),
                below_point_one=(gap < 0.1).float().mean().item(),
                validation_loss=torch.stack(losses).mean().item())


def run_condition(seed, name, cfg, train, graph, batches, valid_batches, probe, final_probe=None, final_model=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg)
    cond = cfg.conditions[name]
    weights = model.lm_head.weight if cond.get('placement') == 'output' else model.token_embeddings.weight
    opt = build_optimizer(model, cfg)
    delta = graph.calculate_ratio_gap(*probe, weights)
    current_margin = torch.log1p((delta / graph.margin_scale).square())
    rows = []
    for step in range(cfg.trainer.max_iteration + 1):
        if step in cfg.measurement_updates:
            stats = measure(model, valid_batches, probe, current_margin, cond.margin, weights)
            rows.append(dict(seed=seed, condition=name, update=step, **stats))
        if step == cfg.trainer.max_iteration:
            break
        x, y = get_batch(train, cfg.trainer.batch_size, cfg.model.context_length, cfg.device, rng=rng)
        loss = cross_entropy_loss(model(x), y)
        if cond.weight:
            a, p, n = batches[step]
            gap = cosine_gap(weights, a, p, n)
            if cond.margin == 'current':
                delta = graph.calculate_ratio_gap(a, p, n, weights)
                margin = torch.log1p((delta / graph.margin_scale).square())
            else:
                margin = torch.full_like(gap, cond.margin)
            aux = (margin - gap).relu().mean()
            if step == 0 and name == 'current':
                reference = graph.calculate_triplet_loss(weights, a, p, n, delta)
                assert torch.equal(aux, reference)
                for_loss = torch.autograd.grad(aux, weights, retain_graph=True)[0]
                assert torch.equal(for_loss, torch.autograd.grad(reference, weights)[0])
            loss = loss + cond.weight * aux
        opt.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), cfg.optimizer.max_l2_norm)
        for group in opt.param_groups:
            group['lr'] = get_lr_cosine_schedule(step + 1, cfg.optimizer.max_lr, cfg.optimizer.min_lr,
                                                  cfg.optimizer.warmup_iters, cfg.optimizer.cosine_cycle_iters)
        opt.step()
    if final_model is not None:
        with torch.no_grad():
            final_model(model.eval())
    if final_probe is not None:
        with torch.no_grad():
            final_probe(cosine_gap(weights, *probe).flatten())
    return rows


def plot(rows, cfg, dest):
    fig = Figure(figsize=(13, 4), constrained_layout=True)
    panels = zip(fig.subplots(1, 3), ['rank_accuracy', 'mean_gap', 'validation_loss'],
                 ['Positive ranked above negative (%)', 'Average cosine gap', 'Validation LM loss'])
    for ax, key, label in panels:
        for name in cfg.conditions:
            mean = [np.mean([r[key] for r in rows if r['condition'] == name and r['update'] == t])
                    for t in cfg.measurement_updates]
            ax.plot(cfg.measurement_updates, np.array(mean) * (100 if key == 'rank_accuracy' else 1),
                    label=name, linestyle='--' if name == 'zero' else '-')
        ax.set(xlabel='Optimizer update', ylabel=label)
        ax.grid(alpha=0.2)
    fig.axes[0].legend()
    fig.savefig(dest, dpi=150)


def main():
    source = (HERE / 'setup.yaml').read_bytes()
    cfg = Config(yaml.safe_load(source))
    out = HERE / 'results' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    (out / 'setup.yaml').write_bytes(source)
    print(out, flush=True)
    torch.set_num_threads(cfg.cpu_threads)
    train, _ = load_token_prefix(cfg.data.train_path, cfg.data.train_token_limit, cfg.model.context_length)
    val, _ = load_token_prefix(cfg.data.val_path, cfg.data.val_token_limit, cfg.model.context_length)
    valid_rng = np.random.default_rng(cfg.validation_seed)
    valid_batches = [get_batch(val, cfg.trainer.batch_size, cfg.model.context_length, cfg.device, rng=valid_rng)
                     for _ in range(cfg.trainer.val_batches)]
    edges = build_shared_pretext_graph(train[:cfg.graph.token_limit], cfg.graph.context_length,
                                        max_successors=cfg.graph.max_successors)
    graph = GraphTripletLoss(edges, margin_scale=cfg.graph.margin_scale)
    graph_stats = dict(edge_count=len(edges), edge_count_sum=graph.total_weight, anchors=len(graph.anchors))
    del edges
    batches, probe = prepare_triplets(graph, cfg)
    np.savetxt(out / 'probe.csv', torch.cat([probe[0][:,None], probe[1][:,None], probe[2]], dim=1).numpy(),
               fmt='%d', delimiter=',', header='anchor,positive,negative', comments='')
    delta = graph.calculate_ratio_gap(*probe, torch.empty(0))
    margins = torch.log1p((delta / graph.margin_scale).square())
    graph_stats.update(zip(['margin_min','margin_median','margin_p95','margin_max'],
                           torch.quantile(margins, torch.tensor([0.,0.5,0.95,1.])).tolist()))
    graph_stats.update(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__)
    (out / 'details.json').write_text(json.dumps(graph_stats, indent=2))
    rows = []
    with (out / 'metrics.csv').open('w', newline='') as f:
        for seed in cfg.seeds:
            for name in cfg.conditions:
                run = run_condition(seed, name, cfg, train, graph, batches[seed], valid_batches, probe)
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=run[0])
                    writer.writeheader()
                writer.writerows(run)
                f.flush()
                rows.extend(run)
                print(seed, name, run[-1], flush=True)
    plot(rows, cfg, out / 'curves.png')
    make_report(out)


if __name__ == '__main__':
    main()
