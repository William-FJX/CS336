"""CPU comparison of calibrated log margins, with the previous 256-anchor control."""
from datetime import datetime
import csv

import numpy as np
import torch
import yaml

from .scale_report import write_report
from .run import HERE, plot, run_condition
from .margin_batch import paired_batches, save_csv
from cs336_basics.graph import build_shared_pretext_graph
from cs336_basics.graph_loss import GraphTripletLoss
from cs336_basics.utils import get_batch
from train_loop import Config, load_token_prefix

REF = HERE / 'results' / 'margin-batch-20261201-125929'


def main():
    settings = yaml.safe_load((REF/'setup.yaml').read_bytes())
    settings['graph']['batch_size'] = 256
    settings['conditions'] = {'fixed 0.1': dict(weight=10, margin=0.1),
                              'original s=10': dict(weight=10, margin='current', scale=10.)}
    cfg = Config(settings)
    out = HERE / 'results' / ('scale-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    print(out,flush=True)
    torch.set_num_threads(cfg.cpu_threads)
    train,_ = load_token_prefix(cfg.data.train_path,cfg.data.train_token_limit,cfg.model.context_length)
    val,_ = load_token_prefix(cfg.data.val_path,cfg.data.val_token_limit,cfg.model.context_length)
    rng = np.random.default_rng(cfg.validation_seed)
    valid = [get_batch(val,cfg.trainer.batch_size,cfg.model.context_length,cfg.device,rng=rng)
             for _ in range(cfg.trainer.val_batches)]
    graph = GraphTripletLoss(build_shared_pretext_graph(train[:cfg.graph.token_limit],cfg.graph.context_length,
                                                        max_successors=cfg.graph.max_successors))
    ids = np.loadtxt(REF/'probe.csv',delimiter=',',skiprows=1,dtype=int)
    a,p,n = torch.from_numpy(ids.T)
    probe = a,p,n[:,None]
    held = set(map(tuple,ids))
    batches = {s:paired_batches(graph,cfg,s,held)[256] for s in cfg.seeds}
    delta = np.concatenate([graph.calculate_ratio_gap(*batch,torch.empty(0)).numpy().ravel()
                            for seq in batches.values() for batch in seq]).astype('float64')
    unique,counts=np.unique(delta,return_counts=True)
    def average(scale):
        return np.average(np.log1p((unique/scale)**2),weights=counts)
    for target in (0.05,0.1,0.2):
        lo,hi=1e-18,10.
        assert average(lo)>target>average(hi)
        for _ in range(80):
            mid=(lo*hi)**0.5
            if average(mid)>target:
                lo=mid
            else:
                hi=mid
        assert abs(average(mid)-target)<1e-10
        settings['conditions'][f'mean {target}']=dict(weight=10,margin='current',scale=float(mid))
    cfg = Config(settings)
    (out/'setup.yaml').write_text(yaml.safe_dump(settings,sort_keys=False))
    stats=[]
    for name,cond in cfg.conditions.items():
        m=np.log1p((delta/cond.scale)**2) if cond.margin=='current' else np.full_like(delta,cond.margin)
        stats.append(dict(condition=name,scale=cond.get('scale'),mean=m.mean(),median=np.median(m),
                          p95=np.quantile(m,.95),maximum=m.max(),fraction_above_two=(m>2).mean()))
    save_csv(out/'margins.csv',stats)
    print(stats,flush=True)
    rows=[]
    control_checks=[]
    with (REF/'metrics.csv').open() as f:
        ref={(int(r['seed']),int(r['update'])):r for r in csv.DictReader(f) if r['condition']=='m=0.1, anchors=256'}
    for seed in cfg.seeds:
        for name,cond in cfg.conditions.items():
            graph.margin_scale=cond.get('scale',10.)
            run=run_condition(seed,name,cfg,train,graph,batches[seed],valid,probe)
            if name=='fixed 0.1':
                for r in run:
                    old=ref[seed,r['update']]
                    control_checks.append(dict(seed=seed,update=r['update'],**{k:r[k]-float(old[k]) for k in ('validation_loss','rank_accuracy','mean_gap')}))
                save_csv(out/'prior_control_differences.csv',control_checks)
            rows.extend(run)
            save_csv(out/'metrics.csv',rows)
            print(seed,name,run[-1]['rank_accuracy'],run[-1]['validation_loss'],flush=True)
    for seed in cfg.seeds:
        initial=[r for r in rows if r['seed']==seed and r['update']==0]
        for k in ('validation_loss','rank_accuracy','mean_gap'):
            assert np.ptp([r[k] for r in initial]) < 1e-6
    plot(rows,cfg,out/'curves.png')
    write_report(out)


if __name__=='__main__':
    main()
