"""Compare graph regularization of input and output rows, holding training data fixed."""
from datetime import datetime
import numpy as np
import torch
import yaml
from torch.nn import functional as F

from .run import HERE, cosine_gap, run_condition
from .margin_batch import paired_batches, save_csv
from cs336_basics.graph import build_shared_pretext_graph
from cs336_basics.graph_loss import GraphTripletLoss
from cs336_basics.utils import get_batch
from train_loop import Config, build_model, load_token_prefix


def main():
    ref=HERE/'results'/'transfer-20261201-132112'
    settings=yaml.safe_load((ref/'setup.yaml').read_text())
    settings['conditions']={name:dict(weight=0 if name=='baseline' else 10,margin=.1,placement=name)
                            for name in ('baseline','input','output')}
    cfg=Config(settings)
    out=HERE/'results'/('placement-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    (out/'setup.yaml').write_text(yaml.safe_dump(settings,sort_keys=False))
    print(out,flush=True)
    torch.set_num_threads(cfg.cpu_threads)
    train,_=load_token_prefix(cfg.data.train_path,cfg.data.train_token_limit,32)
    val,_=load_token_prefix(cfg.data.val_path,cfg.data.val_token_limit,32)
    corpus=train[:cfg.graph.token_limit]
    graph=GraphTripletLoss(build_shared_pretext_graph(corpus,2,max_successors=cfg.graph.max_successors))
    vocab=cfg.model.vocab_size
    prefix=corpus[:-2].astype('int64')*vocab+corpus[1:-1]
    triples=np.unique(prefix*vocab+corpus[2:])
    prefixes,counts=np.unique(triples//vocab,return_counts=True)
    eligible=prefixes[(counts>=2)&(counts<=cfg.graph.max_successors)]
    panels=np.load(ref/'observations.npz')
    x=torch.from_numpy(panels['inputs'])
    y=torch.from_numpy(panels['targets'])
    starts=panels['starts']
    ix=starts[:,None]+np.arange(32)
    assert np.array_equal(x.numpy(),val[ix]) and np.array_equal(y.numpy(),val[ix+1])
    mask=np.zeros(x.shape,dtype=bool)
    mask[:,1:]=np.isin(x[:,:-1].numpy()*vocab+x[:,1:].numpy(),eligible)
    ids=panels['probe_ids']
    a,p,n=torch.from_numpy(ids.T)
    probe=a,p,n[:,None]
    held=set(map(tuple,ids))
    rng=np.random.default_rng(cfg.validation_seed)
    valid=[get_batch(val,8,32,'cpu',rng=rng) for _ in range(40)]
    archive={'starts':starts,'prefix_mask':mask}
    ranking, gradient, histories=[],[],[]
    for seed in cfg.seeds:
        batches=paired_batches(graph,cfg,seed,held)[256]
        torch.manual_seed(seed)
        fresh=build_model(cfg)
        tables=[fresh.token_embeddings.weight,fresh.lm_head.weight]
        assert tables[0].data_ptr()!=tables[1].data_ptr()
        for i,placement in enumerate(('input','output')):
            g=F.relu(.1-cosine_gap(tables[i],*batches[0])).mean()
            grads=torch.autograd.grad(g,tables,allow_unused=True)
            assert grads[1-i] is None and grads[i].norm()>0
            gradient.append(dict(seed=seed,placement=placement,row_norm=tables[i].detach().norm(dim=-1).mean().item(),
                                 raw_graph_grad_norm=grads[i].norm().item()))
        for name in cfg.conditions:
            def evaluate(model):
                for label,w in [('input',model.token_embeddings.weight),('output',model.lm_head.weight)]:
                    gap=cosine_gap(w,*probe)
                    ranking.append(dict(seed=seed,model=name,table=label,accuracy=(gap>0).float().mean().item()))
                losses=[]
                for bx,by in zip(x.split(8),y.split(8)):
                    logits=model(bx)
                    loss=F.cross_entropy(logits.flatten(0,1),by.flatten(),reduction='none')
                    losses.append(loss.reshape(by.shape))
                loss=torch.cat(losses).numpy()
                archive[f'{name}_{seed}']=loss
                print(seed,name,loss.mean(),loss[mask].mean(),flush=True)
            histories.extend(run_condition(seed,name,cfg,train,graph,batches,valid,probe,final_model=evaluate))
    np.savez_compressed(out/'paired_losses.npz',**archive)
    save_csv(out/'ranking.csv',ranking)
    save_csv(out/'gradient_check.csv',gradient)
    save_csv(out/'history.csv',histories)
    from .placement_report import write_report
    write_report(out)


if __name__=='__main__':
    main()
