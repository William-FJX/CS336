"""Hard negatives and frequency-stratified next-token loss; run from assignment1-basics."""
from datetime import datetime
import numpy as np
import torch
from torch.nn import functional as F
import yaml

from .margin_batch import paired_batches, save_csv
from .run import HERE, cosine_gap, run_condition
from cs336_basics.graph import build_shared_pretext_graph
from cs336_basics.graph_loss import GraphTripletLoss
from train_loop import Config, build_model, load_token_prefix


def choose_contexts(train, ids, vocab):
    # Encode each distinct (two-token prefix, successor) as one integer.
    code=train[:-2].astype(np.int64)*vocab+train[1:-1]
    triples=np.unique(code*vocab+train[2:])
    contexts={int(i):set() for i in ids[:,:2].flatten()}
    for t in triples.tolist():
        prefix,token=divmod(t,vocab)
        if token in contexts:
            contexts[token].add(prefix)
    rng=np.random.default_rng(3401)
    return torch.tensor([divmod(int(rng.choice(sorted(contexts[a]&contexts[p]))),vocab)
                         for a,p,_ in ids])


def main():
    ref=HERE/'results'/'margin-batch-20261201-125929'
    settings=yaml.safe_load((ref/'setup.yaml').read_bytes())
    settings['conditions']={'baseline':dict(weight=0,margin=0.1),'graph':dict(weight=10,margin=0.1)}
    settings['graph']['batch_size']=256
    cfg=Config(settings)
    out=HERE/'results'/('transfer-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    print(out,flush=True)
    (out/'setup.yaml').write_text(yaml.safe_dump(settings,sort_keys=False))
    torch.set_num_threads(cfg.cpu_threads)
    train,_=load_token_prefix(cfg.data.train_path,cfg.data.train_token_limit,32)
    val,_=load_token_prefix(cfg.data.val_path,cfg.data.val_token_limit,32)
    graph=GraphTripletLoss(build_shared_pretext_graph(train[:cfg.graph.token_limit],2,max_successors=cfg.graph.max_successors))
    probe_ids=np.loadtxt(ref/'probe.csv',delimiter=',',skiprows=1,dtype=int)
    a,p,n=torch.from_numpy(probe_ids.T)
    probe=a,p,n[:,None]
    held=set(map(tuple,probe_ids))
    batches={s:paired_batches(graph,cfg,s,held)[256] for s in cfg.seeds}
    # Keep hard triples out of all training streams and exclude equally strong positives.
    used={(int(x),int(y)):set() for x,y in probe_ids[:,:2]}
    for seq in batches.values():
        for ax,px,nx in seq:
            for x,y,ns in zip(ax.tolist(),px.tolist(),nx.tolist()):
                if (x,y) in used:
                    used[x,y].update(ns)
    contexts=choose_contexts(train[:cfg.graph.token_limit],probe_ids,cfg.model.vocab_size)
    from cs336_basics.utils import get_batch
    rng=np.random.default_rng(cfg.validation_seed)
    valid=[get_batch(val,8,32,'cpu',rng=rng) for _ in range(40)]
    starts=np.random.default_rng(3402).choice((len(val)-1)//32,4096,replace=False)*32
    idx=starts[:,None]+np.arange(32)
    inputs=torch.from_numpy(val[idx].astype('int64'))
    labels=torch.from_numpy(val[idx+1].astype('int64'))
    counts=np.bincount(train,minlength=cfg.model.vocab_size)
    connected=np.zeros(cfg.model.vocab_size,dtype=bool)
    connected[graph.anchors]=True
    saved=dict(starts=starts,inputs=inputs.numpy(),targets=labels.numpy(),
               frequencies=counts,in_graph=connected)
    hard=None
    rankings=[]
    def evaluate(model):
        nonlocal hard
        if hard is None:
            assert seed==0 and condition=='baseline'
            scores=torch.cat([model(c)[:,-1].softmax(-1) for c in contexts.split(64)])
            generator=np.random.default_rng(3403)
            chosen=[]
            for i,(x,y,z) in enumerate(probe_ids.tolist()):
                top=scores[i].topk(20).indices.tolist()
                eligible=[k for k in top if k not in (x,y,z) and k not in used[x,y]
                          and graph.neighbors[x].get(k,0)<graph.neighbors[x][y]]
                chosen.append(generator.choice(eligible) if eligible else -1)
            hard=torch.tensor(chosen)
            ok=hard>=0
            saved.update(probe_ids=probe_ids,prefixes=contexts.numpy(),hard=hard.numpy(),
                         hard_probability=scores[ok,hard[ok]].numpy(),random_probability=scores[ok,n[ok]].numpy())
        ok=hard>=0
        for name,neg in [('uniform',n),('plausible',hard)]:
            gaps=cosine_gap(model.token_embeddings.weight,a[ok],p[ok],neg[ok,None]).flatten()
            rankings.append(dict(seed=seed,model=condition,probe=name,count=len(gaps),
                                 accuracy=(gaps>0).float().mean().item(),gap=gaps.mean().item()))
            saved[f'gaps_{seed}_{condition}_{name}']=gaps.numpy()
        losses=[]
        for x,y in zip(inputs.split(8),labels.split(8)):
            scores=model(x)
            losses.append(F.cross_entropy(scores.flatten(0,1),y.flatten(),reduction='none').reshape(y.shape))
        saved[f'loss_{seed}_{condition}']=torch.cat(losses).numpy()
    for seed in cfg.seeds:
        for condition in cfg.conditions:
            run_condition(seed,condition,cfg,train,graph,batches[seed],valid,probe,final_model=evaluate)
            save_csv(out/'ranking.csv',rankings)
            print(seed,condition,rankings[-2:],flush=True)
    np.savez_compressed(out/'observations.npz',**saved)
    from .transfer_report import write_report
    write_report(out)


if __name__=='__main__':
    main()
