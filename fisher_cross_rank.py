"""Two-fold, shared-metric Fisher whitening. Collect both gradients and KFAC in the same passes."""
import hashlib
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

from fisher_rank import CAP, plan, shapes, t

sys.path.insert(0,str(t.DA_REPO))
import lora_da as da

METHOD = 'loft_fisher_cross'
DAMPING = 1e-6
LAYERS_PER_PASS = 8
NITER = 16


def split(rows):
    # Link exact normalized queries and original questions, including transitive duplicates.
    owner = {}
    parent = list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,row in enumerate(rows):
        for field in ('original_question','query'):
            key=' '.join((row.get(field) or '').casefold().split())
            if key:
                parent[find(i)]=find(owner.setdefault(key,i))
    groups=defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    chunks=list(groups.values())
    random.Random(t.SEED).shuffle(chunks)
    half=len(rows)//2
    paths={0:[]}
    for chunk in chunks:
        for n,idx in list(paths.items()):
            if n+len(chunk)<=half:
                paths.setdefault(n+len(chunk),idx+chunk)
    a=sorted(paths[half])
    b=sorted(set(range(len(rows)))-set(a))
    assert len(a)==len(b)==half and set(map(find,a)).isdisjoint(map(find,b))
    return [a,b]


def collect(model,modules,names,samples,folds):
    assert not model.is_gradient_checkpointing
    params={k:modules[k].weight for k in names}
    for w in params.values():
        w.requires_grad_(True)
    collector=da._KFACCollector(modules,names,model.device,output_fisher_mode='diagonal')
    gradients=[]
    try:
        for ids in folds:
            sums={k:torch.zeros_like(w,dtype=torch.float32) for k,w in params.items()}
            for idx in ids:
                batch={k:v.to(model.device) for k,v in samples[idx].items()}
                collector.set_token_mask(batch['attention_mask'])
                loss=model(**batch).loss
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite loss at calibration sample {idx}')
                loss.backward()
                for k,w in params.items():
                    assert w.grad is not None
                    sums[k].add_(w.grad)
                    w.grad=None
                del loss,batch
            gradients.append({k:v.div_(len(ids)).cpu() for k,v in sums.items()})
            del sums
    finally:
        collector.close()
        for w in params.values():
            w.grad=None
            w.requires_grad_(False)
    tokens=sum(int(row['attention_mask'].sum()) for row in samples)
    for factors in (collector.input_factors,collector.output_factors):
        for key,f in factors.items():
            assert f.tokens==tokens and torch.isfinite(f.value).all(),key
    return collector,gradients


def factorize(x):
    z=x.value/x.tokens
    z=(z+z.T)*0.5
    z.diagonal().add_(DAMPING)
    return torch.linalg.cholesky(z)


@torch.no_grad()
def rebuild_input(model,module,samples,folds):
    # Replay only the failed Gram matrix, with original masks and sample order.
    value=torch.zeros((module.in_features,module.in_features),device=model.device,dtype=torch.float64)
    tokens=0
    def add_input(_,inputs):
        nonlocal tokens
        a=da._select_valid_tokens(inputs[0].detach(),mask).double()
        value.addmm_(a.T,a)
        tokens+=a.shape[0]
    hook=module.register_forward_pre_hook(add_input)
    try:
        with torch.random.fork_rng(devices=[model.device.index] if value.is_cuda else []):
            for fold in folds:
                for i in fold:
                    batch={k:v.to(model.device) for k,v in samples[i].items()}
                    mask=batch['attention_mask'].bool()
                    model(**batch)
    finally:
        hook.remove()
    assert tokens==sum(int(s['attention_mask'].sum()) for s in samples)
    assert torch.isfinite(value).all()
    return da._InputFactor(value,tokens)


def stable_factor(x,key,redo,repairs):
    try:
        return factorize(x)
    except torch.linalg.LinAlgError:
        if redo is None:
            raise
    print('FP32_CHOLESKY_FAILED',key,flush=True)
    try:
        L=factorize(da._InputFactor(x.value.double(),x.tokens))
        mode='fp64_cholesky'
    except torch.linalg.LinAlgError:
        L=None
    if L is None:
        print('RECOMPUTE_FP64_GRAM',key,flush=True)
        new=redo()
        assert new.tokens==x.tokens and new.value.dtype==torch.float64
        L=factorize(new)
        mode='fp64_gram_and_cholesky'
    assert torch.isfinite(L).all() and (L.diagonal()>0).all()
    repairs[key]=mode
    print('CHOLESKY_RECOVERED',key,mode,flush=True)
    return L


def whiten(g,L,y):
    # Fx = L L^T. M = Fy^(-1/2) G L^(-T); both folds use the same coordinates.
    inv=(y.value/y.tokens+DAMPING).rsqrt()
    w=torch.linalg.solve_triangular(L,g.to(L).T,upper=False).T
    w.mul_(inv[:,None])
    assert torch.isfinite(w).all()
    return w


def score_one(src,other,name):
    # Same sketch seed in both directions for symmetry under swapping the folds.
    seed=int.from_bytes(hashlib.sha256(f'{t.SEED}:{name}'.encode()).digest()[:4],'little')
    with torch.random.fork_rng(devices=[src.device.index] if src.is_cuda else []):
        torch.manual_seed(seed)
        u,s,v=torch.svd_lowrank(src,q=min(2*CAP,*src.shape),niter=NITER)
    idx=s.argsort(descending=True)[:CAP]
    u,s,v=u[:,idx],s[idx],v[:,idx]
    projection=(u*(other@v)).sum(dim=0)
    benefit=s*projection-0.5*s.square()
    residual=(src.T@u-v*s).norm(dim=0)+(src@v-u*s).norm(dim=0)
    assert len(s)==CAP and torch.isfinite(benefit).all() and torch.isfinite(residual).all()
    return dict(singular=s.tolist(),projection=projection.tolist(),gain=benefit.tolist(),residual=residual.tolist())


def score_pair(a,b,name):
    ab=score_one(a,b,name)
    ba=score_one(b,a,name)
    # Rank r means a prefix in each fold. Do not sort by gain or discard negative gains.
    return dict(ab=ab,ba=ba,scores=[(x+y)/2 for x,y in zip(ab['gain'],ba['gain'])])


@torch.no_grad()
def score_pass(names,collector,gradients,rebuild=None,repairs=None):
    grouped=defaultdict(list)
    for k in names:
        grouped[da._input_factor_name(k)].append(k)
    records={}
    for key,group in grouped.items():
        redo=None if rebuild is None else lambda: rebuild(group[0])
        L=stable_factor(collector.input_factors[key],key,redo,repairs)
        for k in group:
            y=collector.output_factors[k]
            a,b=[whiten(g[k],L,y) for g in gradients]
            records[k]=score_pair(a.to(gradients[0][k].dtype),b.to(gradients[1][k].dtype),k)
            del a,b
        del L
    return records


def calibration_data():
    cache=t.da_verify_cache()
    indices=cache.get('calibration_indices',list(range(t.DA_SAMPLES)))
    assert indices==sorted(set(indices)) and len(indices)==t.DA_SAMPLES
    with t.DATA_PATH.open() as stream:
        prefix=list(map(json.loads,itertools.islice(stream,max(indices)+1)))
    raw=[prefix[i] for i in indices]
    assert len(raw)==256
    folds=split(raw)
    data=t.load_from_disk(str(t.CACHE_DIR))
    samples=[]
    for i in indices:
        row=data[i]
        batch={k:torch.tensor([row[k][:t.DA_MAX_LENGTH]],dtype=torch.long)
               for k in ('input_ids','labels','attention_mask')}
        assert (batch['labels'][:,1:]!=-100).any() and batch['attention_mask'].all()
        samples.append(batch)
    return samples,folds,cache


def main(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(4)
    dest=root/'calibration'
    dest.mkdir()
    samples,folds,cache=calibration_data()
    meta=dict(precision_repairs={},method=METHOD,input_sha256=t.da_inputs(),dataset_sha256=cache['dataset_sha256'],
              calibration_indices=cache.get('calibration_indices',list(range(t.DA_SAMPLES))),fold_indices=folds,seed=t.SEED,shared_fisher=True,output_factor='diagonal',
              fisher_tokens=sum(x['input_ids'].numel() for x in samples),damping=DAMPING,
              svd_niter=NITER,sketch_size=2*CAP,rank_cap=CAP,layers_per_pass=LAYERS_PER_PASS,
              gradient='per-example mean, FP32 accumulation',script_sha256=t.sha256(Path(__file__)))
    t.set_seed(t.SEED)
    model=t.AutoModelForCausalLM.from_pretrained(str(t.MODEL_PATH),dtype=torch.bfloat16,
        local_files_only=True,low_cpu_mem_usage=True).cuda().train().requires_grad_(False)
    model.config.use_cache=False
    model.gradient_checkpointing_disable()
    modules=dict(model.named_modules())
    names=sorted(k for k,m in modules.items() if isinstance(m,torch.nn.Linear)
                 and k.split('.')[-1] in t.TARGET_MODULES)
    assert {k:(modules[k].in_features,modules[k].out_features) for k in names}==shapes()
    handle=model.get_input_embeddings().register_forward_hook(da._require_input_grad)
    records={}
    try:
        for i,group in enumerate(da._make_layer_passes(names,LAYERS_PER_PASS),1):
            print('CALIBRATION PASS',i,len(group),'modules')
            collector,gradients=collect(model,modules,group,samples,folds)
            assert set(records).isdisjoint(group)
            records.update(score_pass(group,collector,gradients,
                lambda k: rebuild_input(model,modules[k],samples,folds),meta['precision_repairs']))
            del gradients,collector
            torch.cuda.empty_cache()
            print('SCORED',len(records),'peak GiB',torch.cuda.max_memory_allocated()/2**30)
    finally:
        handle.remove()
    report=plan({k:v['scores'] for k,v in records.items()})
    manifest=dest/'manifest.json'
    manifest.write_text(json.dumps(meta,indent=2,allow_nan=False))
    report.update(method=METHOD,spectra=records,manifest_sha256=t.sha256(manifest))
    with (root/'rank_plan.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('RANK_PLAN',report['histogram'],report['budget'],report['score'],report['uniform_score'])


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
