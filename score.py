"""Score untrained base on the training-only calibration folds."""
import json,sys,gc
from pathlib import Path
import numpy as np
import torch
import train_fisher_rank as train
from train_fisher_rank import t,tr,shapes,BUDGET
from fisher_rank import plan,CAP
from loft_optim.optim_helper import rescale_gradients,compute_proj_update
from policy import choose,reliability

@torch.no_grad()
def capture(raw,other,is_a):
    scaled,inv=rescale_gradients(raw,other,is_a)
    gram=other.T@other if is_a else other@other.T
    return (scaled*(gram@scaled if is_a else scaled@gram)).sum(),scaled,inv

@torch.no_grad()
def first_b(scaled,a,inv,clip):
    # On the first Adam step, bias-corrected m = g and v = g**2.
    # Reference probe LR is the peak (warmup checkpoint), not step-zero LR.
    g=(scaled@a).mul_(clip)
    g.div_(g.abs().add_(t.EPS))
    return -t.LR*compute_proj_update(g,inv,a,False)

def collect(model,modules,rows,collate):
    buf={}
    def take(w):
        if w not in buf:buf[w]=w.grad.float()
        else:buf[w].add_(w.grad)
        w.grad=None
    handles=[]
    try:
        for m in modules.values():
            w=m.weight.requires_grad_(True)
            handles.append(w.register_post_accumulate_grad_hook(take))
        loss,count=tr.backward(model,rows,collate,train.TOKEN_CAP)
        assert len(buf)==len(modules)
        print('CALIBRATION',loss,count,torch.cuda.max_memory_allocated()/2**30)
        return {k:buf.pop(m.weight).div_(count).cpu() for k,m in modules.items()},count
    finally:
        for h in handles:h.remove()
        for m in modules.values():m.weight.requires_grad_(False)

@torch.no_grad()
def curves(names,grads):
    # Draw one nested bank, independent of the held-out probe initialization.
    gen=torch.Generator().manual_seed(t.SEED)
    bank={k:torch.empty(CAP,shapes()[k][0]).uniform_(-shapes()[k][0]**-.5,shapes()[k][0]**-.5,generator=gen) for k in names}
    x=torch.empty(2,2,len(names),CAP,device='cuda')
    for i,k in enumerate(names):
        a=bank[k].cuda()
        for d in range(2):
            raw=grads[d][k].cuda()@a.T
            for r in range(1,CAP+1):
                x[1-d,0,i,r-1]=capture(raw[:,:r],a[:r],False)[0]
    # One common clip for the whole model, computed at the anchor rank.
    clip=(t.MAX_GRAD_NORM/(x[:,0,:,7].sum(-1).sqrt()+1e-6)).clamp(max=1.).flip(0)
    print('ANCHOR_CLIP',clip.tolist())
    for i,k in enumerate(names):
        a=bank[k].cuda()
        gs=[g[k].cuda() for g in grads]
        for d in range(2):
            raw=gs[d]@a.T
            for r in range(1,CAP+1):
                _,scaled,inv=capture(raw[:,:r],a[:r],False)
                b=first_b(scaled,a[:r],inv,clip[d])
                x[d,1,i,r-1]=capture(b.T@gs[1-d],b,True)[0]
        if (i+1)%20==0:print('SCORED',i+1)
    return x.double().cpu().numpy(),clip.tolist()

def solve(scores):
    return plan(scores)['ranks']

def main(root):
    torch.set_num_threads(4)
    from fisher_cross_rank import calibration_data
    from task_config import TASK
    folder=root
    source=folder/'rank_plan.json'
    ref=train.read(source)
    manifest=folder/'calibration/manifest.json'
    assert ref['manifest_sha256']==t.sha256(manifest)
    meta=train.read(manifest)
    samples,folds,cache=calibration_data()
    assert meta['input_sha256']==t.da_inputs() and meta['dataset_sha256']==cache['dataset_sha256']
    assert meta['script_sha256']==t.sha256(t.ROOT/'fisher_cross_rank.py')
    assert meta['seed']==t.SEED and t.WEIGHT_DECAY==0
    rows=[{k:v[0].tolist() for k,v in sample.items()} for sample in samples]
    assert sum(len(z['input_ids']) for z in rows)==meta['fisher_tokens']
    assert meta['fold_indices']==folds and list(map(len,folds))==[128,128]
    collate=t.make_collator(t.load_local_tokenizer().pad_token_id)
    t.set_seed(t.SEED)
    model=t.AutoModelForCausalLM.from_pretrained(str(t.MODEL_PATH),dtype=torch.bfloat16,
            local_files_only=True,low_cpu_mem_usage=True).cuda().train().requires_grad_(False)
    model.config.use_cache=False
    tr.mode(model,True)
    modules={k:m for k,m in model.named_modules() if k in shapes()}
    assert {k:(m.in_features,m.out_features) for k,m in modules.items()}==shapes()
    names=sorted(modules)
    grads=[]; counts=[]
    for fold in folds:
        grad,n=collect(model,modules,[rows[i] for i in fold],collate)
        grads.append(grad)
        counts.append(n)
    assert counts==[sum(sum(y!=-100 for y in rows[i]['labels'][1:]) for i in f) for f in folds]
    del model,modules
    gc.collect()
    torch.cuda.empty_cache()
    x,clip=curves(names,grads)
    w=reliability(ref['spectra'],names)
    result=choose(names,x,w,solve)
    assert sum(sum(shapes()[k])*r for k,r in result['ranks'].items())==BUDGET
    print('PLAN',{k:v for k,v in result.items() if k!='ranks'})
    result.update(names=names,confidence=w.tolist(),energy=x.tolist(),anchor_clip=clip,
        task=TASK,source=source.name,source_sha256=t.sha256(source),budget=BUDGET,counts=counts,
        axes=['unweighted/Fisher','ab/ba','B/A','module','rank 1..16'])
    with (root/'policy.json').open('x') as f:json.dump(result,f,allow_nan=False)
if __name__=='__main__':main(Path(sys.argv[1]))
