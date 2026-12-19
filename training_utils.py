import random, math
import numpy as np
import torch
from task_config import t

N=100000
PER=math.ceil(N/t.GLOBAL_BATCH)

def order():
    # Same RandomSampler, including DataLoader's base-seed draw and epoch transitions.
    loader = t.DataLoader(range(N), batch_size=1, shuffle=True,
        generator=torch.Generator().manual_seed(t.SEED), collate_fn=lambda b:b[0])
    return [list(loader) for _ in range(t.EPOCHS)]


def rng():
    algo,arr,pos,has,cached=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),
        python=random.getstate(),numpy=(algo,arr.tolist(),pos,has,cached))


def reset_rng(state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python'])
    algo,arr,*rest=state['numpy']
    np.random.set_state((algo,np.array(arr,dtype=np.uint32),*rest))


def groups(rows,cap):
    # Sort only within one optimizer update. Never concatenate examples.
    block=[]
    for row in sorted(rows,key=lambda r:-len(r['input_ids'])):
        if block and (len(block)+1)*len(block[0]['input_ids'])>cap:
            yield block
            block=[]
        block.append(row)
    if block:
        yield block


def backward(model,rows,collate,cap):
    total=0
    summed=torch.zeros((),device='cuda')
    for group in groups(rows,cap):
        batch=collate(group)
        n=int((batch['labels'][:,1:]!=-100).sum())
        if not n: continue
        total+=n
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=model(**{k:v.cuda() for k,v in batch.items()}).loss
        (loss*n).backward()
        summed.add_(loss.detach().float(),alpha=n)
        del loss
    assert total>0 and torch.isfinite(summed)
    return summed.item()/total,total


def mode(model,ckpt):
    if ckpt and not model.is_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    elif not ckpt and model.is_gradient_checkpointing:
        model.gradient_checkpointing_disable()


def checkpoint(path,model,opt,sched,step,orders,config):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.mkdir()
    params={k:p.detach() for k,p in model.named_parameters() if p.requires_grad}
    assert len(opt.old_params)==len(opt.state)==len(params)==320
    assert sched.last_epoch==step and opt.update_A==bool(step%2)
    assert all(v['step']==step for v in opt.state.values())
    state=dict(params=params,optimizer=opt.state_dict(),old_params=opt.old_params,
        update_A=opt.update_A,scheduler=sched.state_dict(),step=step,orders=orders,
        next_epoch=step//PER,next_offset=(step%PER)*t.GLOBAL_BATCH,
        config=config,rng=rng(),adapter_hash=t.adapter_hash(model))
    model.save_pretrained(tmp/'adapter')
    torch.save(state,tmp/'state.pt')
    read=torch.load(tmp/'state.pt',map_location='cpu',weights_only=True)
    assert read['step']==step and read['orders']==orders
    for k,v in params.items():
        assert torch.equal(read['params'][k],v.cpu())
        assert torch.equal(read['old_params'][k],opt.old_params[k].cpu())
    for k,v in state['optimizer']['state'].items():
        for key in ('exp_avg','row_products'):
            assert torch.equal(read['optimizer']['state'][k][key],v[key].cpu())
    (tmp/'sha256').write_text(t.sha256(tmp/'state.pt'))
    tmp.rename(path)
    reset_rng(state['rng'])
    print('VERIFIED CHECKPOINT',path,step)


def read_state(file):
    assert t.sha256(file)==file.with_name('sha256').read_text()
    return torch.load(file,map_location='cpu',weights_only=True)
