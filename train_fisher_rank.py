"""Original LoFT initialization, optimizer and schedule with length-grouped microbatches and a frozen rank plan."""
import argparse
import math
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import training_utils as tr
from fisher_rank import BUDGET, CAP, shapes, plan, t


EPOCHS = 1
TOTAL = tr.PER * EPOCHS
WARM = math.ceil(TOTAL * t.WARMUP_RATIO)
assert TOTAL==782


def schedule(step):
    if step < WARM:
        return step / WARM
    return 0.5 * (1 + math.cos(math.pi * ((step-WARM)/(TOTAL-WARM))))


@torch.no_grad()
def restore(state,model,opt,sched):
    # The historical tr.restore enforces the two-epoch LR even for a new run.
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    assert list(params)==list(state['params'])
    for key,p in params.items():
        p.copy_(state['params'][key])
    opt.load_state_dict(state['optimizer'])
    opt.old_params = {k:v.to(params[k].device) for k,v in state['old_params'].items()}
    opt.update_A = state['update_A']
    sched.load_state_dict(state['scheduler'])
    assert t.adapter_hash(model)==state['adapter_hash']
    assert sched.last_epoch==state['step'] and opt.update_A==bool(state['step']%2)
    assert opt.param_groups[0]['lr']==t.LR*schedule(state['step'])
    opt.zero_grad(set_to_none=True)
    tr.reset_rng(state['rng'])


def read(p):
    return json.loads(p.read_text())


def config(ranks):
    return t.LoraConfig(r=t.RANK,lora_alpha=t.ALPHA,lora_dropout=t.DROPOUT,
                        rank_pattern=ranks.copy(),alpha_pattern=ranks.copy(),
                        target_modules=t.TARGET_MODULES,bias='none',task_type='CAUSAL_LM')


def audit(model,ranks,dims):
    seen = set()
    for name,m in model.named_modules():
        if not hasattr(m,'lora_A'):
            continue
        key = name.removeprefix('base_model.model.')
        n,d = dims[key]
        r = ranks[key]
        a,b = m.lora_A.default.weight,m.lora_B.default.weight
        assert key not in seen and m.scaling['default']==1.0
        assert a.shape==(r,n) and b.shape==(d,r)
        assert a.requires_grad and b.requires_grad and a.dtype==b.dtype==torch.float32
        assert torch.isfinite(a).all() and a.count_nonzero() and not b.count_nonzero()
        seen.add(key)
    assert seen==set(ranks)


def export(src,dest,ranks):
    """Zero padding preserves BA exactly. vLLM reads a single rank and scaling."""
    weights = load_file(src/'adapter_model.safetensors')
    cfg = read(src/'adapter_config.json')
    assert cfg['rank_pattern']==cfg['alpha_pattern']==ranks and not cfg['use_rslora']
    padded = {}
    for name,r in ranks.items():
        a,b = ['base_model.model.'+name+'.lora_'+x+'.weight' for x in 'AB']
        assert weights[a].shape[0]==weights[b].shape[1]==r
        padded[a] = F.pad(weights[a],(0,0,0,CAP-r))
        padded[b] = F.pad(weights[b],(0,CAP-r))
        assert torch.equal(weights[a],padded[a][:r]) and torch.equal(weights[b],padded[b][:,:r])
        assert not padded[a][r:].count_nonzero() and not padded[b][:,r:].count_nonzero()
    assert set(padded)==set(weights) and all(torch.isfinite(v).all() for v in weights.values())
    cfg.update(r=CAP,lora_alpha=CAP,rank_pattern={},alpha_pattern={})
    dest.mkdir()
    (dest/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    f = dest/'adapter_model.safetensors'
    save_file(padded,f,metadata={'format':'pt'})
    assert all(torch.equal(v,padded[k]) for k,v in load_file(f).items())
    return t.sha256(f)


def optimizer(model,ps):
    return t.LoFTAdamW(ps,lr=t.LR,betas=t.BETAS,eps=t.EPS,weight_decay=t.WEIGHT_DECAY,
        model=model,alternate_update=True,rescale_grads=True,reproject_momentum=True,
        reproject_second_moment=True)


def check_state(opt,ps,step):
    assert len(opt.state)==len(opt.old_params)==len(ps)
    assert opt.update_A==bool(step%2)
    for p in ps:
        state = opt.state[p]
        key = opt.lora_params_to_name[p]
        r,n = p.shape if 'lora_A' in key else p.T.shape
        assert state['step']==step and state['row_products'].shape==(n,r,r)
        assert state['exp_avg'].shape==p.shape
        assert all(torch.isfinite(x).all() for x in (p,state['exp_avg'],state['row_products'],opt.old_params[key]))


TOKEN_CAP = 1536


def step_indices(orders, index):
    epoch, batch = divmod(index, tr.PER)
    start = batch * t.GLOBAL_BATCH
    return orders[epoch][start:start+t.GLOBAL_BATCH]


def backward(model, rows, collate):
    # Preserve each global batch. tr.backward sorts only within this update.
    tr.mode(model, any(len(row['input_ids']) > TOKEN_CAP for row in rows))
    return tr.backward(model, rows, collate, TOKEN_CAP)


def update(model,ps,opt,count):
    for p in ps:
        p.grad.div_(count)
    t.clip_grad_norm(model,opt,t.MAX_GRAD_NORM,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)


def smoke(model,ps,data,orders,collate):
    # Baseline warmup begins at zero. Use a disposable optimizer at base LR for the B/A test.
    initial = tr.rng()
    original = [p.detach().cpu().clone() for p in ps]
    opt = optimizer(model,ps)
    for i,active in enumerate('BA'):
        before = [p.detach().clone() for p in ps]
        rows = [data[idx] for idx in orders[0][i*32:(i+1)*32]]
        _,count = backward(model,rows,collate)
        update(model,ps,opt,count)
        check_state(opt,ps,i+1)
        changed = [opt.lora_params_to_name[p] for p,q in zip(ps,before) if not torch.equal(p,q)]
        assert len(changed)==160 and all('lora_'+active in k for k in changed),len(changed)
        print('SMOKE_OK',active,len(changed))
    with torch.no_grad():
        for p,v in zip(ps,original):
            p.copy_(v)
    tr.reset_rng(initial)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--resume',type=Path)
    global EPOCHS,TOTAL,WARM
    parser.add_argument('--epochs',type=int,choices=[1],default=1)
    parser.add_argument('--stop-at-warmup',action='store_true')
    parser.add_argument('--baseline',action='store_true',help='Uniform rank 8')
    args = parser.parse_args()
    EPOCHS = args.epochs
    TOTAL = tr.PER * EPOCHS
    WARM = math.ceil(TOTAL * t.WARMUP_RATIO)
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(4)
    root = args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    if args.baseline:
        assert t.RANK==t.ALPHA==8
        ranks = dict.fromkeys(shapes(),8)
        method = 'loft_fast'
        plan_hash = None
    else:
        method = 'loft_bilateral_v4'
        plan_hash = t.sha256(root/'policy.json')
        report = read(root/'rank_plan.json')
        from task_config import TASK
        from policy import choose,reliability
        record=read(root/'policy.json')
        assert record['task']==TASK and record['names']==sorted(shapes())
        assert record['source_sha256']==t.sha256(root/'rank_plan.json')
        assert record['confidence']==reliability(report['spectra'],record['names']).tolist()
        result=choose(record['names'],record['energy'],record['confidence'],lambda z:plan(z)['ranks'])
        ranks=result['ranks']
        assert ranks==record['ranks']
        manifest = root/'calibration/manifest.json'
        assert t.sha256(manifest)==report['manifest_sha256']
        meta = read(manifest)
        assert meta['input_sha256']==t.da_inputs()
        assert report['method']==meta['method']=='loft_fisher_cross'
        assert meta['script_sha256']==t.sha256(t.ROOT/'fisher_cross_rank.py')
        assert list(map(len,meta['fold_indices']))==[128,128]
        assert sorted(sum(meta['fold_indices'],[]))==list(range(t.DA_SAMPLES))
    cache=t.da_verify_cache()
    data = t.load_from_disk(str(t.CACHE_DIR))
    assert len(data)==tr.N
    collate = t.make_collator(t.load_local_tokenizer().pad_token_id)
    orders = tr.order()[:EPOCHS]
    model = t.AutoModelForCausalLM.from_pretrained(str(t.MODEL_PATH),dtype=torch.bfloat16,
        local_files_only=True,low_cpu_mem_usage=True)
    model.config.use_cache = False
    t.set_seed(t.SEED)
    model = t.get_peft_model(model,config(ranks))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    audit(model,ranks,shapes())
    model.cuda().train()
    model.enable_input_require_grads()
    ps = [p for p in model.parameters() if p.requires_grad]
    assert len(ps)==320 and sum(p.numel() for p in ps)==BUDGET
    cfg = dict(seed=t.SEED,model=str(t.MODEL_PATH),dataset_sha256=cache["dataset_sha256"],
               global_batch=t.GLOBAL_BATCH,learning_rate=t.LR,betas=list(t.BETAS),epsilon=t.EPS,
               weight_decay=t.WEIGHT_DECAY,dropout=t.DROPOUT,gradient_clipping=t.MAX_GRAD_NORM,
               scheduler='cosine',max_length=t.MAX_LENGTH,prompt_version=t.PROMPT_VERSION)
    cfg.update(method=method,rank=ranks,alpha=ranks,epochs=EPOCHS,total_steps=TOTAL,warmup_steps=WARM,
               initial_adapter_sha256=t.adapter_hash(model),script_sha256=t.sha256(Path(__file__)),
               plan_sha256=plan_hash,trainable_parameters=BUDGET,
               micro_batch='dynamic',grad_accum='one global batch',token_cap=TOKEN_CAP,
               ordering='baseline shuffled updates, descending length inside each update',
               gradient_checkpointing=False,checkpoint_policy='enable for steps with any example over cap')
    start = 0
    if not args.resume:
        with (root/'config.json').open('x') as f:
            json.dump(cfg,f,indent=2)
        smoke(model,ps,data,orders,collate)
        assert t.adapter_hash(model)==cfg['initial_adapter_sha256']
        torch.cuda.empty_cache()
        print('RESET_OK',cfg['initial_adapter_sha256'])
    opt = optimizer(model,ps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    if args.resume:
        state = tr.read_state(args.resume)
        assert state['config']==cfg and state['orders']==orders
        restore(state,model,opt,sched)
        start = state['step']
        del state
    logfile = 'train_log.jsonl' if not start else f'resume_{start}_{time.time_ns()}.jsonl'
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    with (root/logfile).open('x') as log:
        for index in range(start,TOTAL):
            step = index+1
            ep = index//tr.PER
            rows = [data[k] for k in step_indices(orders,index)]
            loss,count = backward(model,rows,collate)
            active = 'A' if opt.update_A else 'B'
            update(model,ps,opt,count)
            sched.step()
            row = dict(step=step,epoch=ep+1,lr=opt.param_groups[0]['lr'],
                       supervised_tokens=count,active_factor=active)
            assert active==('B' if step%2 else 'A')
            assert row['lr']==t.LR*schedule(step)
            row.update(loss=loss,elapsed_seconds=time.monotonic()-begin)
            print(json.dumps(row),file=log,flush=True)
            print('TRAIN',row)
            if step in (WARM,500,tr.PER,1000,1500,TOTAL):
                check_state(opt,ps,step)
                tr.checkpoint(root/'checkpoints'/f'step_{step}',model,opt,sched,step,orders,cfg)
                if args.stop_at_warmup and step==WARM:
                    return
    assert sched.last_epoch==TOTAL and opt.param_groups[0]["lr"]==0
    model.save_pretrained(root/'adapter_final')
    result = dict(global_steps=TOTAL,adapter_sha256=t.adapter_hash(model),
                  eval_sha256=export(root/'adapter_final',root/'vllm_adapter',ranks),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (root/'metrics.json').write_text(json.dumps(result,indent=2))
    print('DONE',result)


if __name__=='__main__':
    main()
