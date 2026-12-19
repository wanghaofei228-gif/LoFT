"""Local offline vLLM, two final rank-padded adapters; no execution of predictions."""
import hashlib, json, sys, os
from pathlib import Path

HERE=Path(__file__).resolve().parent
MODEL=Path(os.getenv('MODEL_PATH',HERE.parent/'models/Llama-3.1-8B')).resolve()
METHODS={'loft':Path(os.getenv('LOFT_RUN','runs/code-loft')).resolve(),
         'v4':Path(os.getenv('V4_RUN','runs/code-v4')).resolve()}
def read(f):
    return json.loads(f.read_text())
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def adapter(name):
    run=METHODS[name]
    cfg=read(run/'config.json')
    metrics=read(run/'metrics.json')
    assert cfg['total_steps']==metrics['global_steps']==782
    assert cfg['trainable_parameters']==14155776 and cfg['max_length']==2048
    assert cfg['dataset_sha256']==read(METHODS['loft']/'config.json')['dataset_sha256']
    assert cfg['method']==('loft_fast' if name=='loft' else 'loft_bilateral_v4')
    folder=run/'vllm_adapter'
    ac=read(folder/'adapter_config.json')
    assert ac['r']==ac['lora_alpha']==16 and not ac['rank_pattern'] and not ac['alpha_pattern']
    assert Path(ac['base_model_name_or_path']).resolve()==MODEL.resolve()
    sha=digest(folder/'adapter_model.safetensors')
    assert sha==metrics['eval_sha256']
    return dict(path=str(folder),sha256=sha,method=cfg['method'],steps=782)

def inputs():
    p=HERE/'prompts'
    protocol=read(p/'protocol.json')
    tasks={}
    for ds,info in protocol['files'].items():
        src=p/(ds+'.jsonl')
        assert digest(src)==info['sha256']
        rows=list(map(json.loads,src.open()))
        assert len(rows)==info['count']==len(set(r['task_id'] for r in rows))
        assert max(len(r['ids']) for r in rows)+info['max_tokens']<=4096
        tasks[ds]=rows
    return tasks,protocol

def main(out):
    from vllm import LLM,SamplingParams
    from vllm.lora.request import LoRARequest
    tasks,protocol=inputs()
    adapters={k:adapter(k) for k in METHODS}
    out.mkdir(parents=True,exist_ok=True)
    options=dict(model=str(MODEL),dtype='bfloat16',max_model_len=4096,max_num_seqs=32,
        gpu_memory_utilization=0.85,enable_lora=True,max_lora_rank=16,max_loras=2,
        max_cpu_loras=3,seed=42,enforce_eager=True)
    config=dict(adapters=adapters,options=options,protocol=protocol,temperature=0,n=1,stop=['###'],seed=42)
    dest=out/'generation_protocol.json'
    if dest.exists():assert read(dest)==config
    else:dest.write_text(json.dumps(config,indent=2))
    engine=LLM(**options)
    for name in adapters:
        g=out/name/'generation'
        g.mkdir(parents=True,exist_ok=True)
        (g/'generation.json').write_text(json.dumps(dict(style='inst',adapter=adapters[name],temperature=0)))
    for ds,rows in tasks.items():
        params=SamplingParams(n=1,temperature=0,top_p=1,max_tokens=protocol['files'][ds]['max_tokens'],
            stop_token_ids=[128001],stop=['###'],skip_special_tokens=True)
        for idx,(name,info) in enumerate(adapters.items(),1):
            request=LoRARequest(name,idx,info['path'])
            dest=out/name/'generation'/(ds+'_raw.jsonl')
            existing=list(map(json.loads,dest.open())) if dest.exists() else []
            assert len(existing)<=len(rows)
            for prev,task in zip(existing,rows):
                assert prev['task_id']==task['task_id'] and prev['prompt']==task['prompt']
            with dest.open('a') as stream:
                for j in range(len(existing),len(rows),64):
                    chunk=rows[j:j+64]
                    result=engine.generate([{'prompt_token_ids':r['ids']} for r in chunk],
                        params,lora_request=request,use_tqdm=False)
                    assert len(chunk)==len(result)
                    for task,item in zip(chunk,result):
                        assert list(item.prompt_token_ids)==task['ids'] and len(item.outputs)==1
                        assert item.lora_request and item.lora_request.lora_int_id==idx
                        c=item.outputs[0]
                        print(json.dumps(dict(task_id=task['task_id'],prompt=task['prompt'],text=c.text,
                            generated_tokens=len(c.token_ids),finish_reason=c.finish_reason),ensure_ascii=False),file=stream)
                    stream.flush()
                    print('GENERATED',ds,name,j+len(chunk),len(rows),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
