"""Freeze exactly the same prompt token IDs for both final adapters."""
import sys, os, json, hashlib, subprocess
from pathlib import Path
from types import SimpleNamespace
import ast
from transformers import AutoTokenizer

home=Path.home()
repo=Path(os.environ['LCB_REPO']).resolve()
data=Path(os.environ['LCB_DATA']).resolve()
model=Path(os.environ['MODEL_PATH']).resolve()
def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
SHARDS={'test.jsonl': '2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f', 'test2.jsonl': '095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3', 'test3.jsonl': '28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79', 'test4.jsonl': 'd711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da', 'test5.jsonl': '7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214', 'test6.jsonl': 'bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5'}
def main(out):
    out.mkdir()
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    assert commit=='28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24'
    subprocess.run(['git','-C',str(repo),'diff','--exit-code','HEAD','--','lcb_runner'],check=True)
    os.chdir(repo)
    sys.path.insert(0,str(repo))
    from lcb_runner.prompts.code_generation import get_generic_question_template_answer
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert tok.bos_token_id==128000 and tok.eos_token_id==128001
    template='Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:'
    ref={'humaneval': 'fe585eb4df8c88d844eeb463ea4d0302', 'mbpp': 'ee43ecabebf20deef4bb776a405ac5b1'}
    config={'lcb_commit':commit,'shards':SHARDS,'evalplus_hashes':ref,'template':template,'files':{}}
    def save(name,rows,size,budget):
        assert len(rows)==len(set(r[0] for r in rows))==size
        path=out/(name+'.jsonl')
        maxlen=0
        with path.open('x') as stream:
            for key,question in rows:
                text=template.format(instruction=question)
                ids=tok(text,add_special_tokens=True)['input_ids']
                assert ids[0]==128000
                maxlen=max(maxlen,len(ids))
                print(json.dumps(dict(task_id=key,prompt=text,ids=ids),ensure_ascii=False),file=stream)
        config['files'][name]=dict(count=size,max_prompt=maxlen,max_tokens=budget,sha256=sha256(path))
        print(name,config['files'][name],flush=True)
    for name,file,n in [('humaneval','HumanEvalPlus-v0.1.10.jsonl',164),('mbpp','MbppPlus-v0.2.0.jsonl',378)]:
        path=home/'.cache/evalplus'/file
        assert hashlib.md5(path.read_bytes()).hexdigest()==ref[name]
        tasks=[]
        for r in map(json.loads,path.open()):
            key=r['task_id']
            q=r['prompt']
            if name=='humaneval':
                question='Complete this Python function. Return the full Python function with its original signature.\n\n'+q.rstrip()
            else:
                question='Solve the following Python task. Return Python code defining the requested function.\n\n'+q.strip()
            tasks.append((key,question))
        save(name,tasks,n,1024)
    rows=[]
    for name,digest in SHARDS.items():
        path=data/name
        assert sha256(path)==digest
        with path.open('rb') as stream:
            for r in map(json.loads,stream):
                q=SimpleNamespace(question_content=r['question_content'],starter_code=r['starter_code'])
                rows.append((r['question_id'],get_generic_question_template_answer(q)))
        print('verified',name,flush=True)
    save('lcb',sorted(rows),1055,2000)
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
