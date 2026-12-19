"""Run official EvalPlus on one sample per question, inside the OS sandbox."""
import json
from pathlib import Path
import sys
import time
from evalplus.evaluate import evaluate
from evalplus.sanitize import sanitize

source,dest=map(Path,sys.argv[1:3])
bench={}
for ds,filename in [('humaneval','HumanEvalPlus-v0.1.10.jsonl'),('mbpp','MbppPlus-v0.2.0.jsonl')]:
    with (Path('/cache')/filename).open() as f:
        bench[ds]={r['task_id']:r for r in map(json.loads,f)}
style=json.loads((source/'generation.json').read_text())['style']
start=time.perf_counter()
summary={}
for dataset,questions in bench.items():
    dest_file=dest/(dataset+'.jsonl')
    seen=set()
    lines=[]
    with (source/(dataset+'_raw.jsonl')).open() as f:
        for line in f:
            row=json.loads(line)
            t=row['task_id']
            if t in seen or t not in questions:
                raise ValueError('Missing/duplicated EvalPlus IDs')
            seen.add(t)
            text=row['text']
            if style=='raw':
                text=row['prompt']+text
            clean=sanitize(text,entrypoint=questions[t]['entry_point'])
            lines.append(json.dumps(dict(task_id=t,solution=clean),ensure_ascii=False)+'\n')
    if seen!=questions.keys():
        raise ValueError('Generation omitted benchmark tasks')
    content=''.join(lines)
    if dest_file.exists():
        if dest_file.read_text()!=content:
            raise ValueError('Saved grader input differs from saved generation')
    else:
        with dest_file.open('x') as out:
            out.write(content)
    result_file=dest/(dataset+'_eval_results.json')
    hashes=json.loads(Path('/protocol.json').read_text())['evalplus_hashes']
    if not result_file.exists():
        evaluate(dataset=dataset,samples=str(dest_file),parallel=8)
    saved=json.loads(result_file.read_text())
    if saved['hash']!=hashes[dataset]:
        raise ValueError('EvalPlus dataset hash mismatch')
    result=saved['eval']
    submitted={row['task_id']:row['solution'] for row in map(json.loads,lines)}
    if any(len(v)!=1 or v[0]['solution']!=submitted.get(t) for t,v in result.items()):
        raise ValueError('Saved verdicts do not match submitted code')
    if set(result)!=seen or any(len(v)!=1 for v in result.values()):
        raise ValueError('EvalPlus produced incomplete pass@1 results')
    items={t:dict(base=r[0]['base_status']=='pass',
                  plus=r[0]['base_status']=='pass' and r[0]['plus_status']=='pass') for t,r in result.items()}
    summary[dataset]=dict(count=len(items),base_correct=sum(v['base'] for v in items.values()),
                          plus_correct=sum(v['plus'] for v in items.values()),items=items)
with (dest/'scores.json').open('x') as f:
    json.dump(dict(datasets=summary,score_seconds=time.perf_counter()-start),f,indent=2)
