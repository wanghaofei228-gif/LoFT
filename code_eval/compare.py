import json,math,sys
from pathlib import Path
from generate import read,inputs,METHODS
def compare(x,y):
    assert x.keys()==y.keys()
    n=len(x)
    w=sum(y[k] and not x[k] for k in x)
    l=sum(x[k] and not y[k] for k in x)
    p=min(1,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    return dict(n=n,loft_pass1=sum(x.values())/n,v4_pass1=sum(y.values())/n,
        delta_pp=100*(w-l)/n,v4_only=w,loft_only=l,mcnemar_exact_p=p)
def main(out):
    tasks,_=inputs()
    results={};diag={}
    for name in METHODS:
        folder=out/name
        scores=read(folder/'score/scores.json')['datasets']
        lcb=read(folder/'lcb/scores.json')
        per={};diag[name]={}
        for ds,rows in tasks.items():
            raw=list(map(json.loads,(folder/'generation'/(ds+'_raw.jsonl')).open()))
            ids=[r['task_id'] for r in rows]
            assert [r['task_id'] for r in raw]==ids and all(a['prompt']==b['prompt'] for a,b in zip(rows,raw))
            diag[name][ds]=dict(truncated=sum(r['finish_reason']=='length' for r in raw),empty=sum(not r['text'].strip() for r in raw))
            if ds=='lcb':
                assert set(ids)==lcb['items'].keys() and len(ids)==1055
                per[ds]=lcb['items']
                details=list(map(json.loads,(folder/'lcb/details.jsonl').open()))
                assert len(details)==len(ids)
                diag[name][ds].update(no_code=sum(not x['code'].strip() for x in details),
                    runner_errors=sum(json.loads(x['metadata']).get('error_code')==-5 for x in details))
            else:
                items=scores[ds]['items']
                assert set(ids)==items.keys()
                for field,suffix in [('base',''),('plus','+')]:
                    per[ds+suffix]={k:r[field] for k,r in items.items()}
        results[name]=per
    paired={d:compare(x,results['v4'][d]) for d,x in results['loft'].items()}
    report=dict(metrics=paired,diagnostics=diag)
    print(json.dumps(report,indent=2))
    with (out/'comparison.json').open('x') as f:json.dump(report,f,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
