"""Runs only inside the offline evaluation sandbox."""
from pathlib import Path
import json, sys, os, hashlib
assert Path('/results').is_dir() and os.environ.get('LCB_SANDBOX')=='1'
sys.path.insert(0,'/lcb')
os.chdir('/lcb')
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.utils.extraction_utils import extract_code
from lcb_runner.lm_styles import LMStyle
from lcb_runner.evaluation import codegen_metrics
from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results

def main():
    protocol=json.load(open('/protocol.json'))
    smoke='--smoke' in sys.argv
    generation={}
    if not smoke:
        for row in map(json.loads,open('/input/lcb_raw.jsonl')):
            assert row['task_id'] not in generation
            generation[row['task_id']]=row['text']
        assert len(generation)==1055
    results={}; ids=[]; batch=[]; codes=[]; keys=[]
    def grade():
        if not batch:return
        _,res,meta=codegen_metrics(batch,[[c] for c in codes],k_list=[1],num_process_evaluate=min(8,len(batch)),timeout=6)
        for j,k in enumerate(keys):
            assert len(res[j])==1 and res[j][0] and k not in results
            results[k]=res[j]
            print(json.dumps(dict(task_id=k,code=codes[j],tests=res[j][0],metadata=meta[j][0]),default=str),file=out,flush=True)
        print('graded',len(results),flush=True)
        batch.clear(); codes.clear(); keys.clear()
    with open('/results/details.jsonl','x') as out:
        for name,sha in protocol['shards'].items():
            path=Path('/data')/name
            if not smoke:
                h=hashlib.sha256()
                with path.open('rb') as f:
                    for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
                assert h.hexdigest()==sha
            with path.open('rb') as f:
                for raw in f:
                    entry=json.loads(raw)
                    k=entry['question_id']
                    if smoke and name!='test6.jsonl':break
                    if smoke:
                        assert entry['question_title']=='9x9 Sum'
                        generation[k]='```python\nx=int(input())\nprint(sum(i*j for i in range(1,10) for j in range(1,10) if i*j!=x))\n```'
                    sample=CodeGenerationProblem(**entry).get_evaluation_sample()
                    code=extract_code(generation[k],LMStyle.OpenAIChat)
                    keys.append(k);batch.append(sample);codes.append(code)
                    if smoke:break
                    if len(keys)>=16 or sum(len(x['input_output']) for x in batch)>64*1024**2:grade()
        grade()
    assert results.keys()==generation.keys()
    metric=compute_metrics_from_results(results,k_list=[1])
    items={k:bool(v) for k,v in metric['detail']['pass@1'].items()}
    report=dict(count=len(items),correct=sum(items.values()),pass1=float(metric['pass@1']),items=items)
    if smoke:assert report['correct']==1
    print('LCB',report['correct'],report['count'])
    with open('/results/scores.json','x') as f:json.dump(report,f,indent=2)
if __name__=='__main__':main()
