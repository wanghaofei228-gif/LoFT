import json,hashlib,sys
from pathlib import Path
import pyarrow.parquet as pq
from datasets import Dataset
import code_data as t

SHA='2d27fa1816913d7aa65ccb74a54c166e5d5d0e408b5d66cd4756b3334601347a'
# LyoAI/Astra train.py PROMPT and train_tokenize_function
PROMPT=("Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:")
def main():
    SOURCE=Path(sys.argv[1]).resolve()
    assert t.sha256(SOURCE)==SHA
    table=pq.read_table(SOURCE)
    assert table.num_rows==104848
    table=table.slice(0,100000)
    tok=t.load_local_tokenizer()
    assert tok.truncation_side=='right'
    t.DATA_DIR.mkdir(parents=True)
    lengths=[]; counts=[]; masked=[]; cut=[]; missing_eos=[]; inputs=[]
    with t.DATA_PATH.open('x') as f:
        for chunk in table.to_batches(max_chunksize=512):
            batch=chunk.to_pylist()
            for row in batch:
                print(json.dumps(row,ensure_ascii=False),file=f)
            src=[PROMPT.format(instruction=r['query']) for r in batch]
            examples=[s+r['response']+'\n'+tok.eos_token for s,r in zip(src,batch)]
            pids=tok(src,verbose=False)['input_ids']
            full=tok(examples,verbose=False)['input_ids']
            for p,v in zip(pids,full):
                i=len(inputs)
                if len(v)>t.MAX_LENGTH:cut.append(i)
                ids=v[:t.MAX_LENGTH]
                k=min(len(p),len(ids))
                if k==len(ids):masked.append(i)
                if ids[-1]!=tok.eos_token_id:missing_eos.append(i)
                counts.append(len(ids)-k)
                lengths.append(len(ids))
                inputs.append(dict(input_ids=ids,labels=[-100]*k+ids[k:],attention_mask=[1]*len(ids)))
    assert len(inputs)==100000
    print('masked',len(masked),masked[:20],'cut',len(cut),'calibration omitted',sum(lengths[i]-counts[i]>=t.ELIGIBILITY_LENGTH for i in range(256)))
    dataset=Dataset.from_list(inputs)
    dataset.save_to_disk(str(t.CACHE_DIR))
    info=dict(dataset_sha256=t.sha256(t.DATA_PATH),source_sha256=SHA,source=str(SOURCE),samples=len(inputs),
              python_only=True,prompt=PROMPT,cut=len(cut),without_final_eos=len(missing_eos),fully_masked=masked,
              tokens=sum(lengths),supervised=sum(counts),max_length=max(lengths),
              calibration_indices=[i for i,n in enumerate(counts) if n and lengths[i]-n<t.ELIGIBILITY_LENGTH][:256],
              cache_sha256={p.name:t.sha256(p) for p in t.CACHE_DIR.iterdir() if p.is_file()})
    t.CACHE_MANIFEST.write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()
