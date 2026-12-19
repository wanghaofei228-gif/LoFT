"""Offline CPU checks. Uses no real checkpoints or training device."""
import itertools
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from safetensors.torch import load_file

import fisher_rank as fr
import train_fisher_rank as run
from fisher_rank import t


def check_dp():
    rng = np.random.default_rng(42)
    for _ in range(16):
        scores = {k:sorted(rng.normal(size=4),reverse=True) for k in range(4)}
        costs = [2,3,3,7]
        ranks = fr.allocate(scores,dict(enumerate(costs)),32)
        def objective(x):
            return sum(sum(scores[i][:r]) for i,r in enumerate(x))
        expected = max(objective(x) for x in itertools.product(range(1,5),repeat=4)
                       if sum(r*c for r,c in zip(x,costs))==32)
        assert objective([ranks[i] for i in range(4)])==expected
    result = fr.plan({k:sorted(rng.normal(size=16),reverse=True) for k in fr.shapes()})
    assert result['score']>=result['uniform_score']
    print('DP_OK',result['budget'],result['histogram'])
    return result['ranks']


def check_model(ranks):
    ranks = dict(ranks)
    keys = list(ranks)
    for i in range(16):
        ranks[keys[i]]=i+1
    cfg = LlamaConfig(vocab_size=80,hidden_size=64,intermediate_size=128,num_hidden_layers=32,
                      num_attention_heads=4,num_key_value_heads=2,use_cache=False)
    model = LlamaForCausalLM(cfg)
    dims = {k:(m.in_features,m.out_features) for k,m in model.named_modules() if k in ranks}
    model = t.get_peft_model(model,run.config(ranks))
    run.audit(model,ranks,dims)
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = run.optimizer(model,ps)
    x = torch.randint(3,80,(2,12))
    for i,active in enumerate('BA'):
        original = [p.detach().clone() for p in ps]
        loss = model(input_ids=x,labels=x).loss
        loss.backward()
        run.update(model,ps,opt,1)
        run.check_state(opt,ps,i+1)
        changed = [opt.lora_params_to_name[p] for p,q in zip(ps,original) if not torch.equal(p,q)]
        assert len(changed)==160 and all('lora_'+active in k for k in changed)
    with tempfile.TemporaryDirectory() as d:
        src,dest = Path(d)/'src',Path(d)/'dest'
        model.save_pretrained(src)
        run.export(src,dest,ranks)
        a,b = load_file(src/'adapter_model.safetensors'),load_file(dest/'adapter_model.safetensors')
        for k in ranks:
            l,r = ['base_model.model.'+k+'.lora_'+c+'.weight' for c in 'AB']
            torch.testing.assert_close(a[r]@a[l],b[r]@b[l])
    print('CPU_160_MODULES_OK ranks 1..16 B/A, state, export')


if __name__=='__main__':
    torch.set_num_threads(2)
    t.set_seed(42)
    check_model(check_dp())
