import sys
"""CPU checks for shared Fisher, cross-fitting and one-epoch comparison."""
from types import SimpleNamespace
import torch
from transformers import LlamaConfig,LlamaForCausalLM
import fisher_cross_rank as c


def test_scores():
    a=torch.randn(48,64,dtype=torch.float64)
    x=torch.randn(64,64,dtype=a.dtype)
    fx=x@x.T+torch.eye(64,dtype=a.dtype)
    fy=torch.rand(48,dtype=a.dtype)+0.1
    L=c.factorize(SimpleNamespace(value=fx,tokens=1))
    m=c.whiten(a,L,SimpleNamespace(value=fy,tokens=1))
    expected=((a@torch.linalg.inv(fx+c.DAMPING*torch.eye(64,dtype=a.dtype)))*a/(fy[:,None]+c.DAMPING)).sum()
    torch.testing.assert_close(m.square().sum(),expected)
    b=torch.randn_like(m)
    assert c.score_pair(m,b,'x')['scores']==c.score_pair(b,m,'x')['scores']
    for sign in (1,-1):
        report=c.score_pair(m,sign*m,'x')
        expected=(sign-0.5)*torch.linalg.svdvals(m)[:c.CAP].square()
        torch.testing.assert_close(torch.tensor(report['scores'],dtype=a.dtype),expected)
    print('PASS whitening, swap symmetry, exact SVD on aligned/opposing folds')


def test_collection():
    cfg=LlamaConfig(vocab_size=96,hidden_size=64,intermediate_size=96,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,use_cache=False)
    model=LlamaForCausalLM(cfg).train().requires_grad_(False)
    modules=dict(model.named_modules())
    names=sorted(k for k in modules if k.split('.')[-1] in c.t.TARGET_MODULES)
    samples=[]
    for n in (8,9,10,11):
        x=torch.randint(3,96,(1,n))
        samples.append(dict(input_ids=x,labels=x,attention_mask=torch.ones_like(x)))
    handle=model.get_input_embeddings().register_forward_hook(c.da._require_input_grad)
    groups=c.da._make_layer_passes(names,1)
    for group in groups:
        collector,g=c.collect(model,modules,group,samples,[[0,2],[1,3]])
        assert all(x.tokens==38 for x in collector.input_factors.values())
        assert len(collector.input_factors)==3 and len(collector.output_factors)==5
        for k in group:
            modules[k].weight.requires_grad_(True)
        for i in [0,2]:
            (model(**samples[i]).loss/2).backward()
        for k in group:
            w=modules[k].weight
            torch.testing.assert_close(g[0][k],w.grad)
            w.grad=None
            w.requires_grad_(False)
        r=c.score_pass(group,collector,g)
        assert all(len(v['scores'])==16 for v in r.values())
    handle.remove()
    print('PASS two layer passes, gradient parity, Fisher tokens, shared QKV, scoring')


if __name__=='__main__':
    torch.set_num_threads(3)
    torch.manual_seed(42)
    test_scores()
    test_collection()
    if '--data' in sys.argv:
        samples,folds,_=c.calibration_data()
        assert [len(x) for x in folds]==[128,128] and sorted(sum(folds,[]))==list(range(256))
        print('PASS local folds',list(map(len,folds)),sum(x['input_ids'].numel() for x in samples))
