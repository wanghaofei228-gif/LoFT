import torch
from transformers import LlamaConfig,LlamaForCausalLM
import fisher_cross_rank as c
torch.set_num_threads(3)
torch.manual_seed(42)
m=LlamaForCausalLM(LlamaConfig(vocab_size=96,hidden_size=64,intermediate_size=96,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,use_cache=False)).train().requires_grad_(False)
mod=m.model.layers[0].mlp.down_proj
x=torch.randint(3,96,(1,10))
sample=dict(input_ids=x,labels=x,attention_mask=torch.ones_like(x))
hook=m.get_input_embeddings().register_forward_hook(c.da._require_input_grad)
f=c.rebuild_input(m,mod,[sample,sample],[[0],[1]])
assert f.tokens==20
repairs={}
bad=c.da._InputFactor(-torch.eye(96),20)
L=c.stable_factor(bad,'synthetic',lambda:f,repairs)
torch.testing.assert_close(L@L.T,f.value/20+c.DAMPING*torch.eye(96,dtype=torch.double))
assert repairs['synthetic']=='fp64_gram_and_cholesky'
hook.remove()
print('PASS FP64 replay')
