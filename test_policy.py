import unittest,itertools
import torch,numpy as np
from policy import reliability,choose
from score import capture,first_b,train,t
from loft_optim.optim_helper import compute_full_grad_from_proj

def solve(s):
    return dict(zip(s,max(((i,j) for i,j in itertools.product(range(1,5),repeat=2) if i+j==4),
                   key=lambda pair:sum(v[:n].sum() for v,n in zip(s.values(),pair)))))

class Tests(unittest.TestCase):
    def test_robust(self):
        w=np.ones((2,2))
        x=np.broadcast_to([[3,6,9,12],[1,2,3,4]],(2,2,2,4)).copy()
        run=lambda:choose(['x','y'],x,w,solve,ref=2)
        self.assertEqual(run()['ranks'],dict(x=3,y=1))
        x[1,1]=x[1,1,::-1].copy()
        self.assertEqual(run()['changed'],0)
        x[:]=0
        self.assertEqual(run()['changed'],0)
    def test_fisher(self):
        spec={'x':{k:dict(singular=[2,2,2],projection=[-3,1,4]) for k in ['ab','ba']}}
        np.testing.assert_allclose(reliability(spec,['x']),5/12)
    def test_projection(self):
        torch.manual_seed(42)
        for is_a in [True,False]:
            g=torch.randn(11,17)
            other=torch.randn(11,4) if is_a else torch.randn(4,17)
            raw=other.T@g if is_a else g@other.T
            sq,z,_=capture(raw,other,is_a)
            torch.testing.assert_close(sq,compute_full_grad_from_proj(z,other,is_a).norm().square())
    def test_adam(self):
        torch.manual_seed(42)
        m=torch.nn.Module()
        m.lora_A=torch.nn.Linear(17,4,bias=False)
        m.lora_B=torch.nn.Linear(4,11,bias=False)
        a,b=m.lora_A.weight,m.lora_B.weight
        b.data.zero_()
        opt=train.optimizer(m,[a,b])
        (b@a*torch.randn(11,17)*1e-3).sum().backward()
        _,z,inv=capture(b.grad,a,False)
        pred=first_b(z,a,inv,1.)
        opt.step()
        torch.testing.assert_close(pred,b,rtol=1e-4,atol=1e-9)
if __name__=='__main__':unittest.main()
