"""Conservative equal-budget rank policy. Arrays are [direction, phase, module, rank]."""
import numpy as np

def reliability(spec,names):
    # Fraction of source spectral energy supported on the other fold.
    # Optimal amplitude for t*p-t*t/2 on [0,s] is clip(p,0,s).
    s,p=[np.asarray([[spec[k][fold][field] for k in names] for fold in ('ab','ba')],float)
         for field in ('singular','projection')]
    assert np.isfinite([s,p]).all() and (s>=0).all()
    power=(s*s).sum(-1)
    supported=(np.clip(p,0,s)**2).sum(-1)
    return np.divide(supported,power,out=np.zeros_like(power),where=power>0)

def choose(names,energy,confidence,solver,ref=8):
    x=np.asarray(energy,float)
    w=np.asarray(confidence,float)
    assert x.shape[:3]==(2,2,len(names)) and w.shape==(2,len(names))
    assert np.isfinite(x).all() and (x>=0).all() and ((0<=w)&(w<=1)).all()
    # Each scenario measures a fractional change from its own uniform total.
    # Sum of module-wise minima lower-bounds the gain in every scenario.
    scenarios=np.stack([x,x*w[:,None,:,None]])
    anchor=scenarios[...,ref-1:ref]
    denom=anchor.sum(-2,keepdims=True)
    delta=np.divide(scenarios-anchor,denom,out=np.zeros_like(scenarios),where=denom>0)
    lower=delta.min(axis=(0,1,2))
    margins=np.diff(lower,axis=-1,prepend=0.)
    ranks=solver(dict(zip(names,margins)))
    idx=np.array([ranks[k] for k in names])-1
    assert (idx>=0).all() and (idx<x.shape[-1]).all()
    bound=float(lower[np.arange(len(names)),idx].sum())
    if bound<=0:
        ranks=dict.fromkeys(names,ref)
        idx.fill(ref-1)
        bound=0.
    gains=delta[...,np.arange(len(names)),idx].sum(-1)
    assert np.all(gains>=bound-1e-12)
    return dict(ranks=ranks,guaranteed_calibration_gain=bound,calibration_relative_gains=gains.tolist(),
                changed=sum(r!=ref for r in ranks.values()),at_limits=sum(r in (1,x.shape[-1]) for r in ranks.values()))
