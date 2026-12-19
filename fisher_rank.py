import numpy as np
from collections import Counter
from task_config import t

CAP = 16
BUDGET = 14_155_776
UNIT = 1024


def shapes():
    dims = {'q_proj': (4096,4096), 'k_proj': (4096,1024), 'v_proj': (4096,1024),
            'up_proj': (4096,14336), 'down_proj': (14336,4096)}
    return {f"model.layers.{layer}.{'self_attn' if name[0] in 'qkv' else 'mlp'}.{name}": shape
            for layer in range(32) for name,shape in dims.items()}


def allocate(scores, costs, budget):
    """Exact multiple-choice knapsack over nonempty prefixes, including negative gains."""
    names = sorted(scores)
    assert set(names)==set(costs)
    dp = np.full(budget+1, -np.inf)
    dp[0] = 0
    choices = np.zeros((len(names),budget+1), dtype=np.int16)
    for i,key in enumerate(names):
        values = np.asarray(scores[key],dtype=np.float64)
        assert np.isfinite(values).all() and costs[key]>0
        best = np.full_like(dp,-np.inf)
        for r,gain in enumerate(values.cumsum(),1):
            cost = costs[key]*r
            if cost>budget:
                break
            candidate = dp[:-cost] + gain
            better = candidate > best[cost:]
            choices[i,cost:][better] = r
            np.maximum(best[cost:],candidate,out=best[cost:])
        dp = best
    if not np.isfinite(dp[budget]):
        raise ValueError("Exact rank budget infeasible")
    ranks = {}
    for i in reversed(range(len(names))):
        key = names[i]
        ranks[key] = int(choices[i,budget])
        assert ranks[key]>0
        budget -= ranks[key]*costs[key]
    assert budget==0
    return ranks


def plan(scores):
    sizes = {k:sum(v) for k,v in shapes().items()}
    assert set(scores)==set(sizes) and all(len(v)==CAP for v in scores.values())
    assert all(c%UNIT==0 for c in sizes.values()) and sum(sizes.values())*8==BUDGET
    ranks = allocate(scores,{k:c//UNIT for k,c in sizes.items()},BUDGET//UNIT)
    assert sum(sizes[k]*r for k,r in ranks.items())==BUDGET
    assert all(1<=r<=CAP for r in ranks.values())
    return dict(ranks=ranks,budget=BUDGET,histogram=dict(Counter(ranks.values())),
                row_products_bytes=4*sum(sizes[k]*r*r for k,r in ranks.items()),
                score=sum(sum(scores[k][:r]) for k,r in ranks.items()),
                uniform_score=sum(sum(v[:8]) for v in scores.values()))
