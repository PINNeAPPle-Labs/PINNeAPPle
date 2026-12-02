"""Explicit acquisition, retraining and independent qualification callbacks."""
from dataclasses import dataclass

from .ood_monitor import select_candidates


@dataclass
class QualificationResult:
    model: object
    approved: bool
    rounds: int
    acquired: int

def refine(model, dataset, candidates, score, solve, train, qualify, *, rounds=3, batch=4):
    """Never return a rejected candidate as approved. Callbacks must not mutate inputs."""
    if rounds<0 or batch<1:
        raise ValueError("invalid budget")
    pool=list(candidates)
    data=list(dataset)
    if qualify(model) is True:
        return QualificationResult(model,True,0,0)
    acquired=0
    for i in range(rounds):
        if not pool:
            break
        indices=list(select_candidates([score(model,x) for x in pool],batch))
        selected=[pool[j] for j in indices]
        for j in sorted(indices,reverse=True):
            del pool[j]
        data.extend(solve(x) for x in selected)
        acquired+=len(selected)
        model=train(tuple(data))
        if qualify(model) is True:
            return QualificationResult(model,True,i+1,acquired)
    return QualificationResult(None,False,i+1 if rounds and acquired else 0,acquired)
